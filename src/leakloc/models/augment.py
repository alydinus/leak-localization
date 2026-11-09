"""Week 7 — Physics-informed data augmentations for Deep-GCC training and real fine-tuning.

Addresses two core risks identified in docs/proposal.md and reports/baseline_report.md:
  1. Simulator-to-real coherence gap: the simulator's clean wave has MSC ~ 0.9 below
     600 Hz, whereas the real PVC testbed has median MSC ~ 0.02 due to turbulent flow
     boundary-layer noise, low-frequency pump/pipe hum (< 150 Hz), and strong high-frequency
     PVC wall attenuation (> 600 Hz). `augment_synthetic_batch` injects diffuse low/high-band
     incoherent noise, random channel gain mismatch, and exact channel-swap antisymmetry.
  2. Real-data zero-lag label trap: all real leak recordings have hydrophones symmetric
     about the leak (tau_true = 0). Naive fine-tuning on real data would teach the network
     to output tau = 0 everywhere. `augment_real_shifted_batch` applies a known random
     fractional delay delta_tau in [-0.85 D/c, +0.85 D/c] to channel 2 of real train leak
     windows and mixes in unshifted real train no-leak (BR_NL) noise, so the true leak peak
     moves to delta_tau while background artefacts stay at 0.
"""
from __future__ import annotations

import torch


def swap_channels_randomly(
    x: torch.Tensor,
    tau: torch.Tensor,
    prob: float = 0.5,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly swap (H1, H2) -> (H2, H1) and negate tau -> -tau to enforce antisymmetry."""
    if prob <= 0.0:
        return x, tau
    b = x.shape[0]
    mask = torch.rand(b, device=x.device, generator=generator) < prob
    if not mask.any():
        return x, tau
    x_out = x.clone()
    tau_out = tau.clone()
    x_out[mask] = x[mask][:, [1, 0], :]
    tau_out[mask] = -tau[mask]
    return x_out, tau_out


def augment_synthetic_batch(
    x: torch.Tensor,
    tau: torch.Tensor,
    fs: int = 8000,
    swap_prob: float = 0.5,
    coherence_drop_prob: float = 0.5,
    interferer_prob: float = 0.35,
    gain_jitter_db: float = 2.0,
    real_nl_pool: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply channel-swap symmetry, coherence degradation, and interferer injection."""
    x, tau = swap_channels_randomly(x, tau, prob=swap_prob, generator=generator)
    b, _, n = x.shape
    device = x.device

    # Normalize per channel before mixing structured perturbations
    std = x.std(dim=-1, keepdim=True).clamp_min(1e-8)
    x_norm = x / std

    freqs = torch.fft.rfftfreq(n, 1.0 / fs, device=device)

    # 1. Coherence drop: add independent out-of-core-band noise OR real train BR_NL background
    if coherence_drop_prob > 0.0:
        m_coh = torch.rand(b, device=device, generator=generator) < coherence_drop_prob
        if m_coh.any():
            k = int(m_coh.sum().item())
            if real_nl_pool is not None and len(real_nl_pool) > 0:
                nl_idx = torch.randint(0, len(real_nl_pool), (k,), device=device, generator=generator)
                noise_shaped = real_nl_pool[nl_idx].to(device=device, dtype=x.dtype).clone()
                # Randomly circular-shift channel 2 of the no-leak recording so the network
                # learns the testbed's spectral/coherence floor without any lag-position bias
                shifts = torch.randint(0, n, (k,), device=device, generator=generator)
                for row_i in range(k):
                    noise_shaped[row_i, 1] = torch.roll(noise_shaped[row_i, 1], int(shifts[row_i].item()), dims=-1)
                noise_shaped = noise_shaped / noise_shaped.std(dim=-1, keepdim=True).clamp_min(1e-8)
            else:
                noise = torch.randn((k, 2, n), device=device, generator=generator)
                N_fft = torch.fft.rfft(noise, dim=-1)
                low_hum = torch.sigmoid((140.0 - freqs) / 25.0)
                high_floor = torch.sigmoid((freqs - 580.0) / 120.0)
                band_env = ((freqs >= 90.0) & (freqs <= 2100.0)).float() * (0.25 + 1.2 * low_hum + 1.1 * high_floor)
                noise_shaped = torch.fft.irfft(N_fft * band_env, n=n, dim=-1)
                noise_shaped = noise_shaped / noise_shaped.std(dim=-1, keepdim=True).clamp_min(1e-8)
            alpha = 0.15 + 0.55 * torch.rand((k, 1, 1), device=device, generator=generator)
            x_norm[m_coh] = x_norm[m_coh] + alpha * noise_shaped

    # 2. Coherent zero-lag / off-lag narrowband interferer (pump / electrical / valve hum)
    if interferer_prob > 0.0:
        m_int = torch.rand(b, device=device, generator=generator) < interferer_prob
        if m_int.any():
            k = int(m_int.sum().item())
            src = torch.randn((k, 1, n), device=device, generator=generator)
            S_fft = torch.fft.rfft(src, dim=-1)
            # Narrowband interferer around 90-145 Hz or 700-1800 Hz
            f0 = torch.where(
                torch.rand((k, 1, 1), device=device, generator=generator) < 0.6,
                95.0 + 45.0 * torch.rand((k, 1, 1), device=device, generator=generator),
                700.0 + 1000.0 * torch.rand((k, 1, 1), device=device, generator=generator),
            )
            env = torch.exp(-0.5 * ((freqs.view(1, 1, -1) - f0) / 25.0).pow(2))
            # Interferer sits near zero lag (structural/electrical) or random lag
            int_lag = (torch.rand((k, 1, 1), device=device, generator=generator) - 0.5) * 0.002
            phase = torch.exp(-1j * 2.0 * torch.pi * freqs.view(1, 1, -1) * int_lag)
            I1 = S_fft * env
            I2 = S_fft * env * phase
            interferer = torch.fft.irfft(torch.cat([I1, I2], dim=1), n=n, dim=-1)
            interferer = interferer / interferer.std(dim=-1, keepdim=True).clamp_min(1e-8)
            beta = 0.10 + 0.35 * torch.rand((k, 1, 1), device=device, generator=generator)
            x_norm[m_int] = x_norm[m_int] + beta * interferer

    # 3. Random gain jitter on channel 2 (preserves original RMS ratio trend with jitter)
    if gain_jitter_db > 0.0:
        jitter = (torch.rand((b, 1), device=device, generator=generator) * 2.0 - 1.0) * gain_jitter_db
        gain = 10.0 ** (jitter / 20.0)
        std_out = std.clone()
        std_out[:, 1, :] = std_out[:, 1, :] * gain
        x_out = x_norm * std_out
    else:
        x_out = x_norm * std

    return x_out, tau


def augment_real_shifted_batch(
    x_leak: torch.Tensor,
    x_noleak_pool: torch.Tensor | None,
    max_tau: float,
    fs: int = 8000,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift channel 2 of real leak windows (whose original TDOA is 0) by a known random
    delay tau_shift in [-0.85 * max_tau, +0.85 * max_tau], and optionally blend with
    unshifted real no-leak windows so zero-lag testbed artefacts cannot be used as a shortcut.
    """
    b, _, n = x_leak.shape
    device = x_leak.device
    tau_shift = (torch.rand(b, device=device, generator=generator) * 2.0 - 1.0) * (0.85 * max_tau)

    # Normalize each channel
    x = x_leak / x_leak.std(dim=-1, keepdim=True).clamp_min(1e-8)

    # Apply exact fractional delay to channel 2 via FFT phase shift
    X2 = torch.fft.rfft(x[:, 1], n=n, dim=-1)
    freqs = torch.fft.rfftfreq(n, 1.0 / fs, device=device)
    phase = torch.exp(-1j * 2.0 * torch.pi * freqs.unsqueeze(0) * tau_shift.unsqueeze(-1))
    x2_shifted = torch.fft.irfft(X2 * phase, n=n, dim=-1)
    x_shifted = torch.stack([x[:, 0], x2_shifted], dim=1)

    # Mix in unshifted real no-leak windows so background hum stays at lag 0 while leak is at tau_shift
    if x_noleak_pool is not None and len(x_noleak_pool) > 0:
        idx = torch.randint(0, len(x_noleak_pool), (b,), device=device, generator=generator)
        nl = x_noleak_pool[idx].to(device=device, dtype=x.dtype)
        nl = nl / nl.std(dim=-1, keepdim=True).clamp_min(1e-8)
        mix = 0.05 + 0.25 * torch.rand((b, 1, 1), device=device, generator=generator)
        x_shifted = x_shifted + mix * nl

    x_shifted, tau_shift = swap_channels_randomly(x_shifted, tau_shift, prob=0.5, generator=generator)
    return x_shifted, tau_shift
