"""Phase 3 — Deep-GCC: learning-enhanced generalized cross-correlation for pipe leak TDOA.

Architecture (designed for the two failure modes found in the Week 5 baseline report):
  1. Per-channel normalization + Hann taper (prevents causal filter / window edge zero-lag
     artefacts and handles the large channel-2 dynamic range when a leak sits near H2).
  2. Optional Siamese 1-D CNN time-domain stem (`TimeEncoder`, Berg et al. 2022 NGCC-PHAT):
     shared-weight, zero-phase (symmetric-padded) residual 1-D convolutions on H1 and H2
     before FFT cross-correlation.
  3. Learned Spectral Weighting (`SpectralWeightNet`, generalizing Knapp & Carter 1976 ML
     weighting): a lightweight 1-D CNN along the in-band frequency axis (100-2000 Hz) that
     reads normalized log auto-spectra, spectral roll-off, and smoothed inter-sensor
     coherence to predict frequency masks suppressing noise-dominated high-frequency bands
     on plastic pipes (PVC/PE) and low-coherence resonances on the real testbed.
  4. Multi-channel GCC lag map + Dilated 1-D CNN Lag Refiner (`LagRefiner`, Salvati et al.
     2021): combines classical & coherence-weighted GCC basis maps (CC, root-PHAT, PHAT,
     SCOT, Eckart/ML-coherence, low-band SCOT) with the learned spectral/time-CNN
     correlation maps over [-max_lag, +max_lag], and uses context-gated dilated 1-D
     convolutions along the lag axis to suppress competing reflection peaks on metal pipes.
  5. Physical lag masking (|tau| <= D / c) + sub-sample readout (windowed soft-argmax /
     parabolic peak refinement).

Total footprint is ~15-25 KB in INT8 (well below the 256 KB MCU budget in docs/proposal.md).
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import fft as sfft

from ..physics import tdoa_to_position


@dataclass
class DeepGCCConfig:
    fs: int = 8000
    n_samples: int = 4096
    band: tuple[float, float] = (100.0, 2000.0)
    max_tau_grid_s: float = 0.24  # covers max(D/c) ≈ 0.228 s (1920 samples at 8 kHz)
    smooth_bins: int = 16
    # Architectural switches (used directly for the Week 8 ablation study)
    use_time_encoder: bool = True
    use_spectral_net: bool = True
    use_lag_refiner: bool = True
    # Channel dimensions (kept compact for <= 256 KB MCU deployment and fast CPU inference)
    time_channels: int = 2
    time_kernel: int = 15
    spec_hidden: int = 16
    spec_masks: int = 2
    spec_stride: int = 8
    lag_hidden: int = 16
    lag_kernel: int = 7
    lag_blocks: int = 3
    lag_stride: int = 2
    soft_window_radius: int = 4
    soft_temp: float = 12.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["band"] = list(self.band)
        return d


class TimeEncoder(nn.Module):
    """Shared-weight (Siamese) 1-D CNN applied identically to both hydrophone channels.

    Uses odd kernel sizes with symmetric padding so linear phase / relative delay tau
    between H1 and H2 is strictly preserved (shift equivariance).
    """

    def __init__(self, out_channels: int = 4, kernel_size: int = 15):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd to preserve zero phase shift"
        pad = kernel_size // 2
        mid = max(out_channels * 2, 8)
        self.net = nn.Sequential(
            nn.Conv1d(1, mid, kernel_size, padding=pad, bias=False),
            nn.GELU(),
            nn.Conv1d(mid, out_channels, kernel_size=7, padding=3, bias=False),
        )
        # Residual skip from the raw waveform into every output channel
        self.skip = nn.Conv1d(1, out_channels, kernel_size=1, bias=False)
        nn.init.constant_(self.skip.weight, 1.0 / out_channels)
        nn.init.normal_(self.net[-1].weight, std=1e-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 2, N) -> (B, 2, C_time, N)."""
        b, _, n = x.shape
        flat = x.reshape(b * 2, 1, n)
        feat = self.net(flat) + self.skip(flat)
        return feat.reshape(b, 2, -1, n)


class SpectralWeightNet(nn.Module):
    """Predicts adaptive frequency masks W_k(f) inside the analysis band [f_lo, f_hi].

    Input features per in-band bin:
      0: normalized log power of channel 1
      1: normalized log power of channel 2
      2: mean log power (captures high-frequency attenuation roll-off on PVC/PE)
      3: smoothed magnitude-squared coherence estimate gamma^2(f) in [0, 1]
      4: relative frequency coordinate (f - f_lo) / (f_hi - f_lo) in [0, 1]
    """

    def __init__(self, n_masks: int = 4, hidden: int = 16, freq_stride: int = 8):
        super().__init__()
        self.n_masks = n_masks
        self.freq_stride = freq_stride
        self.conv = nn.Sequential(
            nn.Conv1d(5, hidden, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=6, dilation=2),
            nn.GELU(),
            nn.Conv1d(hidden, n_masks, kernel_size=5, padding=2),
        )
        # Initialize close to uniform weighting (sigmoid(0) * 2 = 1.0)
        nn.init.normal_(self.conv[-1].weight, std=1e-2)
        nn.init.zeros_(self.conv[-1].bias)

    def forward(
        self,
        log_p1: torch.Tensor,
        log_p2: torch.Tensor,
        coherence: torch.Tensor,
        freq_coord: torch.Tensor,
    ) -> torch.Tensor:
        """Returns positive spectral weights (B, n_masks, F_band) in (0, 2)."""
        b, f_bins = log_p1.shape
        mean_lp = 0.5 * (log_p1 + log_p2)
        f_feat = freq_coord.unsqueeze(0).expand(b, f_bins)
        feats = torch.stack([log_p1, log_p2, mean_lp, coherence, f_feat], dim=1)  # (B, 5, F_band)

        if self.freq_stride > 1 and f_bins >= self.freq_stride * 4:
            pooled = F.avg_pool1d(feats, kernel_size=self.freq_stride, stride=self.freq_stride, ceil_mode=True)
            masks_low = 2.0 * torch.sigmoid(self.conv(pooled))
            return F.interpolate(masks_low, size=f_bins, mode="linear", align_corners=False)
        return 2.0 * torch.sigmoid(self.conv(feats))


class DilatedLagBlock(nn.Module):
    """Fast 1-D residual dilated convolution block over the lag dimension (MCU-friendly)."""

    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        groups = 4 if channels % 4 == 0 else 1
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation, groups=groups),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=1),
        )
        nn.init.normal_(self.block[-1].weight, std=1e-2)
        nn.init.zeros_(self.block[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class LagRefiner(nn.Module):
    """Refines a multi-channel GCC lag map (B, C_in, L) into a single sharp score map (B, L).

    Uses a spectral/coherence context gate to weight the input GCC channels dynamically
    per window (e.g. preferring CC/low-band on heavily attenuated plastic pipes and
    PHAT/SCOT on reflective metal pipes or noisy testbed takes), plus a dilated 1-D CNN
    residual correction that suppresses competing reflection peaks.
    """

    def __init__(
        self,
        in_channels: int,
        context_dim: int = 6,
        hidden: int = 16,
        kernel_size: int = 7,
        n_blocks: int = 3,
        lag_stride: int = 2,
    ):
        super().__init__()
        self.lag_stride = lag_stride
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [DilatedLagBlock(hidden, kernel_size=kernel_size, dilation=3**i) for i in range(n_blocks)]
        )
        self.head = nn.Conv1d(hidden, 1, kernel_size=1)
        nn.init.normal_(self.head.weight, std=1e-2)
        nn.init.zeros_(self.head.bias)

        # Context-adaptive channel gate over the C_in GCC maps
        self.context_gate = nn.Sequential(
            nn.Linear(context_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, in_channels),
        )
        nn.init.zeros_(self.context_gate[-1].weight)
        nn.init.zeros_(self.context_gate[-1].bias)

    def forward(self, gcc_map: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """gcc_map: (B, C_in, L), context: (B, context_dim) -> logits: (B, L)."""
        weights = F.softmax(self.context_gate(context), dim=-1).unsqueeze(-1)  # (B, C_in, 1)
        weighted = gcc_map * weights
        base = weighted.sum(dim=1)  # Full 8 kHz resolution (B, L)
        if self.lag_stride > 1:
            w_low = F.avg_pool1d(weighted, kernel_size=self.lag_stride, stride=self.lag_stride, ceil_mode=True)
            h = self.stem(w_low)
            for blk in self.blocks:
                h = blk(h)
            delta_low = self.head(h)
            delta = F.interpolate(delta_low, size=gcc_map.shape[-1], mode="linear", align_corners=False).squeeze(1)
        else:
            h = self.stem(weighted)
            for blk in self.blocks:
                h = blk(h)
            delta = self.head(h).squeeze(1)
        return base + delta


class DeepGCC(nn.Module):
    """Deep-GCC TDOA estimator with hybrid classical + learned spectral/time/lag stages."""

    N_BASIS = 6  # CC, root-PHAT, PHAT, SCOT, coherence-SCOT, low-band SCOT
    CONTEXT_DIM = 6

    def __init__(self, cfg: DeepGCCConfig | None = None):
        super().__init__()
        self.cfg = cfg or DeepGCCConfig()
        self.nfft = int(sfft.next_fast_len(2 * self.cfg.n_samples))
        self.max_lag = min(
            self.cfg.n_samples - 1,
            int(np.ceil(self.cfg.max_tau_grid_s * self.cfg.fs)),
        )

        # Precompute Hann window and in-band FFT bin indices
        hann = torch.hann_window(self.cfg.n_samples, periodic=True, dtype=torch.float32)
        self.register_buffer("hann", hann, persistent=False)

        freqs = torch.fft.rfftfreq(self.nfft, 1.0 / self.cfg.fs)
        band_mask = (freqs >= self.cfg.band[0]) & (freqs <= self.cfg.band[1])
        idx = torch.nonzero(band_mask, as_tuple=False).squeeze(-1)
        self.bin_start = int(idx[0].item())
        self.bin_stop = int(idx[-1].item()) + 1
        self.n_band_bins = self.bin_stop - self.bin_start

        f_band = freqs[self.bin_start : self.bin_stop]
        freq_coord = (f_band - self.cfg.band[0]) / max(self.cfg.band[1] - self.cfg.band[0], 1.0)
        self.register_buffer("freq_coord", freq_coord.clamp(0.0, 1.0), persistent=False)
        # Smooth PVC acoustic propagation window (145-560 Hz): suppresses <140 Hz pump/mains
        # hum and >580 Hz plastic-pipe wall-damped noise floor (Hunaidi & Chu 1999)
        low_taper = torch.sigmoid((f_band - 145.0) / 12.0) * torch.sigmoid((560.0 - f_band) / 40.0)
        self.register_buffer("low_taper", low_taper, persistent=False)

        lags_s = torch.arange(-self.max_lag, self.max_lag + 1, dtype=torch.float32) / self.cfg.fs
        self.register_buffer("lags_s", lags_s, persistent=False)

        # Optional stages
        self.time_encoder = (
            TimeEncoder(self.cfg.time_channels, self.cfg.time_kernel) if self.cfg.use_time_encoder else None
        )
        self.spectral_net = (
            SpectralWeightNet(self.cfg.spec_masks, self.cfg.spec_hidden, self.cfg.spec_stride)
            if self.cfg.use_spectral_net
            else None
        )

        n_gcc_channels = self.N_BASIS
        if self.cfg.use_spectral_net:
            n_gcc_channels += 2 * self.cfg.spec_masks
        if self.cfg.use_time_encoder:
            n_gcc_channels += self.cfg.time_channels
        self.n_gcc_channels = n_gcc_channels

        if self.cfg.use_lag_refiner:
            self.lag_refiner = LagRefiner(
                n_gcc_channels,
                context_dim=self.CONTEXT_DIM,
                hidden=self.cfg.lag_hidden,
                kernel_size=self.cfg.lag_kernel,
                n_blocks=self.cfg.lag_blocks,
                lag_stride=self.cfg.lag_stride,
            )
        else:
            self.lag_refiner = nn.Conv1d(n_gcc_channels, 1, kernel_size=1, bias=False)
            nn.init.constant_(self.lag_refiner.weight, 1.0 / n_gcc_channels)

    def _smooth_1d(self, z: torch.Tensor) -> torch.Tensor:
        """Moving-average smoothing along the last (frequency) axis, matching SCOT."""
        k = self.cfg.smooth_bins
        if k <= 1:
            return z
        pad_l = k // 2
        pad_r = k - 1 - pad_l
        z_pad = F.pad(z.unsqueeze(1), (pad_l, pad_r), mode="replicate")
        return F.avg_pool1d(z_pad, kernel_size=k, stride=1).squeeze(1)

    def _band_irfft_crop(self, g_band: torch.Tensor) -> torch.Tensor:
        """Zero-pad in-band cross-spectra (B, C, F_band) to full rfft size, IFFT and crop lags.

        Normalizes each channel in the frequency domain by its mean spectral magnitude (L1 norm)
        so constructive phase interference across coherent bands scales peak height in [-15, 15].
        """
        b, c, _ = g_band.shape
        spec_norm = g_band.abs().mean(dim=-1, keepdim=True).clamp_min(1e-12)
        g_norm = g_band / spec_norm
        n_freq = self.nfft // 2 + 1
        full = torch.zeros((b, c, n_freq), dtype=g_band.dtype, device=g_band.device)
        full[:, :, self.bin_start : self.bin_stop] = g_norm
        r = torch.fft.irfft(full, n=self.nfft, dim=-1) * (self.nfft / (2.0 * self.n_band_bins))
        r_crop = torch.cat([r[..., -self.max_lag :], r[..., : self.max_lag + 1]], dim=-1)
        return r_crop * 15.0

    def compute_gcc_maps_and_context(
        self, x: torch.Tensor, eps: float = 1e-8
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (gcc_maps (B, C_gcc, L_lags), context_features (B, CONTEXT_DIM))."""
        std = x.std(dim=-1, keepdim=True).clamp_min(eps)
        log_rms_diff = torch.log(std[:, 1, 0] / std[:, 0, 0]).clamp(-5.0, 5.0) / 5.0
        x_norm = (x / std) * self.hann

        # 1. Raw in-band spectra and classical + coherence basis weightings
        X = torch.fft.rfft(x_norm, n=self.nfft, dim=-1)[..., self.bin_start : self.bin_stop]
        X1, X2 = X[:, 0], X[:, 1]
        G12 = torch.conj(X1) * X2  # (B, F_band)
        mag = G12.abs().clamp_min(eps)

        P1 = self._smooth_1d(X1.abs().pow(2)).clamp_min(0.0)
        P2 = self._smooth_1d(X2.abs().pow(2)).clamp_min(0.0)
        scot_denom = torch.sqrt(P1 * P2).clamp_min(eps)

        g_smooth = torch.complex(self._smooth_1d(G12.real), self._smooth_1d(G12.imag))
        coh = (g_smooth.abs().pow(2) / (P1 * P2 + eps)).clamp(0.0, 1.0)

        scot_mean = scot_denom.mean(dim=-1, keepdim=True).clamp_min(eps)
        g_cc = G12 / mag.mean(dim=-1, keepdim=True).clamp_min(eps)
        g_wscot = G12 / (scot_denom + 0.10 * scot_mean)  # Wiener-regularized SCOT (plastic-safe)
        g_phat = G12 / mag
        g_scot = G12 / scot_denom
        g_coh = G12 * coh / (scot_denom + 0.02 * scot_mean)  # Eckart / coherence-weighted SCOT
        g_low = G12 * self.low_taper / (scot_denom + 0.01 * scot_mean)  # PVC 145-560 Hz SCOT

        spec_channels = [g_cc, g_wscot, g_phat, g_scot, g_coh, g_low]

        # Spectral context summary (captures material roll-off and SNR/coherence regime)
        log_p1_raw = torch.log(P1 + eps)
        log_p2_raw = torch.log(P2 + eps)
        log_p1 = (log_p1_raw - log_p1_raw.mean(dim=-1, keepdim=True)) / (
            log_p1_raw.std(dim=-1, keepdim=True) + 1e-5
        )
        log_p2 = (log_p2_raw - log_p2_raw.mean(dim=-1, keepdim=True)) / (
            log_p2_raw.std(dim=-1, keepdim=True) + 1e-5
        )
        q = self.n_band_bins // 4
        roll_off_1 = (log_p1[:, -q:].mean(dim=-1) - log_p1[:, :q].mean(dim=-1)).clamp(-4.0, 4.0) / 4.0
        roll_off_2 = (log_p2[:, -q:].mean(dim=-1) - log_p2[:, :q].mean(dim=-1)).clamp(-4.0, 4.0) / 4.0
        coh_mean = coh.mean(dim=-1)
        coh_low = coh[:, :q].mean(dim=-1)
        coh_high = coh[:, -q:].mean(dim=-1)
        context = torch.stack([roll_off_1, roll_off_2, coh_mean, coh_low, coh_high, log_rms_diff], dim=-1)

        # 2. Learned spectral weighting masks
        if self.spectral_net is not None:
            masks = self.spectral_net(log_p1, log_p2, coh, self.freq_coord)  # (B, M, F_band)
            for m_idx in range(masks.shape[1]):
                w = masks[:, m_idx]
                spec_channels.append(g_wscot * w)
                spec_channels.append(g_scot * w)

        # 3. Siamese time-domain 1-D CNN encoder channels
        if self.time_encoder is not None:
            z = self.time_encoder(x_norm) * self.hann  # (B, 2, C_time, N)
            Z = torch.fft.rfft(z, n=self.nfft, dim=-1)[..., self.bin_start : self.bin_stop]
            Z1, Z2 = Z[:, 0], Z[:, 1]  # (B, C_time, F_band)
            Gz = torch.conj(Z1) * Z2
            Gz_norm = Gz / (Gz.abs().sqrt() * scot_denom.unsqueeze(1).sqrt()).clamp_min(eps)
            for c_idx in range(Gz_norm.shape[1]):
                spec_channels.append(Gz_norm[:, c_idx])

        g_all = torch.stack(spec_channels, dim=1)  # (B, C_gcc, F_band)
        return self._band_irfft_crop(g_all), context

    def compute_gcc_maps(self, x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        return self.compute_gcc_maps_and_context(x, eps=eps)[0]

    def mask_lags(self, logits: torch.Tensor, max_tau: torch.Tensor | float | None) -> torch.Tensor:
        """Mask out physically impossible lags |tau| > max_tau (= D / c)."""
        if max_tau is None:
            return logits
        if not torch.is_tensor(max_tau):
            max_tau = torch.tensor(max_tau, dtype=logits.dtype, device=logits.device)
        else:
            max_tau = max_tau.to(device=logits.device, dtype=logits.dtype)
        if max_tau.ndim == 0:
            max_tau = max_tau.unsqueeze(0)
        valid = self.lags_s.abs().unsqueeze(0) <= (max_tau.unsqueeze(-1) + 0.5 / self.cfg.fs)
        return logits.masked_fill(~valid, -1e9)

    def decode_tau(self, logits: torch.Tensor) -> torch.Tensor:
        """Sub-sample TDOA readout (seconds).

        During training: differentiable combination of local windowed soft-argmax and global
        soft-argmax so gradients flow everywhere.
        During evaluation: exact 3-point parabolic sub-sample interpolation around the peak
        (matching leakloc.tdoa.gcc.peak_lag), eliminating softmax window bias on asymmetric
        attenuated peaks.
        """
        b, n_lags = logits.shape
        peak_idx = torch.argmax(logits.detach(), dim=-1)  # (B,)

        if not self.training:
            center = (n_lags - 1) // 2
            shift = torch.zeros(b, dtype=logits.dtype, device=logits.device)
            inner = (peak_idx > 0) & (peak_idx < n_lags - 1)
            if inner.any():
                k = peak_idx[inner]
                rows = torch.nonzero(inner, as_tuple=False).squeeze(-1)
                a = logits[rows, k - 1]
                mid = logits[rows, k]
                c = logits[rows, k + 1]
                denom = a - 2.0 * mid + c
                ok = denom.abs() > 1e-12
                shift_inner = torch.zeros_like(a)
                shift_inner[ok] = 0.5 * (a[ok] - c[ok]) / denom[ok]
                shift[rows] = shift_inner.clamp(-0.5, 0.5)
            return (peak_idx.to(logits.dtype) - center + shift) / self.cfg.fs

        r = self.cfg.soft_window_radius
        temp = self.cfg.soft_temp
        offsets = torch.arange(-r, r + 1, device=logits.device)
        win_idx = (peak_idx.unsqueeze(-1) + offsets.unsqueeze(0)).clamp(0, n_lags - 1)
        local_logits = torch.gather(logits, dim=-1, index=win_idx)
        local_lags = torch.gather(self.lags_s.unsqueeze(0).expand(b, n_lags), dim=-1, index=win_idx)
        local_probs = F.softmax(temp * local_logits, dim=-1)
        tau_local = (local_probs * local_lags).sum(dim=-1)

        global_probs = F.softmax(logits, dim=-1)
        tau_global = (global_probs * self.lags_s.unsqueeze(0)).sum(dim=-1)
        return 0.7 * tau_local + 0.3 * tau_global

    def forward(
        self,
        x: torch.Tensor,
        max_tau: torch.Tensor | float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, 2, N) -> (tau_hat_seconds (B,), masked_logits (B, L_lags))."""
        if x.ndim == 2:
            x = x.unsqueeze(0)
        gcc_maps, context = self.compute_gcc_maps_and_context(x)
        if isinstance(self.lag_refiner, LagRefiner):
            logits = self.lag_refiner(gcc_maps, context)
        else:
            logits = self.lag_refiner(gcc_maps).squeeze(1)
        logits = self.mask_lags(logits, max_tau)
        tau_hat = self.decode_tau(logits)
        return tau_hat, logits

    @torch.no_grad()
    def predict_tdoa(
        self,
        x: np.ndarray | torch.Tensor,
        max_tau: np.ndarray | float | None = None,
        batch_size: int = 256,
        device: str | torch.device = "cpu",
    ) -> np.ndarray:
        """NumPy helper matching GCCBaseline.tdoa signature."""
        was_training = self.training
        self.eval()
        x_arr = np.asarray(x, dtype=np.float32)
        if x_arr.ndim == 2:
            x_arr = x_arr[None]
        n = len(x_arr)
        bounds = (
            np.broadcast_to(np.asarray(max_tau, dtype=np.float32), (n,)).copy()
            if max_tau is not None
            else None
        )
        taus = np.empty(n, dtype=np.float64)
        for s in range(0, n, batch_size):
            xb = torch.from_numpy(x_arr[s : s + batch_size]).to(device)
            bb = torch.from_numpy(bounds[s : s + batch_size]).to(device) if bounds is not None else None
            tau_b, _ = self.forward(xb, bb)
            taus[s : s + batch_size] = tau_b.cpu().numpy()
        if was_training:
            self.train()
        return taus

    @torch.no_grad()
    def localize(self, x, spacing, c, max_tau=None, batch_size: int = 256) -> np.ndarray:
        """Leak distance from sensor 1 (m), clipped to [0, spacing]."""
        tau = self.predict_tdoa(x, max_tau=max_tau, batch_size=batch_size)
        return np.clip(tdoa_to_position(tau, spacing, c), 0.0, spacing)

    @torch.no_grad()
    def predict_recording_tdoa(
        self,
        x_windows: np.ndarray | torch.Tensor,
        max_tau: float,
        device: str | torch.device = "cpu",
    ) -> float:
        """Aggregate refined correlation logits across all windows of one recording
        and decode a single recording-level TDOA (mirrors field correlator integration)."""
        was_training = self.training
        self.eval()
        xb = torch.as_tensor(x_windows, dtype=torch.float32, device=device)
        if xb.ndim == 2:
            xb = xb.unsqueeze(0)
        _, logits = self.forward(xb, max_tau=max_tau)
        # Coherently average the refined correlation maps across all windows of the recording
        logits_mean = self.mask_lags(logits.mean(dim=0, keepdim=True), max_tau)
        tau = float(self.decode_tau(logits_mean)[0].item())
        if was_training:
            self.train()
        return tau

    @torch.no_grad()
    def run_timed(self, x: np.ndarray, max_tau: float | None = None) -> tuple[np.ndarray, dict]:
        """Stage-timed inference on a single window or batch, matching GCCBaseline.run."""
        self.eval()
        x_t = torch.as_tensor(x, dtype=torch.float32)
        if x_t.ndim == 2:
            x_t = x_t.unsqueeze(0)
        t0 = time.perf_counter()
        gcc_maps, context = self.compute_gcc_maps_and_context(x_t)
        t1 = time.perf_counter()
        logits = (
            self.lag_refiner(gcc_maps, context)
            if isinstance(self.lag_refiner, LagRefiner)
            else self.lag_refiner(gcc_maps).squeeze(1)
        )
        logits = self.mask_lags(logits, max_tau)
        tau = self.decode_tau(logits)
        t2 = time.perf_counter()
        timings = {
            "gcc_features_ms": (t1 - t0) * 1e3,
            "refiner_peak_ms": (t2 - t1) * 1e3,
        }
        return tau.cpu().numpy(), timings

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def flash_size_bytes(self, quantized_int8: bool = True) -> int:
        """Estimated MCU flash footprint in bytes (1 byte/param for INT8, 4 for FP32)."""
        bytes_per_param = 1 if quantized_int8 else 4
        return self.num_parameters() * bytes_per_param


class DeepGCCLoss(nn.Module):
    """Combined Gaussian-smoothed lag-bin KL loss + continuous Huber TDOA loss."""

    def __init__(self, sigma_samples: float = 1.5, huber_delta_ms: float = 0.5, reg_weight: float = 0.5):
        super().__init__()
        self.sigma_samples = sigma_samples
        self.huber_delta_ms = huber_delta_ms
        self.reg_weight = reg_weight

    def forward(
        self,
        logits: torch.Tensor,
        tau_hat: torch.Tensor,
        tau_true: torch.Tensor,
        lags_s: torch.Tensor,
        fs: float = 8000.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        sigma_s = self.sigma_samples / fs
        diff = lags_s.unsqueeze(0) - tau_true.unsqueeze(-1)
        target_logits = -0.5 * (diff / sigma_s).pow(2)
        invalid = logits < -1e8
        target_logits = target_logits.masked_fill(invalid, -1e9)
        target_probs = F.softmax(target_logits, dim=-1)

        log_probs = F.log_softmax(logits, dim=-1)
        kl_loss = F.kl_div(log_probs, target_probs, reduction="batchmean")

        err_ms = (tau_hat - tau_true) * 1e3
        huber_loss = F.huber_loss(err_ms, torch.zeros_like(err_ms), delta=self.huber_delta_ms)

        total = kl_loss + self.reg_weight * huber_loss
        return total, {
            "loss": float(total.item()),
            "kl_loss": float(kl_loss.item()),
            "huber_loss": float(huber_loss.item()),
        }
