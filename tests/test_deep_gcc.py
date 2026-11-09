import numpy as np
import pytest
import torch

from leakloc.models.deep_gcc import DeepGCC, DeepGCCConfig, DeepGCCLoss
from tests.test_tdoa import delayed_pair

FS = 8000


def test_deep_gcc_mcu_footprint_under_budget():
    model = DeepGCC(DeepGCCConfig())
    int8_bytes = model.flash_size_bytes(quantized_int8=True)
    fp32_bytes = model.flash_size_bytes(quantized_int8=False)
    # Must stay strictly under the 256 KB INT8 MCU flash target in docs/proposal.md
    assert int8_bytes <= 256 * 1024
    assert fp32_bytes <= 256 * 1024


@pytest.mark.parametrize("delay_samples", [-25.0, 0.0, 14.3, 80.0])
def test_deep_gcc_initialized_prior_recovers_clean_delay(delay_samples):
    """Thanks to residual initialization over the GCC basis, even an untrained DeepGCC
    must recover clean delays to within 1 sample at high SNR."""
    model = DeepGCC(DeepGCCConfig())
    x1, x2 = delayed_pair(delay_samples, n=4096, snr_db=20.0, seed=42)
    pair = np.stack([x1, x2]).astype(np.float32)
    tau_hat = model.predict_tdoa(pair, max_tau=0.05)[0]
    assert abs(tau_hat * FS - delay_samples) < 1.0


def test_deep_gcc_respects_physical_lag_bound():
    model = DeepGCC(DeepGCCConfig())
    x1, x2 = delayed_pair(120.0, n=4096, snr_db=20.0, seed=7)  # true lag = 15 ms
    pair = np.stack([x1, x2])[None].astype(np.float32)
    # Bound lag search to 5 ms -> prediction must stay within [-5 ms, +5 ms]
    bound = 0.005
    tau_hat = model.predict_tdoa(pair, max_tau=bound)[0]
    assert abs(tau_hat) <= bound + 1.0 / FS


@pytest.mark.parametrize(
    "flags",
    [
        dict(use_time_encoder=True, use_spectral_net=True, use_lag_refiner=True),
        dict(use_time_encoder=False, use_spectral_net=True, use_lag_refiner=True),
        dict(use_time_encoder=True, use_spectral_net=False, use_lag_refiner=True),
        dict(use_time_encoder=False, use_spectral_net=False, use_lag_refiner=True),
        dict(use_time_encoder=False, use_spectral_net=True, use_lag_refiner=False),
    ],
)
def test_deep_gcc_ablation_variants_and_gradients(flags):
    cfg = DeepGCCConfig(**flags)
    model = DeepGCC(cfg)
    model.train()
    loss_fn = DeepGCCLoss()

    x = torch.randn(4, 2, 4096)
    max_tau = torch.tensor([0.04, 0.06, 0.08, 0.05])
    tau_true = torch.tensor([-0.01, 0.0, 0.02, -0.015])

    tau_hat, logits = model(x, max_tau=max_tau)
    loss, stats = loss_fn(logits, tau_hat, tau_true, model.lags_s, fs=cfg.fs)
    loss.backward()

    assert np.isfinite(stats["loss"])
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(grads) > 0
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_augment_channel_swap_and_shifted_real():
    from leakloc.models.augment import augment_real_shifted_batch, swap_channels_randomly

    gen = torch.Generator().manual_seed(123)
    x = torch.randn(8, 2, 4096)
    tau = torch.linspace(-0.02, 0.02, 8)
    x_sw, tau_sw = swap_channels_randomly(x, tau, prob=1.0, generator=gen)
    assert torch.allclose(x_sw[:, 0], x[:, 1])
    assert torch.allclose(tau_sw, -tau)

    # Shifted real batch must produce non-zero target delays within [-0.85*max_tau, +0.85*max_tau]
    x_nl = torch.randn(16, 2, 4096)
    max_tau = 0.042
    x_sh, tau_sh = augment_real_shifted_batch(x, x_nl, max_tau=max_tau, fs=FS, generator=gen)
    assert x_sh.shape == x.shape
    assert (tau_sh.abs() <= 0.85 * max_tau + 1e-6).all()
    assert tau_sh.abs().mean() > 0.005

