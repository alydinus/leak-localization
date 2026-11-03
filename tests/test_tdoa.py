import numpy as np
import pytest

from leakloc.physics import MATERIALS, position_to_tdoa, tdoa_to_position
from leakloc.tdoa.baseline import GCCBaseline
from leakloc.tdoa.gcc import estimate_tdoa

FS = 8000


def delayed_pair(delay_samples: float, n=4096, snr_db=20.0, seed=0):
    """Broadband source; x2 lags x1 by a fractional delay (positive -> t2 > t1)."""
    rng = np.random.default_rng(seed)
    L = 2 * n
    S = np.fft.rfft(rng.standard_normal(L))
    w = 2 * np.pi * np.fft.rfftfreq(L)
    x1 = np.fft.irfft(S, L)[:n]
    x2 = np.fft.irfft(S * np.exp(-1j * w * delay_samples), L)[:n]
    s = x1.std() / 10 ** (snr_db / 20)
    return x1 + s * rng.standard_normal(n), x2 + s * rng.standard_normal(n)


@pytest.mark.parametrize("weighting", ["cc", "phat", "scot", "roth"])
@pytest.mark.parametrize("delay", [-37.0, 0.0, 12.4, 150.0])
def test_gcc_recovers_delay(weighting, delay):
    x1, x2 = delayed_pair(delay)
    tau = estimate_tdoa(x1, x2, FS, weighting, max_tau=0.05)[0]
    assert abs(tau * FS - delay) < 0.5


def test_position_roundtrip():
    D, c = 40.0, 470.0
    for x in (2.0, 20.0, 37.5):
        assert tdoa_to_position(position_to_tdoa(x, D, c), D, c) == pytest.approx(x)


def test_leak_near_sensor1_gives_positive_tau():
    # Leak near sensor 1 -> wave reaches sensor 2 later -> tau = t2 - t1 > 0.
    assert position_to_tdoa(5.0, 40.0, 470.0) > 0


def test_pvc_testbed_wave_speed_is_plausible():
    assert 400 < MATERIALS["pvc_150_sch80"].wave_speed < 550
    assert 250 < MATERIALS["pe"].wave_speed < 400
    assert MATERIALS["steel"].wave_speed > 1200


def test_baseline_batch_matches_single():
    pairs = np.stack([np.stack(delayed_pair(d, seed=i)) for i, d in enumerate([5, -20, 60])])
    bl = GCCBaseline(fs=FS, weighting="phat")
    batch = bl.tdoa(pairs, max_tau=0.05)
    single = [bl.tdoa(p, max_tau=0.05)[0] for p in pairs]
    np.testing.assert_allclose(batch, single)
