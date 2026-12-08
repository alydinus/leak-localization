import numpy as np
import pytest
from leakloc.tdoa.gcc import gcc, estimate_tdoa
from leakloc.sim.simulator import PipeSimulator, Scenario, noise_banks


def test_zero_lag_bound_returns_one_bin():
    x = np.random.default_rng(5).normal(size=256)
    lags, corr = gcc(x, x, 8000, max_tau=0)
    assert lags.shape == corr.shape == (1,)
    assert estimate_tdoa(x, x, 8000, max_tau=0)[0] == 0


@pytest.mark.parametrize('bound', [-1, np.inf, np.nan])
def test_invalid_lag_bounds(bound):
    with pytest.raises(ValueError):
        gcc(np.ones(10), np.ones(10), 8000, max_tau=bound)


def test_real_noise_is_never_silently_replaced():
    sc = Scenario(20, 6, 'pvc', 470, 470, 0.001, noise_kind='real')
    with pytest.raises(ValueError, match='NoiseBank'):
        PipeSimulator().render(sc, 123)


def test_offline_noise_bank_needs_no_download():
    assert noise_banks({'synthetic': {'noise_kinds': ['white', 'pink']}}) == {'train': None, 'val': None, 'test': None}
