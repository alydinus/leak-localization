import numpy as np

from leakloc.data.preprocess import band_power, bandpass
from leakloc.sim.simulator import PipeSimulator, Scenario, propagation_paths, sample_scenario
from leakloc.tdoa.gcc import estimate_tdoa

FS = 8000


def plain_scenario(**kw):
    base = dict(
        spacing=30.0, x_leak=8.0, material="pvc", c=470.0, c_nominal=470.0, beta=0.002,
        reflectors=[], snr_db=30.0, noise_kind="white", gain_mismatch_db=0.0, clock_offset_s=0.0,
    )
    base.update(kw)
    return Scenario(**base)


def test_clean_high_snr_recovers_label():
    sim = PipeSimulator(FS, 4096)
    sc = plain_scenario()
    x = bandpass(sim.render(sc, seed=1), FS)
    tau = estimate_tdoa(x[0], x[1], FS, "phat", max_tau=sc.spacing / sc.c)[0]
    assert abs(tau - sc.tdoa) * FS < 1.0


def test_snr_is_controlled_in_band():
    sim = PipeSimulator(FS, 4096)
    # Below 0 dB the projection used to recover the scale gets noisy itself.
    for snr in (0.0, 10.0, 20.0):
        sc = plain_scenario(snr_db=snr)
        clean = sim.clean(sc, np.random.default_rng(3))  # same rng stream as render(seed=3)
        y = sim.render(sc, seed=3).astype(np.float64)
        # y = (clean + noise) / s; recover s by projecting onto the clean part.
        s = (clean * clean).sum(axis=-1) / (y * clean).sum(axis=-1)
        noise = y * s[:, None] - clean
        measured = 10 * np.log10(band_power(clean, FS) / band_power(noise, FS))
        np.testing.assert_allclose(measured, snr, atol=0.5)


def test_same_seed_differs_only_by_snr():
    sim = PipeSimulator(FS, 2048)
    a = sim.render(plain_scenario(snr_db=20.0), seed=7)
    b = sim.render(plain_scenario(snr_db=20.0), seed=7)
    np.testing.assert_array_equal(a, b)


def test_reflector_between_leak_and_sensor_only_transmits():
    sc = plain_scenario(reflectors=[(4.0, -1 / 3)])  # between sensor 1 (x=0) and leak (x=8)
    s1, s2 = propagation_paths(sc)
    assert len(s1) == 1 and abs(s1[0][1] - 2 / 3) < 1e-12
    assert len(s2) == 2  # direct + reflection off x=4 travelling back towards sensor 2
    assert abs(s2[1][0] - (4.0 + 26.0)) < 1e-9


def test_sampled_scenarios_are_valid():
    rng = np.random.default_rng(0)
    for _ in range(200):
        sc = sample_scenario(rng)
        assert 0 < sc.x_leak < sc.spacing
        assert abs(sc.tdoa) <= sc.spacing / sc.c + 1e-12
        assert 200 < sc.c < 1500
