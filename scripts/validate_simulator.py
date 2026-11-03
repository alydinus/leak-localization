"""Week 3: validate the simulator.

1. Labels: on reflection-free, high-SNR scenarios GCC-PHAT must recover the TDOA
   label to within a sample (checks sign convention and delay rendering).
2. Spectra: simulated testbed-like pairs (152 mm sch-80 PVC, hydrants symmetric about
   the leak, tees, recorded background noise, SNR drawn from the real estimates)
   vs the real leak recordings: PSD shape and H1-H2 coherence in the analysis band.
3. Reflections: GCC of a reflection-heavy scenario with the predicted arrival lags.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from leakloc.config import load_config, resolve
from leakloc.data.dataset import background_noise_paths, load_pair, load_raw
from leakloc.data.preprocess import bandpass
from leakloc.data.snr import estimate_real_snr
from leakloc.physics import MATERIALS
from leakloc.sim.simulator import NoiseBank, PipeSimulator, Scenario, _beta, propagation_paths, sample_scenario
from leakloc.tdoa.baseline import GCCBaseline
from leakloc.tdoa.gcc import gcc

NPERSEG = 1024


def testbed_scenario(rng, D, snr_db) -> Scenario:
    m = MATERIALS["pvc_150_sch80"]
    E = m.youngs_modulus * rng.uniform(0.9, 1.1)
    c = float(np.sqrt(2.2e9 / 1000) / np.sqrt(1 + 2 * 2.2e9 * m.inner_radius / (E * m.wall_thickness)))
    refl = [(-rng.uniform(1, 5), rng.uniform(0.3, 0.8)), (D + rng.uniform(1, 5), rng.uniform(0.3, 0.8))]
    refl += [(rng.uniform(0, D), -1 / 3) for _ in range(rng.integers(1, 4))]  # tees
    return Scenario(
        spacing=D, x_leak=D / 2, material=m.name, c=c, c_nominal=m.wave_speed,
        beta=_beta(E, m.inner_radius, m.wall_thickness, m.loss_factor * rng.uniform(0.7, 1.3)),
        reflectors=refl, snr_db=snr_db, noise_kind="real",
        src_band=(rng.uniform(50, 150), rng.uniform(1500, 3500)), src_tilt=rng.uniform(0, 1),
    )


def psd_db(x, fs):
    f, p = signal.welch(x, fs, nperseg=NPERSEG, axis=-1)
    return f, 10 * np.log10(p + 1e-30)


def norm_in_band(f, p_db, band):
    m = (f >= band[0]) & (f <= band[1])
    return p_db - p_db[..., m].mean(axis=-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sig = cfg["signal"]
    fs, band, n = sig["fs"], tuple(sig["band"]), sig["window"]
    figs = resolve("reports/figures")
    figs.mkdir(parents=True, exist_ok=True)
    results = {}
    rng = np.random.default_rng(cfg["seed"])

    # 1. Label check ---------------------------------------------------------
    sim = PipeSimulator(fs, n, band)
    errs = {"cc": [], "phat": []}
    for i in range(500):
        sc = sample_scenario(np.random.default_rng(10_000 + i), snr_range=(30, 30), noise_kinds=("white",), max_joints=0)
        sc.reflectors, sc.gain_mismatch_db, sc.clock_offset_s = [], 0.0, 0.0
        x = sim.render(sc, 10_000 + i)
        for w in errs:
            tau = GCCBaseline(fs, band, w).tdoa(x, max_tau=sc.spacing / sc.c)[0]
            errs[w].append((tau - sc.tdoa) * fs)
    results["label_check"] = {}
    for w, e in errs.items():
        e = np.array(e)
        results["label_check"][w] = {
            "n": len(e),
            "median_abs_err_samples": float(np.median(np.abs(e))),
            "share_within_1_sample": float((np.abs(e) <= 1).mean()),
        }
    fig, ax = plt.subplots(figsize=(5, 3))
    for w, col in (("cc", "#7f8c8d"), ("phat", "#3b6ea5")):
        ax.hist(np.clip(errs[w], -5, 5), bins=41, color=col, alpha=0.6, label=f"GCC-{w.upper()}")
    ax.set_xlabel("estimated TDOA - label (samples, clipped to ±5)")
    ax.set_ylabel("scenarios")
    ax.set_title("Label check: 30 dB, no reflections")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "sim_label_check.png", dpi=150)
    plt.close(fig)

    # 2. Spectral validation -------------------------------------------------
    cat = pd.read_csv(resolve("data/processed/catalog.csv"))
    cat = cat[cat.sync_ok]
    snr = estimate_real_snr(cat, fs, band)
    snr_pool = snr.snr_db.dropna().clip(-10, 30).to_numpy()
    real_leak, real_coh = [], []
    for _, r in cat[cat.is_leak].iterrows():
        x = load_pair(r, fs)
        f, p = psd_db(x, fs)
        real_leak.append(norm_in_band(f, p, band))
        _, coh = signal.coherence(x[0], x[1], fs, nperseg=NPERSEG)
        real_coh.append(coh)
    real_nl = []
    for _, r in cat[~cat.is_leak].iterrows():
        f, p = psd_db(load_pair(r, fs), fs)
        real_nl.append(norm_in_band(f, p, band))

    noise = NoiseBank([load_raw(p) for p in background_noise_paths(resolve(cfg["real"]["root"]))])
    sim_long = PipeSimulator(fs, 8 * fs, band, noise)
    sim_psd, sim_coh = [], []
    for i in range(60):
        sc = testbed_scenario(rng, D=float(cfg["real"]["sensor_spacing_m"]), snr_db=float(rng.choice(snr_pool)))
        x = sim_long.render(sc, 20_000 + i)
        f, p = psd_db(x, fs)
        sim_psd.append(norm_in_band(f, p, band))
        _, coh = signal.coherence(x[0], x[1], fs, nperseg=NPERSEG)
        sim_coh.append(coh)

    real_med = np.median(np.concatenate(real_leak), axis=0)
    nl_med = np.median(np.concatenate(real_nl), axis=0)
    sim_med = np.median(np.concatenate(sim_psd), axis=0)
    m = (f >= band[0]) & (f <= band[1])
    results["spectra"] = {
        "logpsd_pearson_r": float(np.corrcoef(real_med[m], sim_med[m])[0, 1]),
        "log_spectral_distance_db": float(np.sqrt(np.mean((real_med[m] - sim_med[m]) ** 2))),
        "real_vs_noleak_lsd_db": float(np.sqrt(np.mean((real_med[m] - nl_med[m]) ** 2))),
        "coherence_in_band_real": float(np.median(np.array(real_coh)[:, m])),
        "coherence_in_band_sim": float(np.median(np.array(sim_coh)[:, m])),
        "real_snr_db_median": float(snr.snr_db.median()),
        "real_snr_db_iqr": [float(snr.snr_db.quantile(0.25)), float(snr.snr_db.quantile(0.75))],
        "real_share_without_excess_power": float(snr.snr_db.isna().mean()),
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.plot(f, real_med, label="real leak (median)", color="#c0392b")
    ax.plot(f, nl_med, label="real no-leak (median)", color="#7f8c8d", ls="--")
    ax.plot(f, sim_med, label="simulated testbed (median)", color="#3b6ea5")
    ax.axvspan(*band, color="#f1c40f", alpha=0.08)
    ax.set_xlim(0, fs / 2)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("PSD (dB, band-mean = 0)")
    ax.set_title("Power spectral density")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.plot(f, np.median(real_coh, axis=0), color="#c0392b", label="real leak")
    ax.plot(f, np.median(sim_coh, axis=0), color="#3b6ea5", label="simulated")
    ax.axvspan(*band, color="#f1c40f", alpha=0.08)
    ax.set_xlim(0, fs / 2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("magnitude-squared coherence H1-H2")
    ax.set_title("Inter-sensor coherence")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "sim_vs_real_spectra.png", dpi=150)
    plt.close(fig)

    # 3. Reflection illustration ---------------------------------------------
    sc = Scenario(
        spacing=40.0, x_leak=12.0, material="pvc", c=470.0, c_nominal=470.0, beta=0.004,
        reflectors=[(-6.0, 0.8), (46.0, -0.7), (25.0, -1 / 3)], snr_db=10.0, noise_kind="white",
    )
    x = bandpass(sim.render(sc, 7), fs, band)
    paths = propagation_paths(sc)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for w, col in (("cc", "#7f8c8d"), ("phat", "#3b6ea5")):
        lags, r = gcc(x[0], x[1], fs, w, max_tau=0.12, band=band)
        ax.plot(lags * 1e3, r / np.abs(r).max(), color=col, label=f"GCC-{w.upper()}", lw=1)
    shown = set()
    for L1, g1 in paths[0]:
        for L2, g2 in paths[1]:
            lag = (L2 - L1) / sc.c * 1e3
            if abs(lag) < 120 and abs(g1 * g2) > 0.05 and round(lag, 1) not in shown:
                shown.add(round(lag, 1))
                direct = L1 == paths[0][0][0] and L2 == paths[1][0][0]
                ax.axvline(lag, color="#c0392b" if direct else "#e67e22", ls="-" if direct else ":", lw=1)
    ax.set_xlabel("lag (ms)  [red: true TDOA, orange: reflection pairs]")
    ax.set_ylabel("normalised correlation")
    ax.set_title("Reflections create competing correlation peaks (10 dB SNR)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figs / "sim_reflections_gcc.png", dpi=150)
    plt.close(fig)

    out = resolve("results")
    out.mkdir(exist_ok=True)
    (out / "simulator_validation.json").write_text(json.dumps(results, indent=2))
    snr.to_csv(out / "real_snr_estimates.csv", index=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
