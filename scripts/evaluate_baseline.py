"""Week 5 (M2): baseline evaluation.

  * error vs SNR, -10..+20 dB in 2 dB steps, on (a) 300 fixed synthetic test
    scenarios re-rendered at each SNR and (b) real test-split leak windows mixed with
    held-out background noise; SNR threshold = lowest SNR with median error <= 1 m;
  * sensitivity of the error to the assumed wave speed c;
  * per-stage processing latency on the PC (>= 100 windows);
  * failure profiling: which errors > 1 m land on a reflection-pair lag.

Needs results/baseline/*.csv from run_baseline.py.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from leakloc.config import load_config, resolve, seed_everything
from leakloc.data.dataset import background_noise_paths, load_raw, real_windows
from leakloc.data.preprocess import band_power
from leakloc.eval.metrics import error_cdf, snr_threshold, summarize_errors
from leakloc.eval.runner import real_setup, scenario_from_row
from leakloc.physics import tdoa_to_position
from leakloc.sim.simulator import NoiseBank, PipeSimulator, propagation_paths, sample_scenario
from leakloc.tdoa.baseline import GCCBaseline
from leakloc.tracking import Run

COLORS = {"cc": "#7f8c8d", "phat": "#3b6ea5", "scot": "#c0392b"}


def snr_levels(cfg):
    a, b, s = cfg["baseline"]["snr_sweep"]
    return np.arange(a, b + s / 2, s)


def sweep_synthetic(cfg, methods):
    """Same scenarios and waveforms at every SNR; only the mixing ratio changes."""
    from generate_synthetic import noise_banks, sample_seed

    sig, syn = cfg["signal"], cfg["synthetic"]
    sim = PipeSimulator(sig["fs"], sig["window"], tuple(sig["band"]), noise_banks(cfg)["test"])
    scen, seeds = [], []
    for i in range(cfg["baseline"]["sweep_scenarios"]):
        seed = sample_seed(cfg["seed"], "test", i)
        scen.append(
            sample_scenario(np.random.default_rng(seed), tuple(syn["spacing_m"]), tuple(syn["snr_db"]), tuple(syn["noise_kinds"]))
        )
        seeds.append(seed + 1)
    D = np.array([s.spacing for s in scen])
    c = np.array([s.c for s in scen])
    x_true = np.array([s.x_leak for s in scen])
    rows = []
    for snr in snr_levels(cfg):
        X = np.stack([sim.render(_with_snr(s, snr), sd) for s, sd in zip(scen, seeds)]).astype(np.float64)
        for m in methods:
            tau = GCCBaseline(sig["fs"], tuple(sig["band"]), m).tdoa(X, D / c)
            err = np.abs(np.clip(tdoa_to_position(tau, D, c), 0, D) - x_true)
            rows.append({"source": "synthetic", "snr_db": snr, "method": m, **summarize_errors(err)})
    return pd.DataFrame(rows)


def _with_snr(sc, snr):
    from dataclasses import replace

    return replace(sc, snr_db=float(snr))


def sweep_real(cfg, methods, n_windows=300):
    """Real test leak windows + held-out background noise at a controlled in-band SNR
    (relative to the recording, which already contains the testbed's own noise)."""
    sig = cfg["signal"]
    cat = pd.read_csv(resolve("data/processed/catalog.csv"))
    cat = cat[(cat.split == "test") & cat.sync_ok & cat.is_leak]
    X, _ = real_windows(cat, sig["fs"], sig["window"], sig["hop"], band=None)
    X = X[np.linspace(0, len(X) - 1, n_windows).astype(int)].astype(np.float64)
    frac = cfg["synthetic"]["noise_train_fraction"]
    bank = NoiseBank([r[int(len(r) * frac) :] for r in (load_raw(p) for p in background_noise_paths(resolve(cfg["real"]["root"])))])
    rng = np.random.default_rng(cfg["seed"])
    noise = np.stack([[bank.sample(rng, X.shape[-1]) for _ in range(2)] for _ in range(len(X))])
    ps = band_power(X, sig["fs"], tuple(sig["band"]))
    pn = band_power(noise, sig["fs"], tuple(sig["band"]))
    D, c = real_setup(cfg)
    rows = []
    for snr in snr_levels(cfg):
        Y = X + noise * np.sqrt(ps / (pn * 10 ** (snr / 10)))[..., None]
        for m in methods:
            tau = GCCBaseline(sig["fs"], tuple(sig["band"]), m).tdoa(Y, D / c)
            rows.append({"source": "real+noise", "snr_db": snr, "method": m, **summarize_errors(c * np.abs(tau) / 2)})
    return pd.DataFrame(rows)


def latency(cfg, methods, X):
    sig = cfg["signal"]
    n = cfg["baseline"]["latency_windows"]
    out = {}
    for m in methods:
        bl = GCCBaseline(sig["fs"], tuple(sig["band"]), m)
        bl.run(X[0].astype(np.float64), 0.2)  # warm-up
        stages, totals = [], []
        for i in range(n):
            t = time.perf_counter()
            _, tm = bl.run(X[i % len(X)].astype(np.float64), 0.2)
            totals.append((time.perf_counter() - t) * 1e3)
            stages.append(tm)
        st = pd.DataFrame(stages)
        out[m] = {
            "n_windows": n,
            "total_ms_mean": float(np.mean(totals)),
            "total_ms_std": float(np.std(totals)),
            **{f"{k}_mean": float(st[k].mean()) for k in st},
            **{f"{k}_std": float(st[k].std()) for k in st},
        }
    return out


def classify_failures(df: pd.DataFrame, fs: int, tol_s: float = 0.5e-3) -> pd.DataFrame:
    """Label each error > 1 m: 'reflection' if the picked lag is within tol of a
    reflection-pair lag, 'bound' if it sits at the search limit, else 'noise'."""
    causes = []
    for _, r in df.iterrows():
        if r.err_m <= 1.0:
            causes.append("ok")
            continue
        sc = scenario_from_row(r)
        p1, p2 = propagation_paths(sc)
        lags = [(L2 - L1) / sc.c for i, (L1, _) in enumerate(p1) for j, (L2, _) in enumerate(p2) if i or j]
        bound = sc.spacing / sc.c
        if lags and np.min(np.abs(np.array(lags) - r.tau_hat)) < tol_s:
            causes.append("reflection")
        elif abs(abs(r.tau_hat) - bound) < 2 / fs:
            causes.append("bound")
        else:
            causes.append("noise")
    out = df.copy()
    out["cause"] = causes
    return out


def main():
    sys.path.insert(0, str(resolve("scripts")))  # for generate_synthetic helpers
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    sig = cfg["signal"]
    methods = cfg["baseline"]["methods"]
    res_dir = resolve("results/baseline")
    figs = resolve("reports/figures")
    syn = pd.read_csv(res_dir / "synthetic_test.csv")
    real = pd.read_csv(res_dir / "real_test.csv")
    results = {"platform": f"{platform.processor() or platform.machine()} / {platform.python_version()}"}

    with Run("baseline_evaluation", {"methods": methods, "snr_sweep": cfg["baseline"]["snr_sweep"]}) as run:
        # SNR sweeps --------------------------------------------------------------
        sweep = pd.concat([sweep_synthetic(cfg, methods), sweep_real(cfg, methods)], ignore_index=True)
        sweep.to_csv(res_dir / "snr_sweep.csv", index=False)
        results["snr_threshold_db"] = {}
        for (src, m), g in sweep.groupby(["source", "method"]):
            results["snr_threshold_db"].setdefault(src, {})[m] = snr_threshold(g.snr_db, g.median_m)
        run.log_metrics(
            {f"snr_thr_{s}_{m}".replace("+", "_"): v for s, d in results["snr_threshold_db"].items() for m, v in d.items() if np.isfinite(v)}
        )

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
        for ax, src in zip(axes, ("synthetic", "real+noise")):
            for m in methods:
                g = sweep[(sweep.source == src) & (sweep.method == m)]
                ax.plot(g.snr_db, g.median_m, "-o", ms=3, color=COLORS[m], label=f"{m.upper()} median")
                ax.plot(g.snr_db, g.p90_m, "--", color=COLORS[m], alpha=0.6, label=f"{m.upper()} p90")
                thr = results["snr_threshold_db"][src][m]
                if np.isfinite(thr):
                    ax.axvline(thr, color=COLORS[m], ls=":", lw=1)
            ax.axhline(1.0, color="k", lw=0.8)
            ax.set_yscale("log")
            ax.set_xlabel("SNR (dB, in band)")
            ax.set_title({"synthetic": "Synthetic test scenarios (n=300)", "real+noise": "Real test leaks + background noise (n=300)"}[src])
        axes[0].set_ylabel("localization error (m)")
        axes[0].legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(figs / "baseline_error_vs_snr.png", dpi=150)
        plt.close(fig)

        # Error CDFs ------------------------------------------------------------
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        for m in methods:
            for ax, d in zip(axes, (syn[syn.method == m].err_m, real[(real.method == m) & real.is_leak].err_m)):
                e, p = error_cdf(d.to_numpy())
                ax.plot(np.maximum(e, 1e-3), p, color=COLORS[m], label=m.upper())
        for ax, t in zip(axes, ("Synthetic test (n=2000)", "Real test leak windows (n=1705)")):
            ax.set_xscale("log")
            ax.axvline(1.0, color="k", lw=0.8)
            ax.set_xlabel("localization error (m)")
            ax.set_ylabel("CDF")
            ax.set_title(t)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figs / "baseline_error_cdf.png", dpi=150)
        plt.close(fig)

        # Wave-speed sensitivity -------------------------------------------------
        rows = []
        for m in methods:
            g = syn[syn.method == m]
            for k in cfg["baseline"]["c_scale"]:
                x = np.clip(tdoa_to_position(g.tau_hat, g.spacing, g.c * k), 0, g.spacing)
                rows.append({"method": m, "c_scale": k, **summarize_errors(np.abs(x - g.x_leak))})
        csens = pd.DataFrame(rows)
        csens.to_csv(res_dir / "c_sensitivity.csv", index=False)
        results["c_sensitivity"] = {
            m: {f"{r.c_scale:.2f}": {"median_m": r.median_m, "p90_m": r.p90_m} for r in g.itertuples()}
            for m, g in csens.groupby("method")
        }
        fig, ax = plt.subplots(figsize=(5, 3.4))
        for m, g in csens.groupby("method"):
            ax.plot((g.c_scale - 1) * 100, g.median_m, "-o", ms=3, color=COLORS[m], label=m.upper())
        ax.axhline(1.0, color="k", lw=0.8)
        ax.set_xlabel("error in assumed wave speed (%)")
        ax.set_ylabel("median localization error (m)")
        ax.set_title("Sensitivity to wave speed (synthetic test)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figs / "baseline_c_sensitivity.png", dpi=150)
        plt.close(fig)

        # Latency ------------------------------------------------------------------
        from leakloc.eval.runner import load_synthetic

        Xs, _ = load_synthetic(cfg, "test")
        results["latency_pc"] = latency(cfg, methods, Xs[:256])
        run.log_metrics({f"latency_{m}_ms": v["total_ms_mean"] for m, v in results["latency_pc"].items()})
        fig, ax = plt.subplots(figsize=(5, 3.2))
        bottom = np.zeros(len(methods))
        for stage, col in (("filter_ms", "#95a5a6"), ("gcc_ms", "#3b6ea5"), ("peak_ms", "#e67e22")):
            v = np.array([results["latency_pc"][m][f"{stage}_mean"] for m in methods])
            ax.bar([m.upper() for m in methods], v, bottom=bottom, color=col, label=stage.replace("_ms", ""))
            bottom += v
        ax.set_ylabel("ms per 4096-sample window (PC)")
        ax.set_title("Baseline latency by stage")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figs / "baseline_latency.png", dpi=150)
        plt.close(fig)

        # Failure profiling ------------------------------------------------------
        fails = classify_failures(syn, sig["fs"])
        fails.to_csv(res_dir / "synthetic_test_failures.csv", index=False)
        fails["snr_bin"] = pd.cut(fails.snr_db, [-10, -5, 0, 5, 10, 15, 20], include_lowest=True).astype(str)
        prof = {}
        for m, g in fails.groupby("method"):
            bad = g[g.cause != "ok"]
            prof[m] = {
                "failure_rate": float((g.cause != "ok").mean()),
                "cause_share": bad.cause.value_counts(normalize=True).round(3).to_dict(),
                "failure_rate_by_material": g.groupby("material").apply(lambda s: (s.cause != "ok").mean(), include_groups=False).round(3).to_dict(),
                "failure_rate_by_snr": g.groupby("snr_bin").apply(lambda s: (s.cause != "ok").mean(), include_groups=False).round(3).to_dict(),
                "failure_rate_by_noise": g.groupby("noise_kind").apply(lambda s: (s.cause != "ok").mean(), include_groups=False).round(3).to_dict(),
                "failure_rate_reflection_heavy": float((g[g.reflection_heavy].cause != "ok").mean()),
                "failure_rate_reflection_light": float((g[~g.reflection_heavy].cause != "ok").mean()),
            }
        results["failures"] = prof
        mats = sorted(fails.material.unique())
        fig, axes = plt.subplots(1, len(methods), figsize=(11, 3.4), sharey=True)
        for ax, m in zip(axes, methods):
            g = fails[fails.method == m]
            bottom = np.zeros(len(mats))
            for cause, col in (("reflection", "#e67e22"), ("noise", "#3b6ea5"), ("bound", "#7f8c8d")):
                v = np.array([((g.material == mt) & (g.cause == cause)).sum() / max((g.material == mt).sum(), 1) for mt in mats])
                ax.bar(mats, v, bottom=bottom, color=col, label=cause)
                bottom += v
            ax.set_title(f"{m.upper()}: errors > 1 m")
            ax.tick_params(axis="x", rotation=35, labelsize=7)
        axes[0].set_ylabel("share of test scenarios")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figs / "baseline_failures.png", dpi=150)
        plt.close(fig)

    (res_dir / "evaluation.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps({k: v for k, v in results.items() if k != "c_sensitivity"}, indent=1, default=float))


if __name__ == "__main__":
    main()
