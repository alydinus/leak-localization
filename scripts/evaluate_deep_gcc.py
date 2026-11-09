"""Phase 3 (Week 8 — Milestone M3): Deep-GCC evaluation, ablation study, SNR threshold,
failure profiling per material, PC latency and INT8 model size verification.

Needs:
  results/baseline/*.csv (from scripts/run_baseline.py & scripts/evaluate_baseline.py)
  results/deep_gcc/best_model.pt & *.csv (from scripts/train_deep_gcc.py)

Outputs:
  results/deep_gcc/evaluation.json
  results/deep_gcc/ablation.csv
  results/deep_gcc/snr_sweep.csv
  results/deep_gcc/synthetic_test_failures.csv
  reports/figures/deep_gcc_error_cdf.png
  reports/figures/deep_gcc_error_vs_snr.png
  reports/figures/deep_gcc_by_material_and_failures.png
  reports/figures/deep_gcc_ablation.png
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import platform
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
from leakloc.eval.runner import load_real_split, load_synthetic, real_setup, scenario_from_row
from leakloc.models import (
    DeepGCC,
    build_model_config,
    evaluate_model_real,
    evaluate_model_synthetic,
    load_trained_deep_gcc,
    paired_wilcoxon_p,
    train_deep_gcc,
)
from leakloc.physics import tdoa_to_position
from leakloc.sim.simulator import (
    NoiseBank,
    PipeSimulator,
    noise_banks,
    propagation_paths,
    sample_scenario,
    sample_seed,
)
from leakloc.tracking import Run

COLORS = {
    "cc": "#7f8c8d",
    "phat": "#3b6ea5",
    "scot": "#e67e22",
    "deep_gcc": "#1e8449",
}
LABELS = {
    "cc": "CC",
    "phat": "GCC-PHAT",
    "scot": "GCC-SCOT",
    "deep_gcc": "Deep-GCC",
}


def snr_levels_extended(cfg) -> np.ndarray:
    _, b, s = cfg["baseline"]["snr_sweep"]
    # Extend sweep down to -14 dB so we can measure SNR threshold >= 5 dB below PHAT (-6 dB)
    return np.arange(-14.0, b + s / 2, s)


def sweep_synthetic_deep_gcc(cfg, model: DeepGCC) -> pd.DataFrame:
    sig, syn = cfg["signal"], cfg["synthetic"]
    sim = PipeSimulator(sig["fs"], sig["window"], tuple(sig["band"]), noise_banks(cfg)["test"])
    scen, seeds = [], []
    for i in range(cfg["baseline"]["sweep_scenarios"]):
        seed = sample_seed(cfg["seed"], "test", i)
        scen.append(
            sample_scenario(
                np.random.default_rng(seed),
                tuple(syn["spacing_m"]),
                tuple(syn["snr_db"]),
                tuple(syn["noise_kinds"]),
            )
        )
        seeds.append(seed + 1)
    D = np.array([s.spacing for s in scen])
    c = np.array([s.c for s in scen])
    x_true = np.array([s.x_leak for s in scen])
    bound = (D / c).astype(np.float32)

    # Also evaluate classical baselines at -14 and -12 dB so the extended curve is complete
    from leakloc.tdoa.baseline import GCCBaseline

    methods = cfg["baseline"]["methods"]
    rows = []
    for snr in snr_levels_extended(cfg):
        X = np.stack([sim.render(dataclasses.replace(s, snr_db=float(snr)), sd) for s, sd in zip(scen, seeds)])
        tau_dg = model.predict_tdoa(X, max_tau=bound, batch_size=256)
        err_dg = np.abs(np.clip(tdoa_to_position(tau_dg, D, c), 0, D) - x_true)
        rows.append({"source": "synthetic", "snr_db": float(snr), "method": "deep_gcc", **summarize_errors(err_dg)})
        if snr < cfg["baseline"]["snr_sweep"][0]:
            X64 = X.astype(np.float64)
            for m in methods:
                tau_m = GCCBaseline(sig["fs"], tuple(sig["band"]), m).tdoa(X64, D / c)
                err_m = np.abs(np.clip(tdoa_to_position(tau_m, D, c), 0, D) - x_true)
                rows.append({"source": "synthetic", "snr_db": float(snr), "method": m, **summarize_errors(err_m)})
    return pd.DataFrame(rows)


def sweep_real_deep_gcc(cfg, model: DeepGCC, n_windows: int = 300) -> pd.DataFrame:
    sig = cfg["signal"]
    cat = pd.read_csv(resolve("data/processed/catalog.csv"))
    cat = cat[(cat.split == "test") & cat.sync_ok & cat.is_leak]
    X, _ = real_windows(cat, sig["fs"], sig["window"], sig["hop"], band=None)
    X = X[np.linspace(0, len(X) - 1, n_windows).astype(int)].astype(np.float64)
    frac = cfg["synthetic"]["noise_train_fraction"]
    bank = NoiseBank(
        [r[int(len(r) * frac) :] for r in (load_raw(p) for p in background_noise_paths(resolve(cfg["real"]["root"])))]
    )
    rng = np.random.default_rng(cfg["seed"])
    noise = np.stack([[bank.sample(rng, X.shape[-1]) for _ in range(2)] for _ in range(len(X))])
    ps = band_power(X, sig["fs"], tuple(sig["band"]))
    pn = band_power(noise, sig["fs"], tuple(sig["band"]))
    D, c = real_setup(cfg)
    a, b, s = cfg["baseline"]["snr_sweep"]
    rows = []
    for snr in np.arange(a, b + s / 2, s):
        Y = (X + noise * np.sqrt(ps / (pn * 10 ** (snr / 10)))[..., None]).astype(np.float32)
        tau = model.predict_tdoa(Y, max_tau=D / c, batch_size=256)
        rows.append(
            {
                "source": "real+noise",
                "snr_db": float(snr),
                "method": "deep_gcc",
                **summarize_errors(c * np.abs(tau) / 2),
            }
        )
    return pd.DataFrame(rows)


def classify_failures(df: pd.DataFrame, fs: int, tol_s: float = 0.5e-3) -> pd.DataFrame:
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


def measure_latency_deep_gcc(cfg, model: DeepGCC, X: np.ndarray) -> dict:
    n = cfg["baseline"]["latency_windows"]
    model.run_timed(X[0], 0.2)  # warm-up
    stages, totals = [], []
    for i in range(n):
        t0 = time.perf_counter()
        _, tm = model.run_timed(X[i % len(X)], 0.2)
        totals.append((time.perf_counter() - t0) * 1e3)
        stages.append(tm)
    st = pd.DataFrame(stages)
    return {
        "n_windows": n,
        "total_ms_mean": float(np.mean(totals)),
        "total_ms_std": float(np.std(totals)),
        **{f"{k}_mean": float(st[k].mean()) for k in st},
        **{f"{k}_std": float(st[k].std()) for k in st},
    }


def run_ablation_study(
    cfg: dict,
    full_syn_df: pd.DataFrame,
    full_real_df: pd.DataFrame,
    full_model: DeepGCC,
    epochs: int = 4,
    finetune_epochs: int = 2,
    samples_per_epoch: int = 2048,
) -> pd.DataFrame:
    """Train and evaluate architectural ablations on identical seeds and splits."""
    Xs_test, meta_test = load_synthetic(cfg, "test")
    cat = pd.read_csv(resolve("data/processed/catalog.csv"))
    Xr_test, rmeta_test = load_real_split(cfg, "test", cat)

    variants = [
        ("full", "Full Deep-GCC (Time + Spectral + Lag)", None),
        (
            "no_time",
            "w/o TimeEncoder (Spectral + Lag)",
            dict(use_time_encoder=False, use_spectral_net=True, use_lag_refiner=True),
        ),
        (
            "no_spectral",
            "w/o SpectralWeightNet (Time + Lag, NGCC)",
            dict(use_time_encoder=True, use_spectral_net=False, use_lag_refiner=True),
        ),
        (
            "lag_only",
            "LagRefiner only (Classical basis + Lag)",
            dict(use_time_encoder=False, use_spectral_net=False, use_lag_refiner=True),
        ),
        (
            "spectral_only",
            "SpectralWeightNet only (w/o LagRefiner)",
            dict(use_time_encoder=False, use_spectral_net=True, use_lag_refiner=False),
        ),
    ]

    rows = []
    for key, label, overrides in variants:
        if overrides is None:
            syn_df = full_syn_df
            real_df = full_real_df
            m = full_model
        else:
            print(f"\n--- Ablation variant: {label} ---")
            mcfg = build_model_config(cfg, **overrides)
            m, _ = train_deep_gcc(
                cfg,
                model_cfg=mcfg,
                save_path=None,
                epochs=epochs,
                finetune_epochs=finetune_epochs,
                samples_per_epoch=samples_per_epoch,
                verbose=True,
            )
            syn_df = evaluate_model_synthetic(m, Xs_test, meta_test, method_name=key)
            real_df = evaluate_model_real(m, Xr_test, rmeta_test, cfg, method_name=key)

        s_all = summarize_errors(syn_df["err_m"])
        s_pe = summarize_errors(syn_df[syn_df.material.isin(["pe", "pvc"])]["err_m"])
        s_metal = summarize_errors(syn_df[~syn_df.material.isin(["pe", "pvc"])]["err_m"])
        s_refl = summarize_errors(syn_df[syn_df.reflection_heavy]["err_m"])
        r_leak = summarize_errors(real_df[real_df.is_leak]["err_m"])
        r_nl = summarize_errors(real_df[~real_df.is_leak]["midpoint_dist_m"])

        rows.append(
            {
                "variant": key,
                "description": label,
                "params": m.num_parameters(),
                "flash_int8_kb": round(m.flash_size_bytes(True) / 1024.0, 2),
                "syn_median_m": s_all["median_m"],
                "syn_p90_m": s_all["p90_m"],
                "syn_within_1m": s_all["within_1m"],
                "syn_plastic_p90_m": s_pe["p90_m"],
                "syn_plastic_within_1m": s_pe["within_1m"],
                "syn_metal_p90_m": s_metal["p90_m"],
                "syn_refl_heavy_within_1m": s_refl["within_1m"],
                "real_leak_median_m": r_leak["median_m"],
                "real_leak_p90_m": r_leak["p90_m"],
                "real_leak_within_1m": r_leak["within_1m"],
                "real_noleak_median_m": r_nl["median_m"],
            }
        )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--ablation-epochs", type=int, default=4)
    ap.add_argument("--ablation-ft-epochs", type=int, default=2)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    sig = cfg["signal"]
    bl_dir = resolve("results/baseline")
    dg_dir = resolve(cfg.get("deep_gcc", {}).get("out_dir", "results/deep_gcc"))
    figs = resolve("reports/figures")
    figs.mkdir(parents=True, exist_ok=True)

    model = load_trained_deep_gcc(dg_dir / "best_model.pt")
    syn_dg = pd.read_csv(dg_dir / "synthetic_test.csv")
    real_dg = pd.read_csv(dg_dir / "real_test.csv")
    syn_bl = pd.read_csv(bl_dir / "synthetic_test.csv")
    real_bl = pd.read_csv(bl_dir / "real_test.csv")
    sweep_bl = pd.read_csv(bl_dir / "snr_sweep.csv")
    fails_bl = pd.read_csv(bl_dir / "synthetic_test_failures.csv")

    all_methods = [*cfg["baseline"]["methods"], "deep_gcc"]
    syn_all = pd.concat([syn_bl, syn_dg], ignore_index=True)
    real_all = pd.concat([real_bl, real_dg], ignore_index=True)

    results = {
        "platform": f"{platform.processor() or platform.machine()} / {platform.python_version()}",
        "model_size": {
            "num_parameters": model.num_parameters(),
            "flash_int8_kb": round(model.flash_size_bytes(True) / 1024.0, 2),
            "flash_fp32_kb": round(model.flash_size_bytes(False) / 1024.0, 2),
        },
    }

    with Run("deep_gcc_evaluation", {"methods": all_methods}) as run:
        # 1. SNR Sweep & Thresholds -------------------------------------------
        sweep_dg = pd.concat(
            [sweep_synthetic_deep_gcc(cfg, model), sweep_real_deep_gcc(cfg, model)],
            ignore_index=True,
        )
        sweep_all = pd.concat([sweep_bl, sweep_dg], ignore_index=True).drop_duplicates(
            subset=["source", "snr_db", "method"], keep="last"
        )
        sweep_all = sweep_all.sort_values(["source", "method", "snr_db"]).reset_index(drop=True)
        sweep_all.to_csv(dg_dir / "snr_sweep.csv", index=False)

        results["snr_threshold_db"] = {}
        for (src, m), g in sweep_all.groupby(["source", "method"]):
            results["snr_threshold_db"].setdefault(src, {})[m] = snr_threshold(g.snr_db, g.median_m)

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
        for ax, src in zip(axes, ("synthetic", "real+noise")):
            for m in all_methods:
                g = sweep_all[(sweep_all.source == src) & (sweep_all.method == m)]
                lw = 2.0 if m == "deep_gcc" else 1.2
                ax.plot(g.snr_db, g.median_m, "-o", ms=3.5, lw=lw, color=COLORS[m], label=f"{LABELS[m]} med")
                ax.plot(g.snr_db, g.p90_m, "--", lw=lw * 0.8, color=COLORS[m], alpha=0.55, label=f"{LABELS[m]} p90")
                thr = results["snr_threshold_db"][src].get(m, float("nan"))
                if np.isfinite(thr):
                    ax.axvline(thr, color=COLORS[m], ls=":", lw=1.2)
            ax.axhline(1.0, color="k", lw=0.8)
            ax.set_yscale("log")
            ax.set_xlabel("SNR (dB, in band)")
            ax.set_title(
                {
                    "synthetic": "Synthetic test scenarios (n=300)",
                    "real+noise": "Real test leaks + background noise (n=300)",
                }[src]
            )
        axes[0].set_ylabel("localization error (m)")
        axes[0].legend(fontsize=6, ncol=2)
        fig.tight_layout()
        fig.savefig(figs / "deep_gcc_error_vs_snr.png", dpi=150)
        plt.close(fig)

        # 2. Error CDFs -------------------------------------------------------
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
        for m in all_methods:
            lw = 2.2 if m == "deep_gcc" else 1.3
            for ax, d in zip(
                axes,
                (
                    syn_all[syn_all.method == m].err_m,
                    real_all[(real_all.method == m) & real_all.is_leak].err_m,
                ),
            ):
                e, p = error_cdf(d.to_numpy())
                ax.plot(np.maximum(e, 1e-3), p, color=COLORS[m], lw=lw, label=LABELS[m])
        for ax, t in zip(axes, ("Synthetic test (n=2000)", "Real test leak windows (n=1705)")):
            ax.set_xscale("log")
            ax.axvline(1.0, color="k", lw=0.8)
            ax.set_xlabel("localization error (m)")
            ax.set_ylabel("CDF")
            ax.set_title(t)
            ax.legend(fontsize=7.5)
        fig.tight_layout()
        fig.savefig(figs / "deep_gcc_error_cdf.png", dpi=150)
        plt.close(fig)

        # 3. Failure profiling & Per-Material Breakdown -----------------------
        fails_dg = classify_failures(syn_dg, sig["fs"])
        fails_dg.to_csv(dg_dir / "synthetic_test_failures.csv", index=False)
        fails_all = pd.concat([fails_bl, fails_dg], ignore_index=True)
        fails_all["snr_bin"] = pd.cut(
            fails_all.snr_db, [-10, -5, 0, 5, 10, 15, 20], include_lowest=True
        ).astype(str)

        prof = {}
        for m, g in fails_all.groupby("method"):
            bad = g[g.cause != "ok"]
            prof[m] = {
                "failure_rate": float((g.cause != "ok").mean()),
                "cause_share": bad.cause.value_counts(normalize=True).round(3).to_dict(),
                "failure_rate_by_material": g.groupby("material")
                .apply(lambda s: (s.cause != "ok").mean(), include_groups=False)
                .round(3)
                .to_dict(),
                "p90_by_material": g.groupby("material")["err_m"]
                .apply(lambda s: float(np.percentile(s, 90)))
                .round(3)
                .to_dict(),
                "failure_rate_by_snr": g.groupby("snr_bin")
                .apply(lambda s: (s.cause != "ok").mean(), include_groups=False)
                .round(3)
                .to_dict(),
                "failure_rate_reflection_heavy": float((g[g.reflection_heavy].cause != "ok").mean()),
                "failure_rate_reflection_light": float((g[~g.reflection_heavy].cause != "ok").mean()),
            }
        results["failures"] = prof

        mats = ["pe", "pvc", "cast_iron", "ductile_iron", "steel"]
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.7))
        ax = axes[0]
        x_pos = np.arange(len(mats))
        width = 0.20
        for idx_m, m in enumerate(all_methods):
            rates = [prof[m]["failure_rate_by_material"].get(mt, 0.0) * 100.0 for mt in mats]
            ax.bar(x_pos + (idx_m - 1.5) * width, rates, width=width, color=COLORS[m], label=LABELS[m])
        ax.set_xticks(x_pos)
        ax.set_xticklabels(mats)
        ax.set_ylabel("failure rate: error > 1 m (%)")
        ax.set_title("Failure rate by pipe material (synthetic test)")
        ax.legend(fontsize=7.5)

        ax = axes[1]
        bottom = np.zeros(len(all_methods))
        for cause, col in (("reflection", "#e67e22"), ("noise", "#3b6ea5"), ("bound", "#7f8c8d")):
            vals = []
            for m in all_methods:
                g = fails_all[fails_all.method == m]
                vals.append(float((g.cause == cause).mean()) * 100.0)
            v = np.array(vals)
            ax.bar([LABELS[m] for m in all_methods], v, bottom=bottom, color=col, label=cause)
            bottom += v
        ax.set_ylabel("share of all test scenarios (%)")
        ax.set_title("Overall failure breakdown by cause (errors > 1 m)")
        ax.legend(fontsize=7.5)
        fig.tight_layout()
        fig.savefig(figs / "deep_gcc_by_material_and_failures.png", dpi=150)
        plt.close(fig)

        # 4. PC Latency -------------------------------------------------------
        Xs_test, _ = load_synthetic(cfg, "test")
        results["latency_pc"] = measure_latency_deep_gcc(cfg, model, Xs_test[:256])

        # 5. Paired Wilcoxon tests by material and overall --------------------
        results["wilcoxon_p_values"] = {"synthetic_overall": {}, "synthetic_by_material": {}, "real_leak": {}}
        for bm in cfg["baseline"]["methods"]:
            b_syn = syn_bl[syn_bl.method == bm]
            results["wilcoxon_p_values"]["synthetic_overall"][f"deep_gcc_vs_{bm}"] = paired_wilcoxon_p(
                syn_dg["err_m"].to_numpy(), b_syn["err_m"].to_numpy()
            )
            results["wilcoxon_p_values"]["synthetic_by_material"][bm] = {}
            for mt in mats:
                m_dg = syn_dg[syn_dg.material == mt]["err_m"].to_numpy()
                m_bl = b_syn[b_syn.material == bm if False else b_syn.material == mt]["err_m"].to_numpy()
                results["wilcoxon_p_values"]["synthetic_by_material"][bm][mt] = paired_wilcoxon_p(m_dg, m_bl)
            b_real = real_bl[(real_bl.method == bm) & real_bl.is_leak]
            results["wilcoxon_p_values"]["real_leak"][f"deep_gcc_vs_{bm}"] = paired_wilcoxon_p(
                real_dg[real_dg.is_leak]["err_m"].to_numpy(), b_real["err_m"].to_numpy()
            )

        # 6. Ablation Study ---------------------------------------------------
        ablation_df = run_ablation_study(
            cfg,
            syn_dg,
            real_dg,
            model,
            epochs=args.ablation_epochs,
            finetune_epochs=args.ablation_ft_epochs,
        )
        ablation_df.to_csv(dg_dir / "ablation.csv", index=False)
        results["ablation"] = ablation_df.to_dict(orient="records")

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        y_pos = np.arange(len(ablation_df))
        axes[0].barh(y_pos, ablation_df["syn_p90_m"], color="#3b6ea5", height=0.55)
        axes[0].axvline(1.0, color="k", ls="--", lw=0.8)
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(ablation_df["description"], fontsize=7.5)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Synthetic test p90 error (m)")
        axes[0].set_title("Ablation: Synthetic p90 error (lower is better)")

        axes[1].barh(y_pos, ablation_df["real_leak_median_m"], color="#1e8449", height=0.55)
        axes[1].axvline(1.36, color="#c0392b", ls="--", lw=0.9, label="Best baseline (SCOT 1.36 m)")
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels([""] * len(ablation_df))
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Real test leak median error (m)")
        axes[1].set_title("Ablation: Real test median error (lower is better)")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(figs / "deep_gcc_ablation.png", dpi=150)
        plt.close(fig)

        run.log_metrics(
            {
                "latency_deep_gcc_ms": results["latency_pc"]["total_ms_mean"],
                "failure_rate_deep_gcc": results["failures"]["deep_gcc"]["failure_rate"],
            }
        )

    (dg_dir / "evaluation.json").write_text(json.dumps(results, indent=2, default=float))
    print("\n=== Deep-GCC Evaluation Complete ===")
    print(json.dumps({k: v for k, v in results.items() if k != "ablation"}, indent=2, default=float))


if __name__ == "__main__":
    main()
