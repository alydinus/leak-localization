"""Week 4: classical TDOA baseline (CC, GCC-PHAT, GCC-SCOT) on the synthetic test set
and the real test split.

Outputs results/baseline/{synthetic,real}_test.csv (per window), summary.json, and
an MLflow / runs/ entry.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
from scipy.stats import mannwhitneyu

from leakloc.config import load_config, resolve, seed_everything
from leakloc.eval.metrics import summarize_errors
from leakloc.eval.runner import (
    evaluate_real,
    evaluate_real_recordings,
    evaluate_synthetic,
    load_real_split,
    load_synthetic,
    real_setup,
)
from leakloc.tracking import Run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    sig = cfg["signal"]
    methods = cfg["baseline"]["methods"]
    out = resolve("results/baseline")
    out.mkdir(parents=True, exist_ok=True)

    Xs, meta = load_synthetic(cfg, "test")
    catalog = pd.read_csv(resolve("data/processed/catalog.csv"))
    Xr, rmeta = load_real_split(cfg, "test", catalog)
    D, c = real_setup(cfg)

    summary = {"synthetic_test": {}, "real_test": {}, "real_control_no_leak": {}, "real_recording_level": {}}
    with Run("baseline_gcc", {"methods": methods, **sig, "real_spacing_m": D, "real_c": c}) as run:
        syn, real, recs = [], [], []
        for m in methods:
            r = evaluate_synthetic(Xs, meta, m, sig["fs"], sig["band"])
            syn.append(r)
            s = summarize_errors(r["err_m"])
            s.update(summarize_errors(r["err_nominal_c_m"], "nominal_c_"))
            for flag, sub in r.groupby("reflection_heavy"):
                s.update(summarize_errors(sub["err_m"], "reflection_heavy_" if flag else "reflection_light_"))
            summary["synthetic_test"][m] = s

            rr = evaluate_real(Xr, rmeta, m, cfg)
            real.append(rr)
            leak = rr[rr.is_leak]
            s = summarize_errors(leak["err_m"])
            s["share_tau_within_1_sample"] = float((leak.tau_hat_samples.abs() <= 1).mean())
            summary["real_test"][m] = s
            nl = rr[~rr.is_leak]
            summary["real_control_no_leak"][m] = {
                **summarize_errors(nl["midpoint_dist_m"]),
                "share_tau_within_1_sample": float((nl.tau_hat_samples.abs() <= 1).mean()),
            }
            # Does the leak/no-leak difference in |tau| exceed chance? (one-sided)
            summary["real_control_no_leak"][m]["mannwhitney_p_leak_closer"] = float(
                mannwhitneyu(leak["midpoint_dist_m"], nl["midpoint_dist_m"], alternative="less").pvalue
            )
            rec = evaluate_real_recordings(Xr, rmeta, m, cfg)
            recs.append(rec)
            summary["real_recording_level"][m] = {
                "leak_median_m": float(rec[rec.is_leak].midpoint_dist_m.median()),
                "no_leak_median_m": float(rec[~rec.is_leak].midpoint_dist_m.median()),
                "leak_share_within_1_sample": float((rec[rec.is_leak].tau_hat_samples.abs() <= 1).mean()),
                "no_leak_share_within_1_sample": float((rec[~rec.is_leak].tau_hat_samples.abs() <= 1).mean()),
                "n_leak": int(rec.is_leak.sum()),
                "n_no_leak": int((~rec.is_leak).sum()),
            }
            run.log_metrics({f"syn_{m}_{k}": v for k, v in summary["synthetic_test"][m].items()})
            run.log_metrics({f"real_{m}_{k}": v for k, v in summary["real_test"][m].items()})

        pd.concat(syn).to_csv(out / "synthetic_test.csv", index=False)
        pd.concat(real).to_csv(out / "real_test.csv", index=False)
        pd.concat(recs).to_csv(out / "real_test_recordings.csv", index=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        run.log_artifact(out / "summary.json")

    for part, res in summary.items():
        print(f"\n== {part}")
        for m, s in res.items():
            print(f"  {m:5s} " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items() if not k.startswith("reflection") and not k.startswith("nominal")))


if __name__ == "__main__":
    main()
