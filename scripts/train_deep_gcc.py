"""Phase 3 (Weeks 6-7): Train Deep-GCC on synthetic pairs + shift-equivariant real fine-tuning,
and benchmark on the synthetic and real test sets against CC / PHAT / SCOT.

Outputs:
  results/deep_gcc/best_model.pt
  results/deep_gcc/history.csv
  results/deep_gcc/{synthetic_test,real_test,real_test_recordings}.csv
  results/deep_gcc/summary.json
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
from scipy.stats import mannwhitneyu

from leakloc.config import load_config, resolve, seed_everything
from leakloc.eval.metrics import summarize_errors
from leakloc.eval.runner import load_real_split, load_synthetic, real_setup
from leakloc.models import (
    build_model_config,
    evaluate_model_real,
    evaluate_model_real_recordings,
    evaluate_model_synthetic,
    paired_wilcoxon_p,
    train_deep_gcc,
)
from leakloc.tracking import Run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--finetune-epochs", type=int, default=None)
    ap.add_argument("--samples-per-epoch", type=int, default=3200)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    out = resolve(cfg.get("deep_gcc", {}).get("out_dir", "results/deep_gcc"))
    out.mkdir(parents=True, exist_ok=True)

    mcfg = build_model_config(cfg)
    ckpt_path = out / "best_model.pt"

    with Run("deep_gcc_train", {"model": mcfg.to_dict(), "seed": cfg["seed"]}) as run:
        model, history = train_deep_gcc(
            cfg,
            model_cfg=mcfg,
            save_path=ckpt_path,
            epochs=args.epochs,
            finetune_epochs=args.finetune_epochs,
            samples_per_epoch=args.samples_per_epoch,
            verbose=True,
        )
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

        # Evaluate on test splits (strictly after model selection on val is complete)
        Xs_test, meta_test = load_synthetic(cfg, "test")
        cat = pd.read_csv(resolve("data/processed/catalog.csv"))
        Xr_test, rmeta_test = load_real_split(cfg, "test", cat)
        D_real, c_real = real_setup(cfg)

        syn_res = evaluate_model_synthetic(model, Xs_test, meta_test, method_name="deep_gcc")
        real_res = evaluate_model_real(model, Xr_test, rmeta_test, cfg, method_name="deep_gcc")
        rec_res = evaluate_model_real_recordings(model, Xr_test, rmeta_test, cfg, method_name="deep_gcc")

        syn_res.to_csv(out / "synthetic_test.csv", index=False)
        real_res.to_csv(out / "real_test.csv", index=False)
        rec_res.to_csv(out / "real_test_recordings.csv", index=False)

        syn_summary = summarize_errors(syn_res["err_m"])
        syn_summary.update(summarize_errors(syn_res["err_nominal_c_m"], "nominal_c_"))
        for flag, sub in syn_res.groupby("reflection_heavy"):
            syn_summary.update(
                summarize_errors(sub["err_m"], "reflection_heavy_" if flag else "reflection_light_")
            )
        syn_summary["by_material"] = {
            mat: summarize_errors(sub["err_m"]) for mat, sub in syn_res.groupby("material")
        }

        leak = real_res[real_res.is_leak]
        nl = real_res[~real_res.is_leak]
        real_summary = summarize_errors(leak["err_m"])
        real_summary["share_tau_within_1_sample"] = float((leak.tau_hat_samples.abs() <= 1).mean())

        real_control = {
            **summarize_errors(nl["midpoint_dist_m"]),
            "share_tau_within_1_sample": float((nl.tau_hat_samples.abs() <= 1).mean()),
            "mannwhitney_p_leak_closer": float(
                mannwhitneyu(leak["midpoint_dist_m"], nl["midpoint_dist_m"], alternative="less").pvalue
            ),
        }

        rec_summary = {
            "leak_median_m": float(rec_res[rec_res.is_leak].midpoint_dist_m.median()),
            "no_leak_median_m": float(rec_res[~rec_res.is_leak].midpoint_dist_m.median()),
            "leak_share_within_1_sample": float((rec_res[rec_res.is_leak].tau_hat_samples.abs() <= 1).mean()),
            "no_leak_share_within_1_sample": float(
                (rec_res[~rec_res.is_leak].tau_hat_samples.abs() <= 1).mean()
            ),
            "n_leak": int(rec_res.is_leak.sum()),
            "n_no_leak": int((~rec_res.is_leak).sum()),
        }

        # Paired Wilcoxon signed-rank tests against classical baselines (if available)
        wilcoxon_tests = {"synthetic_test": {}, "real_test": {}}
        bl_syn_path = resolve("results/baseline/synthetic_test.csv")
        bl_real_path = resolve("results/baseline/real_test.csv")
        if bl_syn_path.exists():
            bl_syn = pd.read_csv(bl_syn_path)
            for bm in cfg["baseline"]["methods"]:
                sub = bl_syn[bl_syn.method == bm]
                if len(sub) == len(syn_res):
                    wilcoxon_tests["synthetic_test"][f"deep_gcc_less_than_{bm}_p"] = paired_wilcoxon_p(
                        syn_res["err_m"].to_numpy(), sub["err_m"].to_numpy()
                    )
        if bl_real_path.exists():
            bl_real = pd.read_csv(bl_real_path)
            for bm in cfg["baseline"]["methods"]:
                sub = bl_real[(bl_real.method == bm) & bl_real.is_leak]
                if len(sub) == len(leak):
                    wilcoxon_tests["real_test"][f"deep_gcc_less_than_{bm}_p"] = paired_wilcoxon_p(
                        leak["err_m"].to_numpy(), sub["err_m"].to_numpy()
                    )

        summary = {
            "model_size": {
                "num_parameters": model.num_parameters(),
                "flash_int8_bytes": model.flash_size_bytes(quantized_int8=True),
                "flash_fp32_bytes": model.flash_size_bytes(quantized_int8=False),
                "flash_int8_kb": round(model.flash_size_bytes(quantized_int8=True) / 1024.0, 2),
                "mcu_budget_kb": 256.0,
            },
            "synthetic_test": syn_summary,
            "real_test": real_summary,
            "real_control_no_leak": real_control,
            "real_recording_level": rec_summary,
            "paired_wilcoxon": wilcoxon_tests,
        }

        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        run.log_metrics(
            {
                "syn_deep_gcc_median_m": syn_summary["median_m"],
                "syn_deep_gcc_p90_m": syn_summary["p90_m"],
                "syn_deep_gcc_within_1m": syn_summary["within_1m"],
                "real_deep_gcc_median_m": real_summary["median_m"],
                "real_deep_gcc_p90_m": real_summary["p90_m"],
                "real_deep_gcc_within_1m": real_summary["within_1m"],
                "flash_int8_kb": summary["model_size"]["flash_int8_kb"],
            }
        )
        run.log_artifact(out / "summary.json")
        run.log_artifact(ckpt_path)

    print("\n=== Deep-GCC Test Summary ===")
    print(
        f"Model size: {summary['model_size']['num_parameters']} params "
        f"({summary['model_size']['flash_int8_kb']} KB INT8 <= 256 KB budget)"
    )
    print(
        f"Synthetic test: median={syn_summary['median_m']:.4f} m | "
        f"p90={syn_summary['p90_m']:.3f} m | <=1m={syn_summary['within_1m']:.1%}"
    )
    print(
        f"Real test (leak): median={real_summary['median_m']:.3f} m | "
        f"p90={real_summary['p90_m']:.3f} m | <=1m={real_summary['within_1m']:.1%}"
    )
    print(
        f"Real control (no-leak): median={real_control['median_m']:.3f} m | "
        f"Mann-Whitney p={real_control['mannwhitney_p_leak_closer']:.2e}"
    )
    print(
        f"Real recording-level: leak={rec_summary['leak_median_m']:.3f} m vs "
        f"no-leak={rec_summary['no_leak_median_m']:.3f} m"
    )
    print("Paired Wilcoxon p-values:", json.dumps(wilcoxon_tests, indent=2))


if __name__ == "__main__":
    main()
