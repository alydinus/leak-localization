"""Phase 3 (Weeks 6-7): Deep-GCC training, augmentation and real-data fine-tuning pipeline."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from ..config import resolve, seed_everything
from ..eval.metrics import summarize_errors
from ..eval.runner import load_real_split, load_synthetic, real_setup
from ..physics import tdoa_to_position
from .augment import augment_real_shifted_batch, augment_synthetic_batch
from .deep_gcc import DeepGCC, DeepGCCConfig, DeepGCCLoss


def build_model_config(cfg: dict, **overrides) -> DeepGCCConfig:
    sig = cfg["signal"]
    dcfg = cfg.get("deep_gcc", {})
    params = dict(
        fs=int(sig["fs"]),
        n_samples=int(sig["window"]),
        band=tuple(sig["band"]),
        time_channels=int(dcfg.get("time_channels", 2)),
        time_kernel=int(dcfg.get("time_kernel", 15)),
        spec_hidden=int(dcfg.get("spec_hidden", 16)),
        spec_masks=int(dcfg.get("spec_masks", 2)),
        spec_stride=int(dcfg.get("spec_stride", 8)),
        lag_hidden=int(dcfg.get("lag_hidden", 16)),
        lag_kernel=int(dcfg.get("lag_kernel", 7)),
        lag_blocks=int(dcfg.get("lag_blocks", 3)),
        lag_stride=int(dcfg.get("lag_stride", 2)),
        soft_window_radius=int(dcfg.get("soft_window_radius", 4)),
        soft_temp=float(dcfg.get("soft_temp", 12.0)),
    )
    params.update(overrides)
    return DeepGCCConfig(**params)


def evaluate_model_synthetic(
    model: DeepGCC,
    X: np.ndarray,
    meta: pd.DataFrame,
    method_name: str = "deep_gcc",
    batch_size: int = 256,
    device: str = "cpu",
) -> pd.DataFrame:
    """Evaluate a DeepGCC model on synthetic pairs, matching evaluate_synthetic columns."""
    bound = (meta["spacing"] / meta["c"]).to_numpy(dtype=np.float32)
    tau = model.predict_tdoa(X, max_tau=bound, batch_size=batch_size, device=device)
    out = meta.copy()
    out["method"] = method_name
    out["tau_hat"] = tau
    out["tdoa_err_ms"] = (tau - meta["tdoa"]) * 1e3
    D = meta["spacing"].to_numpy()
    out["x_hat"] = np.clip(tdoa_to_position(tau, D, meta["c"].to_numpy()), 0, D)
    out["err_m"] = np.abs(out["x_hat"] - meta["x_leak"])
    x_nom = np.clip(tdoa_to_position(tau, D, meta["c_nominal"].to_numpy()), 0, D)
    out["err_nominal_c_m"] = np.abs(x_nom - meta["x_leak"])
    return out


def evaluate_model_real(
    model: DeepGCC,
    X: np.ndarray,
    meta: pd.DataFrame,
    cfg: dict,
    method_name: str = "deep_gcc",
    batch_size: int = 256,
    device: str = "cpu",
) -> pd.DataFrame:
    """Evaluate a DeepGCC model on real hydrophone windows, matching evaluate_real columns."""
    sig = cfg["signal"]
    D, c = real_setup(cfg)
    tau = model.predict_tdoa(X, max_tau=D / c, batch_size=batch_size, device=device)
    out = meta.copy()
    out["method"] = method_name
    out["tau_hat"] = tau
    out["tau_hat_samples"] = tau * sig["fs"]
    out["err_m"] = np.where(out["is_leak"], c * np.abs(tau) / 2, np.nan)
    out["midpoint_dist_m"] = c * np.abs(tau) / 2
    return out


def evaluate_model_real_recordings(
    model: DeepGCC,
    X: np.ndarray,
    meta: pd.DataFrame,
    cfg: dict,
    method_name: str = "deep_gcc",
    device: str = "cpu",
) -> pd.DataFrame:
    """One estimate per recording from the Deep-GCC probability map averaged over its windows."""
    sig = cfg["signal"]
    D, c = real_setup(cfg)
    rows = []
    for pid, idx in meta.groupby("pair_id").indices.items():
        tau = model.predict_recording_tdoa(X[idx], max_tau=D / c, device=device)
        m = meta.iloc[idx[0]]
        rows.append(
            {
                "pair_id": pid,
                "method": method_name,
                "is_leak": m.is_leak,
                "group": m.group,
                "n_windows": len(idx),
                "tau_hat_samples": tau * sig["fs"],
                "midpoint_dist_m": c * abs(tau) / 2,
            }
        )
    return pd.DataFrame(rows)


def paired_wilcoxon_p(err_a: np.ndarray, err_b: np.ndarray) -> float:
    """One-sided paired Wilcoxon signed-rank p-value testing whether err_a < err_b."""
    a = np.asarray(err_a, dtype=np.float64)
    b = np.asarray(err_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    if len(diff) == 0 or np.allclose(diff, 0.0):
        return 1.0
    return float(wilcoxon(diff, alternative="less", zero_method="zsplit").pvalue)


def train_deep_gcc(
    cfg: dict,
    model_cfg: DeepGCCConfig | None = None,
    save_path: str | Path | None = None,
    epochs: int | None = None,
    finetune_epochs: int | None = None,
    samples_per_epoch: int = 4096,
    device: str = "cpu",
    verbose: bool = True,
) -> tuple[DeepGCC, list[dict]]:
    """Train DeepGCC on synthetic train pairs with Week 7 coherence augmentations,
    followed by shift-equivariant hybrid fine-tuning on real + synthetic train windows.
    Selects the best checkpoint strictly on validation metrics (never touching test).
    """
    seed = int(cfg["seed"])
    seed_everything(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    rng = np.random.default_rng(seed)

    dcfg = cfg.get("deep_gcc", {})
    model_cfg = model_cfg or build_model_config(cfg)
    model = DeepGCC(model_cfg).to(device)

    loss_fn = DeepGCCLoss(
        sigma_samples=float(dcfg.get("sigma_samples", 1.5)),
        huber_delta_ms=float(dcfg.get("huber_delta_ms", 0.5)),
        reg_weight=float(dcfg.get("reg_weight", 0.5)),
    )

    batch_size = int(dcfg.get("batch_size", 128))
    n_epochs = epochs if epochs is not None else int(dcfg.get("epochs", 8))
    n_ft_epochs = finetune_epochs if finetune_epochs is not None else int(dcfg.get("finetune_epochs", 4))
    lr = float(dcfg.get("lr", 3e-3))
    ft_lr = float(dcfg.get("finetune_lr", 8e-4))
    wd = float(dcfg.get("weight_decay", 1e-4))

    swap_prob = float(dcfg.get("swap_prob", 0.5))
    coh_prob = float(dcfg.get("coherence_drop_prob", 0.5))
    int_prob = float(dcfg.get("interferer_prob", 0.35))
    gain_jitter = float(dcfg.get("gain_jitter_db", 2.0))

    # Load synthetic train & val
    X_train, meta_train = load_synthetic(cfg, "train")
    X_val, meta_val = load_synthetic(cfg, "val")
    tau_train = meta_train["tdoa"].to_numpy(dtype=np.float32)
    bound_train = (meta_train["spacing"] / meta_train["c"]).to_numpy(dtype=np.float32)

    # Load real train & val (strictly respecting group split)
    use_real = bool(dcfg.get("use_real", True))
    if not use_real and n_ft_epochs:
        raise ValueError("Real fine-tuning requires use_real=true and the Hydrophone dataset")
    if n_epochs < 1 or samples_per_epoch < 1 or batch_size < 1:
        raise ValueError("epochs, samples_per_epoch and batch_size must be positive")
    if use_real:
        cat = pd.read_csv(resolve("data/processed/catalog.csv"))
        Xr_train, rmeta_train = load_real_split(cfg, "train", cat)
        Xr_val, rmeta_val = load_real_split(cfg, "val", cat)
        D_real, c_real = real_setup(cfg)
        max_tau_real = float(D_real / c_real)
        real_leak_train = torch.from_numpy(Xr_train[rmeta_train.is_leak].astype(np.float32))
        real_nl_train = torch.from_numpy(Xr_train[~rmeta_train.is_leak].astype(np.float32))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total_steps = max(1, n_epochs + n_ft_epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=ft_lr * 0.25)

    history: list[dict] = []
    best_score = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    def eval_val(ep: int, phase: str, train_loss: float, elapsed: float) -> dict:
        syn_df = evaluate_model_synthetic(model, X_val, meta_val, batch_size=256, device=device)
        syn_stats = summarize_errors(syn_df["err_m"], prefix="val_syn_")
        real_stats = {}
        if use_real:
            real_df = evaluate_model_real(model, Xr_val, rmeta_val, cfg, batch_size=256, device=device)
            real_stats = summarize_errors(real_df[real_df.is_leak]["err_m"], prefix="val_real_")
        # Composite validation criterion: synthetic p90 + synthetic median + real val median
        score = (
            0.35 * syn_stats["val_syn_p90_m"]
            + 1.5 * syn_stats["val_syn_median_m"]
            + 0.65 * real_stats.get("val_real_median_m", 0.0)
        )
        row = {
            "epoch": ep,
            "phase": phase,
            "train_loss": train_loss,
            "val_score": float(score),
            "elapsed_s": elapsed,
            **syn_stats,
            **real_stats,
        }
        return row

    # Initial (epoch 0) validation benchmark
    t0 = time.perf_counter()
    row0 = eval_val(0, "init", 0.0, time.perf_counter() - t0)
    history.append(row0)
    best_score = row0["val_score"]
    if verbose:
        print(
            f"[Epoch 00 | init] val_syn_med={row0['val_syn_median_m']:.4f}m "
            f"val_syn_p90={row0['val_syn_p90_m']:.3f}m "
            f"real_validation={use_real}"
        )

    # Stage 1: Pretrain on synthetic train with coherence/interferer augmentations (Weeks 6-7)
    n_total = len(X_train)
    n_sub = min(n_total, samples_per_epoch)
    for ep in range(1, n_epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        perm = rng.permutation(n_total)[:n_sub]
        losses = []
        for s in range(0, n_sub, batch_size):
            idx = perm[s : s + batch_size]
            xb = torch.from_numpy(X_train[idx].astype(np.float32)).to(device)
            tb = torch.from_numpy(tau_train[idx]).to(device)
            bb = torch.from_numpy(bound_train[idx]).to(device)

            xb, tb = augment_synthetic_batch(
                xb,
                tb,
                fs=model_cfg.fs,
                swap_prob=swap_prob,
                coherence_drop_prob=coh_prob,
                interferer_prob=int_prob,
                gain_jitter_db=gain_jitter,
                generator=gen,
            )

            optimizer.zero_grad()
            tau_hat, logits = model(xb, max_tau=bb)
            loss, stats = loss_fn(logits, tau_hat, tb, model.lags_s, fs=model_cfg.fs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(stats["loss"])

        scheduler.step()
        row = eval_val(ep, "pretrain", float(np.mean(losses)), time.perf_counter() - t_ep)
        history.append(row)
        if row["val_score"] < best_score:
            best_score = row["val_score"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(
                f"[Epoch {ep:02d} | pretrain] loss={row['train_loss']:.4f} "
                f"val_syn_med={row['val_syn_median_m']:.4f}m "
                f"val_syn_p90={row['val_syn_p90_m']:.3f}m "
                f"real_validation={use_real} ({row['elapsed_s']:.1f}s)"
            )

    # Stage 2: Hybrid fine-tuning (50% synthetic + 50% time-shifted real train windows)
    for param_group in optimizer.param_groups:
        param_group["lr"] = ft_lr
    ft_sub = min(n_total, samples_per_epoch // 2)
    for ft_ep in range(1, n_ft_epochs + 1):
        ep = n_epochs + ft_ep
        t_ep = time.perf_counter()
        model.train()
        perm = rng.permutation(n_total)[:ft_sub]
        losses = []
        half_b = max(16, batch_size // 2)
        for s in range(0, ft_sub, half_b):
            idx_syn = perm[s : s + half_b]
            xb_syn = torch.from_numpy(X_train[idx_syn].astype(np.float32)).to(device)
            tb_syn = torch.from_numpy(tau_train[idx_syn]).to(device)
            bb_syn = torch.from_numpy(bound_train[idx_syn]).to(device)
            xb_syn, tb_syn = augment_synthetic_batch(
                xb_syn,
                tb_syn,
                fs=model_cfg.fs,
                swap_prob=swap_prob,
                coherence_drop_prob=coh_prob,
                interferer_prob=int_prob,
                gain_jitter_db=gain_jitter,
                generator=gen,
            )

            # Time-shifted real train leak batch + unshifted real train no-leak background
            r_idx = rng.integers(0, len(real_leak_train), size=len(idx_syn))
            xb_real_raw = real_leak_train[r_idx].to(device)
            xb_real, tb_real = augment_real_shifted_batch(
                xb_real_raw,
                real_nl_train,
                max_tau=max_tau_real,
                fs=model_cfg.fs,
                generator=gen,
            )
            bb_real = torch.full((len(idx_syn),), max_tau_real, dtype=torch.float32, device=device)

            xb = torch.cat([xb_syn, xb_real], dim=0)
            tb = torch.cat([tb_syn, tb_real], dim=0)
            bb = torch.cat([bb_syn, bb_real], dim=0)

            optimizer.zero_grad()
            tau_hat, logits = model(xb, max_tau=bb)
            loss, stats = loss_fn(logits, tau_hat, tb, model.lags_s, fs=model_cfg.fs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            losses.append(stats["loss"])

        scheduler.step()
        row = eval_val(ep, "finetune", float(np.mean(losses)), time.perf_counter() - t_ep)
        history.append(row)
        if row["val_score"] < best_score:
            best_score = row["val_score"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(
                f"[Epoch {ep:02d} | finetune] loss={row['train_loss']:.4f} "
                f"val_syn_med={row['val_syn_median_m']:.4f}m "
                f"val_syn_p90={row['val_syn_p90_m']:.3f}m "
                f"val_real_med={row['val_real_median_m']:.3f}m ({row['elapsed_s']:.1f}s)"
            )

    model.load_state_dict(best_state)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_config": model_cfg.to_dict(),
                "state_dict": best_state,
                "best_val_score": best_score,
                "history": history,
            },
            save_path,
        )
    return model, history


def load_trained_deep_gcc(checkpoint_path: str | Path, device: str = "cpu") -> DeepGCC:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    mcfg_dict = dict(ckpt["model_config"])
    mcfg_dict["band"] = tuple(mcfg_dict["band"])
    model = DeepGCC(DeepGCCConfig(**mcfg_dict)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
