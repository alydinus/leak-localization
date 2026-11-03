"""Shared loading/evaluation helpers for the baseline scripts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import resolve
from ..data.dataset import real_windows
from ..physics import MATERIALS, tdoa_to_position
from ..sim.simulator import Scenario
from ..tdoa.baseline import GCCBaseline


def load_synthetic(cfg, split: str) -> tuple[np.ndarray, pd.DataFrame]:
    d = resolve(cfg["synthetic"]["out_dir"])
    X = np.load(d / f"{split}.npz")["X"]
    meta = pd.read_csv(d / f"{split}_meta.csv")
    return X, meta


def scenario_from_row(row) -> Scenario:
    refl = []
    if isinstance(row["reflectors"], str) and row["reflectors"]:
        refl = [tuple(float(v) for v in item.split(":")) for item in row["reflectors"].split(";")]
    lo, hi = (float(v) for v in row["src_band"].split("-"))
    return Scenario(
        spacing=row["spacing"], x_leak=row["x_leak"], material=row["material"], c=row["c"],
        c_nominal=row["c_nominal"], beta=row["beta"], reflectors=refl, snr_db=row["snr_db"],
        noise_kind=row["noise_kind"], src_band=(lo, hi), src_tilt=row["src_tilt"],
        gain_mismatch_db=row["gain_mismatch_db"], clock_offset_s=row["clock_offset_s"],
    )


def evaluate_synthetic(X, meta, method: str, fs: int, band, batch: int = 512) -> pd.DataFrame:
    """Per-sample TDOA and position errors. The lag search is bounded by D / c for
    each scenario; positions use the calibrated (true) c and, separately, the
    textbook c of the material."""
    bl = GCCBaseline(fs, tuple(band), method)
    tau = np.empty(len(X))
    bound = (meta["spacing"] / meta["c"]).to_numpy()
    for s in range(0, len(X), batch):
        tau[s : s + batch] = bl.tdoa(X[s : s + batch].astype(np.float64), bound[s : s + batch])
    out = meta.copy()
    out["method"] = method
    out["tau_hat"] = tau
    out["tdoa_err_ms"] = (tau - meta["tdoa"]) * 1e3
    D = meta["spacing"].to_numpy()
    out["x_hat"] = np.clip(tdoa_to_position(tau, D, meta["c"].to_numpy()), 0, D)
    out["err_m"] = np.abs(out["x_hat"] - meta["x_leak"])
    x_nom = np.clip(tdoa_to_position(tau, D, meta["c_nominal"].to_numpy()), 0, D)
    out["err_nominal_c_m"] = np.abs(x_nom - meta["x_leak"])
    return out


def real_setup(cfg) -> tuple[float, float]:
    """(sensor spacing, wave speed) assumed for the testbed."""
    return float(cfg["real"]["sensor_spacing_m"]), MATERIALS[cfg["real"]["material"]].wave_speed


def load_real_split(cfg, split: str, catalog: pd.DataFrame):
    sig = cfg["signal"]
    cat = catalog[(catalog.split == split) & catalog.sync_ok]
    return real_windows(cat, sig["fs"], sig["window"], sig["hop"], tuple(sig["band"]), sig["filter_order"])


def evaluate_real(X, meta, method: str, cfg) -> pd.DataFrame:
    sig = cfg["signal"]
    D, c = real_setup(cfg)
    bl = GCCBaseline(sig["fs"], tuple(sig["band"]), method, prefiltered=True)
    tau = np.concatenate([bl.tdoa(X[s : s + 512], D / c) for s in range(0, len(X), 512)])
    out = meta.copy()
    out["method"] = method
    out["tau_hat"] = tau
    out["tau_hat_samples"] = tau * sig["fs"]
    # Leak at the midpoint: |x_hat - D/2| = c * |tau| / 2.
    out["err_m"] = np.where(out["is_leak"], c * np.abs(tau) / 2, np.nan)
    # Same quantity on no-leak windows, as if a leak sat at the midpoint: the control
    # for whether the estimator is finding a leak or just a zero-lag artefact.
    out["midpoint_dist_m"] = c * np.abs(tau) / 2
    return out


def evaluate_real_recordings(X, meta, method: str, cfg) -> pd.DataFrame:
    """One estimate per recording from the GCC averaged over all its windows
    (what a field correlator does over a long acquisition)."""
    from ..data.preprocess import bandpass  # noqa: F401  (windows are prefiltered)
    from ..tdoa.baseline import _hann
    from ..tdoa.gcc import gcc, peak_lag

    sig = cfg["signal"]
    D, c = real_setup(cfg)
    rows = []
    for pid, idx in meta.groupby("pair_id").indices.items():
        x = X[idx].astype(np.float64) * _hann(X.shape[-1])
        _, r = gcc(x[:, 0], x[:, 1], sig["fs"], method, D / c, tuple(sig["band"]))
        tau = float(peak_lag(r.mean(axis=0), sig["fs"])[0])
        m = meta.iloc[idx[0]]
        rows.append(
            {"pair_id": pid, "method": method, "is_leak": m.is_leak, "group": m.group,
             "n_windows": len(idx), "tau_hat_samples": tau * sig["fs"], "midpoint_dist_m": c * abs(tau) / 2}
        )
    return pd.DataFrame(rows)
