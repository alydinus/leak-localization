"""Loader for the hydrophone part of the Aghashahi, Sela & Banks (2023) leak dataset.

Mendeley Data DOI 10.17632/tbrnp6vrnj.1. Files are headerless little-endian signed
32-bit PCM at 8 kHz, one file per hydrophone, named T_L_F_B_S#.raw:
  T  topology      BR (branched) | LO (looped)
  L  leak type     CC circumferential crack | LC longitudinal crack | GL gasket
                   | OL orifice | NL no leak
  F  demand        "0.18 LPS" | "0.47 LPS" | ND (no demand) | Transient
  B  background    N (noise on) | NN (no noise)
  S# sensor        H1 | H2
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, resolve
from .preprocess import align_pair, bandpass, frame, resample

NATIVE_FS = 8000
FULL_SCALE = 2.0**31

LEAK_TYPES = {
    "CC": "circumferential crack",
    "LC": "longitudinal crack",
    "GL": "gasket leak",
    "OL": "orifice leak",
    "NL": "no leak",
}
TOPOLOGIES = {"BR": "branched", "LO": "looped"}

_NAME_RE = re.compile(r"^(BR|LO)_(CC|LC|GL|OL|NL)_(.+?)_(N|NN)_(H[12])$")


def parse_name(stem: str) -> dict | None:
    m = _NAME_RE.match(stem)
    if not m:
        return None
    topo, leak, flow, noise, sensor = m.groups()
    return {
        "topology": topo,
        "leak_type": leak,
        "flow": flow.replace(" LPS", ""),
        "background_noise": noise == "N",
        "sensor": sensor,
        "group": f"{topo}_{leak}",
        "pair_id": f"{topo}_{leak}_{flow.replace(' LPS', '')}_{noise}",
    }


def load_raw(path: str | Path) -> np.ndarray:
    """Read one .raw file as float32 in full-scale units ([-1, 1))."""
    return (np.fromfile(path, dtype="<i4") / FULL_SCALE).astype(np.float32)


def build_catalog(root: str | Path) -> pd.DataFrame:
    """One row per H1/H2 recording pair, with lengths and a sync flag.

    `sync_ok` is False when H1 and H2 differ in length: both channels came from one
    two-channel interface, so unequal lengths mean the pair was not captured as one
    synchronized take and its TDOA cannot be trusted.
    """
    root = Path(root)
    rows = {}
    for p in sorted(root.rglob("*.raw")):
        meta = parse_name(p.stem)
        if meta is None:
            continue
        row = rows.setdefault(meta["pair_id"], {k: v for k, v in meta.items() if k != "sensor"})
        # Relative to the project root when possible, so catalog.csv is portable.
        try:
            row[f"path_{meta['sensor']}"] = p.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            row[f"path_{meta['sensor']}"] = str(p)
        row[f"n_{meta['sensor']}"] = p.stat().st_size // 4
    df = pd.DataFrame(rows.values())
    df["n_samples"] = df[["n_H1", "n_H2"]].min(axis=1)
    df["duration_s"] = df["n_samples"] / NATIVE_FS
    df["sync_ok"] = df["n_H1"] == df["n_H2"]
    df["is_leak"] = df["leak_type"] != "NL"
    return df.sort_values("pair_id").reset_index(drop=True)


def background_noise_paths(root: str | Path) -> list[Path]:
    return sorted(Path(root).glob("Background Noise/*.raw"))


def load_pair(row: pd.Series | dict, fs: int = NATIVE_FS) -> np.ndarray:
    """Return a (2, n) array [H1, H2], trimmed to equal length and resampled to `fs`."""
    x1, x2 = align_pair(load_raw(resolve(row["path_H1"])), load_raw(resolve(row["path_H2"])))
    x = np.stack([x1, x2])
    return resample(x, NATIVE_FS, fs).astype(np.float32)


def pair_windows(
    row, fs: int, window: int, hop: int, band=None, filter_order: int = 4
) -> np.ndarray:
    """Windows (n_windows, 2, window) of one pair, band-passed first when `band` is set."""
    x = load_pair(row, fs)
    if band is not None:
        x = bandpass(x, fs, band, filter_order).astype(np.float32)
    return np.ascontiguousarray(frame(x, window, hop).transpose(1, 0, 2))


def real_windows(catalog: pd.DataFrame, fs: int, window: int, hop: int, band=None, filter_order=4):
    """Stack windows from every pair in `catalog`.

    Returns (X, meta) where meta has one row per window. The ground-truth TDOA is 0 for
    leak recordings (leak midway between H1 and H2, per the dataset paper) and NaN for
    no-leak recordings.
    """
    xs, metas = [], []
    for _, row in catalog.iterrows():
        w = pair_windows(row, fs, window, hop, band, filter_order)
        xs.append(w)
        m = pd.DataFrame({"pair_id": row["pair_id"], "window_idx": np.arange(len(w))})
        for col in ("topology", "leak_type", "flow", "background_noise", "group", "is_leak", "sync_ok"):
            m[col] = row[col]
        m["tdoa_true"] = 0.0 if row["is_leak"] else np.nan
        metas.append(m)
    return np.concatenate(xs), pd.concat(metas, ignore_index=True)
