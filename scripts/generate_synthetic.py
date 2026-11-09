"""Week 3: generate the synthetic sensor-pair set with known leak positions.

Writes data/synthetic/{train,val,test}.npz (X: float16 (n, 2, window), unit RMS on
channel 1) and {split}_meta.csv (one scenario per row, including the TDOA label).
Every sample is reproducible from (seed, split, index).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from leakloc.config import load_config, resolve
from leakloc.sim.simulator import (
    REFLECTION_HEAVY,
    SPLIT_OFFSET,
    NoiseBank,
    PipeSimulator,
    noise_banks,
    reflection_ratio,
    sample_scenario,
    sample_seed,
)


def generate(cfg, split: str, n: int, banks) -> tuple[np.ndarray, pd.DataFrame]:
    sig, syn = cfg["signal"], cfg["synthetic"]
    sim = PipeSimulator(sig["fs"], sig["window"], tuple(sig["band"]), banks[split])
    X = np.empty((n, 2, sig["window"]), dtype=np.float16)
    rows = []
    for i in range(n):
        seed = sample_seed(cfg["seed"], split, i)
        sc = sample_scenario(
            np.random.default_rng(seed),
            spacing_range=tuple(syn["spacing_m"]),
            snr_range=tuple(syn["snr_db"]),
            noise_kinds=tuple(syn["noise_kinds"]),
        )
        X[i] = sim.render(sc, seed + 1)
        row = sc.to_row()
        row["seed"] = seed
        row["reflection_ratio"] = reflection_ratio(sc)
        rows.append(row)
    meta = pd.DataFrame(rows)
    meta["reflection_heavy"] = meta["reflection_ratio"] >= REFLECTION_HEAVY
    return X, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = resolve(cfg["synthetic"]["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    banks = noise_banks(cfg)
    for split in args.splits:
        n = cfg["synthetic"][f"n_{split}"]
        t = time.perf_counter()
        X, meta = generate(cfg, split, n, banks)
        np.savez_compressed(out / f"{split}.npz", X=X)
        meta.to_csv(out / f"{split}_meta.csv", index=False)
        print(
            f"{split}: {n} pairs in {time.perf_counter() - t:.1f}s | "
            f"reflection-heavy {meta.reflection_heavy.mean():.0%} | "
            f"materials {meta.material.value_counts().to_dict()}"
        )


if __name__ == "__main__":
    main()
