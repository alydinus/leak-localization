"""In-band SNR of the real leak recordings, using the matching no-leak recording
(same topology, demand and background setting) as the noise reference."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dataset import load_pair
from .preprocess import band_power


def recording_band_power(row, fs: int, band) -> np.ndarray:
    """Per-channel in-band power averaged over 1 s blocks (robust to length)."""
    x = load_pair(row, fs)
    n = fs
    blocks = x[:, : x.shape[1] // n * n].reshape(2, -1, n)
    return band_power(blocks, fs, band).mean(axis=1)


def estimate_real_snr(catalog: pd.DataFrame, fs: int = 8000, band=(100.0, 2000.0)) -> pd.DataFrame:
    cat = catalog[catalog.sync_ok]
    power = {r.pair_id: recording_band_power(r, fs, band) for _, r in cat.iterrows()}
    rows = []
    for _, r in cat[cat.is_leak].iterrows():
        ref = cat[
            (~cat.is_leak)
            & (cat.topology == r.topology)
            & (cat.flow == r.flow)
            & (cat.background_noise == r.background_noise)
        ]
        if ref.empty:
            continue
        p_leak, p_ref = power[r.pair_id], power[ref.iloc[0].pair_id]
        # No measurable excess over the no-leak reference -> SNR undefined (NaN).
        excess = np.where(p_leak > p_ref, p_leak - p_ref, np.nan)
        for ch, name in enumerate(("H1", "H2")):
            rows.append(
                {
                    "pair_id": r.pair_id,
                    "topology": r.topology,
                    "leak_type": r.leak_type,
                    "flow": r.flow,
                    "background_noise": r.background_noise,
                    "sensor": name,
                    "power_ratio_db": 10 * np.log10(p_leak[ch] / p_ref[ch]),
                    "snr_db": 10 * np.log10(excess[ch] / p_ref[ch]),
                }
            )
    return pd.DataFrame(rows)
