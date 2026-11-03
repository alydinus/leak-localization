from __future__ import annotations

import numpy as np


def summarize_errors(err: np.ndarray, prefix: str = "") -> dict:
    """Median, 90th percentile, mean and share within 1 m of absolute position errors (m)."""
    err = np.abs(np.asarray(err, float))
    err = err[np.isfinite(err)]
    if len(err) == 0:
        return {}
    return {
        f"{prefix}median_m": float(np.median(err)),
        f"{prefix}p90_m": float(np.percentile(err, 90)),
        f"{prefix}mean_m": float(err.mean()),
        f"{prefix}within_1m": float((err <= 1.0).mean()),
        f"{prefix}n": int(len(err)),
    }


def snr_threshold(snrs: np.ndarray, medians: np.ndarray, limit_m: float = 1.0) -> float:
    """Lowest swept SNR from which the median error stays <= limit for every higher SNR.

    Returns NaN when even the highest SNR misses the limit.
    """
    snrs = np.asarray(snrs, float)
    medians = np.asarray(medians, float)
    order = np.argsort(snrs)
    snrs, medians = snrs[order], medians[order]
    ok = medians <= limit_m
    if not ok[-1]:
        return float("nan")
    i = len(ok) - 1
    while i > 0 and ok[i - 1]:
        i -= 1
    return float(snrs[i])


def error_cdf(err: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e = np.sort(np.abs(err[np.isfinite(err)]))
    return e, np.arange(1, len(e) + 1) / len(e)
