"""Generalized cross-correlation (Knapp & Carter 1976) for two-sensor TDOA.

r(tau) = IFFT[ W(f) * conj(X1(f)) * X2(f) ] peaks at tau = t2 - t1.

Weightings:
  cc    W = 1                                  (basic cross-correlation)
  phat  W = 1 / |G12|                          (phase transform)
  scot  W = 1 / sqrt(G11 * G22)                (smoothed coherence transform)
  roth  W = 1 / G11                            (Roth processor)
Auto-spectra for SCOT/Roth are smoothed across frequency; without smoothing, a
single-window SCOT degenerates to PHAT.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import uniform_filter1d

WEIGHTINGS = ("cc", "phat", "scot", "roth")


def _spectra(x1, x2, nfft):
    X1 = sfft.rfft(x1, nfft, axis=-1)
    X2 = sfft.rfft(x2, nfft, axis=-1)
    return X1, X2


def gcc(
    x1: np.ndarray,
    x2: np.ndarray,
    fs: float,
    weighting: str = "phat",
    max_tau: float | None = None,
    band: tuple[float, float] | None = None,
    smooth_bins: int = 16,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lags_s, r) with lags centered on zero and limited to |lag| <= max_tau.

    x1, x2: (..., n) arrays. `band` zeroes the weighted spectrum outside the band so
    whitening weightings do not amplify out-of-band noise.
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"unknown weighting {weighting!r}; choose from {WEIGHTINGS}")
    x1, x2 = np.asarray(x1), np.asarray(x2)
    if x1.shape != x2.shape or x1.ndim == 0 or x1.shape[-1] < 2:
        raise ValueError("channels must have matching shapes and at least two samples")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be positive and finite")
    if max_tau is not None and (not np.isfinite(max_tau) or max_tau < 0):
        raise ValueError("max_tau must be nonnegative and finite")
    if not (np.isfinite(x1).all() and np.isfinite(x2).all()):
        raise ValueError("channels must contain finite samples")
    n = x1.shape[-1]
    nfft = sfft.next_fast_len(2 * n)
    X1, X2 = _spectra(x1, x2, nfft)
    G = np.conj(X1) * X2

    if weighting == "phat":
        G = G / (np.abs(G) + eps)
    elif weighting in ("scot", "roth"):
        # The moving average can leave tiny negative round-off values; clamp them.
        P1 = np.maximum(uniform_filter1d(np.abs(X1) ** 2, smooth_bins, axis=-1), 0.0)
        if weighting == "scot":
            P2 = np.maximum(uniform_filter1d(np.abs(X2) ** 2, smooth_bins, axis=-1), 0.0)
            G = G / (np.sqrt(P1 * P2) + eps)
        else:
            G = G / (P1 + eps)

    if band is not None:
        f = sfft.rfftfreq(nfft, 1.0 / fs)
        G = G * ((f >= band[0]) & (f <= band[1]))

    r = sfft.irfft(G, nfft, axis=-1)
    max_lag = n - 1 if max_tau is None else min(n - 1, int(np.ceil(max_tau * fs)))
    r = (r[..., :1] if max_lag == 0 else
         np.concatenate([r[..., -max_lag:], r[..., : max_lag + 1]], axis=-1))
    lags = np.arange(-max_lag, max_lag + 1) / fs
    return lags, r


def peak_lag(r: np.ndarray, fs: float, interpolate: bool = True) -> np.ndarray:
    """Lag (s) of the largest peak along the last axis, with parabolic sub-sample
    refinement. Returns values relative to the centre of r."""
    r = np.atleast_2d(r)
    k = np.argmax(r, axis=-1)
    center = (r.shape[-1] - 1) // 2
    shift = np.zeros(len(k), dtype=float)
    if interpolate:
        inner = (k > 0) & (k < r.shape[-1] - 1)
        rows = np.nonzero(inner)[0]
        a = r[rows, k[rows] - 1]
        b = r[rows, k[rows]]
        c = r[rows, k[rows] + 1]
        denom = a - 2 * b + c
        ok = np.abs(denom) > 1e-15
        shift[rows[ok]] = 0.5 * (a[ok] - c[ok]) / denom[ok]
    return (k - center + shift) / fs


def estimate_tdoa(x1, x2, fs, weighting="phat", max_tau=None, band=None) -> np.ndarray:
    _, r = gcc(x1, x2, fs, weighting, max_tau, band)
    return peak_lag(r, fs)
