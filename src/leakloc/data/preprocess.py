"""Signal conditioning shared by the real-data loader, the simulator and the baselines."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy import signal


@lru_cache(maxsize=16)
def bandpass_sos(fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    return signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")


def bandpass(x: np.ndarray, fs: float, band=(100.0, 2000.0), order: int = 4) -> np.ndarray:
    """Causal Butterworth band-pass along the last axis.

    Causal on purpose: it is what the MCU firmware will run, and applying the same
    filter to both channels leaves their relative delay untouched.
    """
    sos = bandpass_sos(float(fs), float(band[0]), float(band[1]), int(order))
    return signal.sosfilt(sos, x, axis=-1)


def resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if fs_in == fs_out:
        return x
    frac = Fraction(fs_out / fs_in).limit_denominator(1000)
    return signal.resample_poly(x, frac.numerator, frac.denominator, axis=-1)


def align_pair(x1: np.ndarray, x2: np.ndarray, offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Trim a sensor pair to a common length; `offset` > 0 drops samples from x2's start
    (use it to correct a known clock offset found in calibration)."""
    if offset > 0:
        x2 = x2[offset:]
    elif offset < 0:
        x1 = x1[-offset:]
    n = min(len(x1), len(x2))
    return x1[:n], x2[:n]


def frame(x: np.ndarray, window: int, hop: int) -> np.ndarray:
    """Split the last axis into overlapping windows -> (..., n_windows, window)."""
    n = x.shape[-1]
    if n < window:
        return np.empty(x.shape[:-1] + (0, window), dtype=x.dtype)
    starts = np.arange(0, n - window + 1, hop)
    idx = starts[:, None] + np.arange(window)[None, :]
    return x[..., idx]


def band_power(x: np.ndarray, fs: float, band=(100.0, 2000.0)) -> np.ndarray:
    """Mean power of x inside `band` (last axis), computed in the frequency domain."""
    X = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(x.shape[-1], 1.0 / fs)
    m = (f >= band[0]) & (f <= band[1])
    return (np.abs(X[..., m]) ** 2).sum(axis=-1) * 2.0 / x.shape[-1] ** 2
