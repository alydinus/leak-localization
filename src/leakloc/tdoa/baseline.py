"""Classical baseline: Hann taper -> band-pass -> GCC -> peak pick -> TDOA-to-position.

The taper comes first on purpose. With a rectangular window, leakage from the strong
low-frequency content (and the causal filter's start-up transient) appears at the
same instant on both channels and produces a spurious zero-lag GCC peak; on plastic
pipes, where the far sensor's high band is 60-80 dB down, that peak beat the true one
in 7% of noise-free windows. Tapering before the IIR removes it.

Stages are timed separately so the same breakdown can be reported later on the MCU
(filter, correlation, peak/regression).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal.windows import hann

from ..data.preprocess import bandpass


@lru_cache(maxsize=8)
def _hann(n: int) -> np.ndarray:
    return hann(n, sym=False)
from ..physics import tdoa_to_position
from .gcc import gcc, peak_lag


@dataclass
class GCCBaseline:
    fs: int = 8000
    band: tuple[float, float] = (100.0, 2000.0)
    weighting: str = "phat"
    filter_order: int = 4
    prefiltered: bool = False  # True when windows were already band-passed upstream

    def tdoa(self, x: np.ndarray, max_tau: float | np.ndarray | None = None) -> np.ndarray:
        """x: (2, n) or (batch, 2, n). Returns tau = t2 - t1 in seconds."""
        return self.run(x, max_tau)[0]

    def run(self, x: np.ndarray, max_tau=None) -> tuple[np.ndarray, dict]:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 2:
            x = x[None]
        timings = {}
        t0 = time.perf_counter()
        x = x * _hann(x.shape[-1])
        if not self.prefiltered:
            x = bandpass(x, self.fs, self.band, self.filter_order)
        t1 = time.perf_counter()
        timings["filter_ms"] = (t1 - t0) * 1e3

        # Per-sample physical lag bound: one call per distinct bound.
        bounds = np.broadcast_to(np.asarray(max_tau if max_tau is not None else np.nan, float), (len(x),))
        taus = np.empty(len(x))
        t_corr = t_peak = 0.0
        for b in np.unique(bounds):
            sel = np.nonzero((bounds == b) | (np.isnan(b) & np.isnan(bounds)))[0]
            a = time.perf_counter()
            _, r = gcc(x[sel, 0], x[sel, 1], self.fs, self.weighting, None if np.isnan(b) else b, self.band)
            m = time.perf_counter()
            taus[sel] = peak_lag(r, self.fs)
            t_corr += m - a
            t_peak += time.perf_counter() - m
        timings["gcc_ms"] = t_corr * 1e3
        timings["peak_ms"] = t_peak * 1e3
        return taus, timings

    def localize(self, x, spacing, c, max_tau=None) -> np.ndarray:
        """Leak distance from sensor 1 (m), clipped to the segment."""
        tau = self.tdoa(x, max_tau)
        return np.clip(tdoa_to_position(tau, spacing, c), 0.0, spacing)
