# Progress note — Week 4 (23–27 Nov 2026): classical TDOA baseline

**Done**
- `leakloc.tdoa.gcc`: CC, PHAT, SCOT and Roth weightings with a band-limited weighting, physical lag bound
  |τ| ≤ D/c, and parabolic sub-sample peak.
- `leakloc.tdoa.baseline.GCCBaseline`: taper → band-pass → GCC → peak → d = (D − c·τ)/2, with per-stage timing.
- `scripts/run_baseline.py`: synthetic test (calibrated and textbook c), real test split at window and
  recording level, and a no-leak control. Logged to MLflow (`mlflow.db`) and `runs/`.
- Wave-speed estimate per material, and sensitivity of the error to c (finished in Week 5).

**Results**
- Synthetic test, median / p90: CC 0.008 / 1.00 m, PHAT 0.015 / 10.4 m, SCOT 0.014 / 10.0 m.
- Real test leak windows, median: CC 2.32 m, PHAT 1.41 m, SCOT 1.36 m. The no-leak control gives 4.06 / 2.11 /
  2.15 m, so the baseline does find the leak (p < 10⁻⁵) but stays above 1 m.

**Issues:** MLflow 3.17 rejects the file store; tracking moved to SQLite. The silent failure was replaced by a warning.

**Next (Week 5):** SNR sweep and threshold, latency, failure profiling, baseline report (M2).
