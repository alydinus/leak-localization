# Baseline report — classical GCC TDOA (Milestone M2)

Alydin Alykulov · Week 5 (30 Nov – 4 Dec 2026) · reproduced by `scripts/run_baseline.py` and `scripts/evaluate_baseline.py`
(seed 42, config `configs/default.yaml`)

## 1. Setup

**Pipeline.** 4096-sample window (0.512 s at 8 kHz) → Hann taper → causal 4th-order Butterworth 100–2000 Hz →
GCC with weighting W(f), band-limited to 100–2000 Hz → lag search bounded by |τ| ≤ D/c → parabolic peak
interpolation → d = (D − c·τ)/2. Weightings: **CC** (W = 1), **PHAT** (1/|G₁₂|), **SCOT** (1/√(G₁₁G₂₂), auto-spectra
smoothed over 16 bins).

**Data.** *Synthetic test:* 2 000 simulator pairs (D = 10–60 m; PVC, PE, cast/ductile iron, steel; 0–4 joints/tees plus
two pipe-end reflectors; SNR −10…+20 dB; white, pink or held-out recorded background noise; ±3 dB gain mismatch,
±10 µs clock offset). Wave speed: calibrated (true) c unless stated. *Real test:* groups BR_OL, LO_GL (12 leak
recordings, 1 705 windows) and LO_NL (6 no-leak recordings, 876 windows) from Aghashahi et al. (2023).
The leak lies midway between H1 and H2, so error = c·|τ̂|/2 with c = 471 m/s (152 mm sch-80 PVC).

**Two pitfalls fixed before measuring.** (i) Whitening all FFT bins, including those the band-pass removed, made
PHAT pick zero lag on *every* recording, even background noise; the weighting is now band-limited. (ii) With a
rectangular window, spectral leakage gave a spurious zero-lag peak on 7 % of noise-free plastic-pipe windows;
a Hann taper before the IIR filter removes it. Both artefacts would have looked like perfect accuracy on the
real data, whose labels are all zero lag.

## 2. Localization error

| Data | Method | Median (m) | p90 (m) | ≤ 1 m |
|---|---|---|---|---|
| Synthetic test, calibrated c | CC | **0.008** | **1.00** | **90.0 %** |
| | PHAT | 0.015 | 10.37 | 82.3 % |
| | SCOT | 0.014 | 10.03 | 83.9 % |
| Synthetic test, textbook c per material | CC / PHAT / SCOT | 0.13 / 0.13 / 0.13 | 1.67 / 10.49 / 10.31 | 87 / 81 / 82 % |
| Real test, leak windows | CC | 2.32 | 9.10 | 4.3 % |
| | PHAT | 1.41 | 6.30 | 24.2 % |
| | SCOT | **1.36** | **6.22** | **25.4 %** |
| Real test, no-leak control (distance from midpoint) | CC / PHAT / SCOT | 4.06 / 2.11 / 2.15 | 8.61 / 5.81 / 5.79 | 14 / 20 / 20 % |
| Real test, one estimate per recording (GCC averaged over windows) | PHAT / SCOT leak vs no-leak | 1.30 vs 2.10 / 1.30 vs 2.32 | — | — |

On the real data, leak windows sit significantly closer to the true (zero) lag than no-leak windows
(one-sided Mann–Whitney p < 10⁻⁵ for every method; windows of one recording are not independent, so treat the p-value
as indicative). The baseline therefore extracts leak information from the testbed, but its median error stays
above the 1 m target, and its p90 of ~6 m is close to that of the no-leak control.

![Error CDFs](figures/baseline_error_cdf.png){width=68%}

## 3. Error vs SNR and SNR threshold

![Error vs SNR](figures/baseline_error_vs_snr.png){width=75%}

| SNR threshold (median ≤ 1 m) | CC | PHAT | SCOT |
|---|---|---|---|
| Synthetic (300 fixed scenarios re-rendered per SNR) | **−8 dB** | −6 dB | −6 dB |
| Real test leaks + held-out background noise | not reached | not reached | not reached |

On synthetic data, all methods show the classical threshold effect (Carter 1987): the median collapses from metres
to centimetres between −8 and −6 dB. The p90 of PHAT/SCOT stays at 6–10 m up to +10 dB, so one window in ten is
still anomalous at moderate SNR. On real data the median is already above 1 m at +20 dB added SNR (1.7–2.3 m),
because the recordings' own noise and low inter-sensor coherence (median 0.02) set the floor.

## 4. Sensitivity to wave speed

![c sensitivity](figures/baseline_c_sensitivity.png){width=38%}

The error grows linearly with the wave-speed error: a ±5 % error in c costs ≈ 0.37 m median and a ±10 % error
≈ 0.75 m (D = 10–60 m). With textbook rather than calibrated c, the synthetic median rises from 0.01 m to 0.13 m.
A ±15 % error alone breaks the 1 m target, so field use needs a tap-test calibration of c.

## 5. Latency (PC)

| Method | Total, mean ± std (ms/window) | Filter | GCC | Peak + position |
|---|---|---|---|---|
| CC | 0.52 ± 0.01 | 0.13 | 0.29 | 0.05 |
| PHAT | 0.55 ± 0.02 | 0.13 | 0.32 | 0.05 |
| SCOT | 0.64 ± 0.02 | 0.13 | 0.40 | 0.05 |

200 single windows, Intel x86-64, NumPy/SciPy. The 8192-point FFT dominates. MCU timing follows in Week 10–11.

## 6. Failure analysis (synthetic test, errors > 1 m)

![Failures](figures/baseline_failures.png){width=70%}

Each failure was checked against every reflection-pair lag (L₂ − L₁)/c of its scenario (tolerance 0.5 ms).

* **Reflections dominate on metal pipes.** Steel, cast and ductile iron barely attenuate, so reflected arrivals stay
  strong. 38 % of all CC failures, and most metal-pipe failures for every method, sit exactly on a reflection lag.
  Selecting the right peak among several is the KQ's case.
* **Noise dominates on plastic pipes.** PE and PVC attenuate high frequencies by 60–80 dB over tens of metres, so
  most of the 100–2000 Hz band holds only noise. PHAT/SCOT give those bins equal weight and fail on 34–36 % of PE
  scenarios, against 11 % for CC, as Gao et al. (2006) reported. A learned spectral weighting should help here.
* **By SNR:** failure rates are 41–47 % below −5 dB, fall to 1–9 % around 5–10 dB, then hold a 3–5 % floor.
* "Reflection-heavy" scenarios (strongest reflection ≥ 0.4 of the direct path at 300 Hz) are mostly metal pipes. They
  are *easier* for PHAT/SCOT (9 % vs 24 % failures) and harder for CC (14 % vs 7 %), so material confounds a
  reflection-only comparison. Phase 3 will report reflection effects per material.

## 7. Implications for Phase 3 (Deep-GCC)

1. **Targets, restated against the measured baseline.** Synthetic SNR threshold ≤ −11 dB (PHAT −6 dB − 5 dB;
   ≤ −13 dB to also beat CC). p90 on the synthetic test ≤ 2 m (PHAT 10.4 m). Median on the real test < 1.36 m (best
   baseline, SCOT), aiming at ≤ 1 m. The synthetic median target (≤ 1 m) is already met by every baseline, so it is
   not a discriminating test.
2. **Simulator gap.** Its in-band PSD shape matches the testbed (r = 0.85, log-spectral distance 4.6 dB), but it
   is too coherent below 600 Hz (≈ 0.9 vs ≈ 0.2 on the testbed). Week 7 augmentation should add coherent
   interferers and partially coherent noise before real-data fine-tuning.
3. **Report per material and per SNR band**, not only overall, and use paired tests (Wilcoxon) on per-window errors
   over identical windows.
