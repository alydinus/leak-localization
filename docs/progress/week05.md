# Progress note — Week 5 (30 Nov – 4 Dec 2026): baseline evaluation — M2

**Done** (`scripts/evaluate_baseline.py`, `reports/baseline_report.pdf`)
- SNR sweep from −10 to +20 dB in 2 dB steps: 300 fixed synthetic scenarios, and real test leak windows mixed with
  held-out background noise.
- Wave-speed sensitivity (c × 0.8…1.2); PC latency over 200 windows by stage; failure profiling against
  reflection-pair lags.

**Results**
- SNR threshold, synthetic: CC −8 dB, PHAT −6 dB, SCOT −6 dB. Real + noise: never reached; the median is 1.7–2.3 m
  even at +20 dB.
- A ±10 % error in c costs ≈ 0.75 m median, so c calibration is mandatory.
- Latency: 0.52–0.64 ms per window on the PC, dominated by the FFT.
- Failures: reflection-lag picks dominate on metal pipes (38 % of all CC failures). Noise dominates on plastic
  pipes, where PHAT/SCOT fail on 34–36 % of PE scenarios versus 11 % for CC.

**M2 check:** GCC-PHAT pipeline with error, latency and SNR curves reported — **met**.

**Implications / targets for M3:** synthetic SNR threshold ≤ −11 dB (5 dB below PHAT), p90 ≤ 2 m (PHAT 10.4 m),
real-test median < 1.36 m. Report per material and SNR band. Add partially coherent noise and coherent interferers to
the augmentation to close the simulator's coherence gap.

**Next (Week 6):** Deep-GCC design and first training run. Hardware order must be placed this week (plan note).
