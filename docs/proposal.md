# Project proposal — AI-Enabled Water Pipeline Leak Localization (Deep-GCC + TDOA)

**Student:** Alydin Alykulov · **Domain:** Smart Cities & Infrastructure · **Period:** 2 Nov 2026 – 5 Feb 2027 (14 weeks)
**Status:** draft for supervisor approval (Milestone M1, due 13 Nov 2026)

## 1. Problem

Municipal water networks lose a large share of treated water through leaks. The standard field tool is the
acoustic leak correlator: two sensors on the pipe either side of a suspected leak record its noise, the
time difference of arrival (TDOA) is read from the cross-correlation peak, and the leak position follows from
the sensor spacing and the wave speed. In practice the correlation peak is blurred by attenuation (especially in
plastic pipes) and competes with spurious peaks from reflections at joints, tees and pipe ends, so the
position error is often several metres. Excavation is expensive, so a 1 m accuracy target matters.

## 2. Key question and hypothesis

**KQ:** Can deep learning-enhanced cross-correlation resolve overlapping acoustic reflections in complex
municipal pipe networks?

**Hypothesis H1.** A 1-D CNN that learns per-channel filtering before the cross-correlation and reads the TDOA
from the learned correlation map (Deep-GCC) gives a lower localization error than GCC-PHAT on the same test
windows, with the largest gain on reflection-heavy and low-SNR windows, and lowers the SNR at which the
median error reaches 1 m by at least 5 dB.

**Null outcome.** If Deep-GCC does not beat the baseline, the project still answers the KQ (negatively) with
ablations and a failure analysis.

## 3. Method

1. **Data pipeline.** Hydrophone pairs (8 kHz) → resample → causal 100–2000 Hz Butterworth band-pass →
   0.512 s windows (4096 samples, 50 % hop) → sensor-pair alignment. Split by recording group (topology × leak
   type), never by window.
2. **Simulator.** 1-D pipe model: point leak source, path delay L/c, frequency-dependent attenuation, joint/tee/end
   reflections (image method), sensor noise (white, pink, recorded background) at a controlled SNR, gain
   mismatch and clock offset. Wave speed from the fluid-wave formula per material (PVC, PE, cast/ductile iron,
   steel: ≈ 280–1350 m/s). ≥ 10 000 sensor-pair samples with known leak positions.
3. **Baseline.** CC, GCC-PHAT, GCC-SCOT; parabolic peak interpolation; position d = (D − c·Δt)/2 with Δt = t₂ − t₁.
4. **Deep-GCC (Phase 3).** Per-channel 1-D CNN encoder (shared weights) → learned GCC map (or learned spectral
   weighting) → TDOA regression head (Huber loss) or delay-bin classification. Pretrain on synthetic data, fine-tune
   on real data, augment with noise, random reflections, gain mismatch and clock offsets.
5. **Edge deployment (Phase 4).** INT8 post-training quantization (≤ 256 KB), C++ firmware on ESP32-S3 /
   STM32F4, bench rig with 2–3 hydrophones.

## 4. Data

* **Real:** Aghashahi, Sela & Banks (2023), Mendeley 10.17632/tbrnp6vrnj.1, hydrophone subset: 60 H1/H2 pairs
  (48 leak, 12 no-leak), 36–61 s each, 152.4 mm PVC testbed, looped/branched. Downloaded, checksum-verified,
  cleaned (1 unsynchronised pair excluded), split, explored (`notebooks/01_eda.ipynb`).
  **Limitation:** no sensor-to-leak distances; the leak is midway between hydrophones (TDOA = 0) in every recording.
* **Synthetic:** 10 000 train / 1 000 val / 2 000 test pairs from the simulator (Week 3).
* **Bench (Phase 5):** valve/speaker at ≥ 5 known positions × ≥ 10 trials.

## 5. Metrics and targets

| Metric | Measured as | Target (Deep-GCC) |
|---|---|---|
| Localization error | \|x̂ − x\| along the pipe; median, p90, CDF | median ≤ 1.0 m, p90 ≤ 2.0 m |
| SNR threshold | lowest SNR (2 dB steps) with median error ≤ 1 m | ≥ 5 dB below GCC-PHAT |
| Latency | end of window → position, MCU hardware timer, ≥ 100 windows | ≤ 100 ms |
| Model size | INT8 flash footprint | ≤ 256 KB |

Rules: test data never used for tuning; fixed seeds and tagged commits; failure cases analysed.

## 6. Early findings (Weeks 1–2)

* Leak recordings carry little extra in-band power over their matched no-leak takes (median +0.3 to +2.8 dB; none
  at all in 41 % of cases) and the H1–H2 coherence is very low (median 0.02), so real-data TDOA from short
  windows will be noisy.
* A naive GCC-PHAT that whitens all FFT bins locks onto a spurious zero-lag peak; band-limiting the weighting
  and tapering windows fixes it. This matters because the real labels are all zero lag: an artefact would look
  like perfect accuracy.

## 7. Timeline

| Phase | Weeks | Output | Milestone |
|---|---|---|---|
| 1 Foundations | 1–2 | literature table, repo, data pipeline, EDA, proposal | M1 (13 Nov) |
| 2 Baseline & simulation | 3–5 | simulator + validation, GCC baseline, baseline report | M2 (4 Dec) |
| 3 Deep-GCC | 6–8 | model, tuning, comparison + ablation, mid-review | M3 (25 Dec) |
| 4 Edge deployment | 9–11 | DAQ firmware, INT8 model, on-device latency | M4 (15 Jan) |
| 5 Validation & delivery | 12–14 | bench trials, report, video, defence | M5 (5 Feb) |

## 8. Main risks

| Risk | Mitigation |
|---|---|
| Real dataset lacks positions (confirmed) | Pretrain and test localization on the simulator; use real data for fine-tuning and zero-lag bias checks only |
| Simulator more coherent than the testbed (confirmed in Week 3 validation) | Add coherent interferers and lower-coherence noise in Week 7 augmentation; report the gap |
| Hardware delays | Order by Week 6; fallback USB audio interface |
| Clock drift > 10 µs, unknown wave speed | Wired trigger/shared clock; tap-test calibration of c; sensitivity reported |
| Model too large for MCU | Smaller CNN, shorter windows, ESP32-S3 with PSRAM |

## References

See `docs/literature_review.md` (12 sources).
