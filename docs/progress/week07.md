# Progress note — Week 7 (14–18 Dec 2026): coherence augmentation and real-data fine-tuning

**Done** (`src/leakloc/models/augment.py`, `src/leakloc/models/train.py`, `scripts/train_deep_gcc.py`)
- Implemented `augment_synthetic_batch` (`src/leakloc/models/augment.py`) to close the simulator-to-real coherence gap noted in Week 3:
  1. Channel-swap antisymmetry: swaps $(H_1, H_2) \leftrightarrow (H_2, H_1)$ and negates $\tau \leftrightarrow -\tau$ with probability 0.5, eliminating zero-lag sign bias.
  2. Real two-channel testbed background injection: mixes synchronized no-leak windows from the training split (`BR_NL`) and shaped low/high-band noise ($< 140$ Hz mains/pump hum and $> 580$ Hz PVC wall-damped floor) into synthetic pairs.
  3. Narrowband coherent interferer injection and $\pm 2$ dB channel-2 gain jitter.
- Implemented `augment_real_shifted_batch` for real-data fine-tuning without zero-lag collapse:
  - Because every real leak recording in Aghashahi et al. (2023) has $\tau_{\text{true}} = 0$, naive fine-tuning would collapse to predicting $\hat{\tau} \equiv 0$.
  - Applying an exact FFT fractional delay $\Delta\tau \in [-0.85 D/c, +0.85 D/c]$ to channel 2 of real training leak windows (`BR_CC, BR_GL, LO_LC, LO_OL`) and blending with unshifted `BR_NL` background forces the model to track the true shifted leak wave while ignoring zero-lag testbed cross-talk.

**Findings**
- Spectral analysis on the training and validation splits showed that on the 152 mm PVC testbed, coherent leak energy sits in the 145–560 Hz window (consistent with Hunaidi & Chu 1999), whereas $< 140$ Hz is dominated by 120 Hz (2nd harmonic of 60 Hz US mains) pump/structural hum. Adding a dedicated 145–560 Hz Wiener-SCOT basis channel and spectral roll-off context gate markedly improved real-data localization while moving the no-leak control farther toward the uniform random expectation.

**Next (Week 8 — M3):** full evaluation, SNR threshold sweep down to −14 dB, per-material failure analysis, 5-variant ablation study, and Milestone M3 report.
