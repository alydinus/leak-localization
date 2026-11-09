# Progress note — Week 6 (7–11 Dec 2026): Deep-GCC architecture and synthetic pretraining

**Done** (`src/leakloc/models/deep_gcc.py`, `src/leakloc/models/train.py`, `tests/test_deep_gcc.py`)
- Designed and implemented `DeepGCC`: a hybrid physics-informed neural cross-correlator combining:
  1. Per-channel RMS normalization + Hann taper (prevents channel-2 dynamic range blow-up when a leak sits near H2 on an attenuated plastic pipe, where raw `std(ch2)` reaches 195.6 in `data/synthetic/*.npz`).
  2. `TimeEncoder`: shared-weight (Siamese) 1-D CNN with odd kernels and symmetric padding so relative time delay $\tau$ between H1 and H2 is strictly shift-equivariant.
  3. `SpectralWeightNet`: frequency-domain 1-D CNN over the 100–2000 Hz band conditioned on normalized log auto-spectra, spectral roll-off, and smoothed magnitude-squared coherence $\hat{\gamma}_{12}^2(f)$.
  4. `LagRefiner`: context-gated basis combination (CC, Wiener-regularized SCOT, PHAT, SCOT, coherence-weighted SCOT, and 145–560 Hz PVC-band SCOT) followed by a Nyquist-exact 4 kHz dilated 1-D ResNet over the lag axis.
  5. Frequency-domain $L_1$ normalization (`_band_irfft_crop`) so each channel's time-domain peak equals its constructive phase coherence $\in [-1, 1]$, and exact 3-point parabolic sub-sample peak readout at evaluation.
- Added `DeepGCCLoss`: Gaussian-smoothed lag-bin KL divergence ($\sigma = 1.5$ samples) + continuous Huber loss on $\hat{\tau}$.
- Verified model flash footprint: **6 297 parameters** (**6.15 KB in INT8**, 24.6 KB in FP32), well under the 256 KB MCU budget.

**Issues fixed**
- Normalizing GCC channels by lag-domain RMS after IFFT artificially boosted noise-dominated channels by undoing destructive phase cancellation. Normalizing by mean spectral magnitude $|G_c(f)|$ before IFFT preserves phase-coherence peak scaling.

**Next (Week 7):** coherence-gap and interferer augmentations, plus shift-equivariant fine-tuning on real hydrophone recordings.
