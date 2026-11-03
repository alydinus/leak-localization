# Progress note — Week 2 (9–13 Nov 2026): proposal and data pipeline — M1

**Done**
- Loader (`leakloc.data`): .raw reader, filename parser, catalog with sync check, resampling, causal 100–2000 Hz
  band-pass, 4096-sample windows with 50 % hop, pair alignment.
- Split by topology × leak-type group (train BR_CC, BR_GL, LO_LC, LO_OL, BR_NL · val BR_LC, LO_CC · test BR_OL, LO_GL,
  LO_NL); an overlap check runs in code. 1 pair (`BR_GL_ND_N`) has unequal H1/H2 lengths and is excluded.
- EDA notebook (`notebooks/01_eda.ipynb`, executed): spectrograms, leak vs no-leak spectra, SNR distribution,
  inter-sensor coherence, split integrity. Data card in `data/processed/data_card.md`.
- Proposal written and rendered (`docs/proposal.pdf`).

**Findings**
- Leaks add little in-band power: median leak/no-leak ratio is +0.3…+2.8 dB per type, and there is no excess at all in
  41 % of cases. Where defined, SNR has median 4.2 dB (IQR −1.0…8.3).
- H1–H2 coherence is very low (median 0.02 in band), so single-window TDOA on real data will be noisy.
- Pitfall: GCC-PHAT that whitens all FFT bins, including out-of-band ones, shows a zero-lag peak on every recording,
  even background noise. With all-zero labels, this artefact would look like perfect accuracy. The weighting is now
  band-limited.

**M1 check:** dataset loaded, cleaned, split; EDA done. Proposal approval is **pending the supervisor**.

**Next (Week 3):** pipe-acoustics simulator, validation against real spectra, ≥ 10 000 synthetic pairs.
