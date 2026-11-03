# Progress note — Week 1 (2–6 Nov 2026): literature review and setup

**Done**
- Literature summary table, 12 sources: GCC theory, leak correlators, pipe acoustics, learning-based GCC, dataset
  (`docs/literature_review.md`).
- Repository skeleton: `src/leakloc` package, config file, pytest, `requirements.txt` (PyTorch CPU, SciPy, NumPy,
  librosa, MLflow, Jupyter); virtual environment installed.
- Dataset identified: Aghashahi, Sela & Banks (2023), Mendeley 10.17632/tbrnp6vrnj.1. Hydrophone subset downloaded
  (64 MB, checksum recorded) and inspected. Format: headerless int32 PCM at 8 kHz, one file per sensor; 60 H1/H2 pairs
  plus 2 background-noise files; 152.4 mm sch-80 PVC testbed; looped/branched; 4 leak types plus no-leak.

**Findings**
- The dataset has no sensor-to-leak distances. The paper only says the hydrophones are symmetric about the leak, so
  every leak recording has TDOA = 0. This confirms risk #1 in the plan: localization must be trained and tested on
  the simulator.
- Learned GCC exists for speech in rooms (Salvati 2021; Berg 2022 NGCC-PHAT) but not for pipe leak noise. That is
  the gap.

**Issues:** none blocking.

**Next (Week 2):** data loader (band-pass, windowing, pair alignment), split by group, EDA notebook, proposal.
