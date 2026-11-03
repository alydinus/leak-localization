# Progress note — Week 3 (16–20 Nov 2026): physics and simulator

**Done**
- Simulator (`leakloc.sim.simulator`): point leak with a broadband, randomly shaped source spectrum; delays L/c;
  attenuation exp(−βωL/c), with β from the wall loss factor; first-order reflections at joints, tees (R = −1/3) and
  the two pipe ends beyond the sensors (image method), with transmission losses on crossed reflectors; independent
  sensor noise (white, pink, recorded background) at a set in-band SNR; gain mismatch ±3 dB; clock offset ±10 µs.
- Wave speed from the fluid-wave formula per material: PVC ≈ 470, PE ≈ 300, iron/steel ≈ 1200–1350 m/s.
- Synthetic set: 10 000 train / 1 000 val / 2 000 test pairs (`scripts/generate_synthetic.py`, 44 s). 41 % of pairs
  are reflection-heavy. Recorded background noise is split in time: the first 60 % feeds train/val, the last 40 %
  feeds test.
- Validation (`scripts/validate_simulator.py`, `results/simulator_validation.json`, `reports/figures/sim_*.png`).

**Results**
- Label check at 30 dB without reflections: CC recovers the label to within one sample in 99.8 % of cases.
- In-band PSD shape matches the real leak recordings: log-PSD r = 0.85, log-spectral distance 4.6 dB.
- Gap: the simulator is too coherent below 600 Hz (MSC ≈ 0.9 vs ≈ 0.2 on the testbed). This is recorded as a
  limitation, and the fix is planned for Week 7 augmentation.
- The reflection example shows a reflection-pair peak as tall as the true peak under CC: the KQ case.

**Issue fixed:** a rectangular window made PHAT pick a spurious zero-lag peak on plastic pipes (7 % of clean
windows). A Hann taper before the IIR removes it.

**Next (Week 4):** CC / GCC-PHAT / GCC-SCOT baseline and the TDOA→position step.
