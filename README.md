# Leak localization with hydrophone pairs — Deep-GCC + TDOA

Locate leaks on municipal water pipes to within 1 m from the time difference of arrival (TDOA) of leak noise at
two hydrophones. Classical GCC baselines, a pipe-acoustics simulator with known leak positions, and (Phase 3)
a 1-D CNN–enhanced cross-correlation (Deep-GCC) for MCU deployment.

Student: Alydin Alykulov · Smart Cities & Infrastructure · 2 Nov 2026 – 5 Feb 2027

## Status

| Phase | Weeks | State |
|---|---|---|
| 1 Foundations | 1–2 | done: literature table, env, data pipeline, EDA, proposal (M1 awaiting supervisor approval) |
| 2 Baseline & simulation | 3–5 | done: simulator + validation, CC/PHAT/SCOT baseline, baseline report (M2) |
| 3 Deep-GCC | 6–8 | next |
| 4 Edge deployment | 9–11 | — |
| 5 Validation & delivery | 12–14 | — |

## Layout

```
configs/default.yaml        all settings (seed, band, window, split groups, simulator ranges)
src/leakloc/
  physics.py                wave speed per material, TDOA <-> position
  data/dataset.py           .raw loader, catalog, windowing (Aghashahi et al. 2023)
  data/preprocess.py        band-pass, resampling, framing, pair alignment
  data/split.py             split by topology x leak-type group
  data/snr.py               in-band SNR of real leaks vs matched no-leak takes
  sim/simulator.py          leak source, delay, attenuation, reflections, noise at set SNR
  tdoa/gcc.py               CC / PHAT / SCOT / Roth GCC, sub-sample peak
  tdoa/baseline.py          taper -> filter -> GCC -> peak -> position, per-stage timing
  eval/                     metrics, SNR threshold, evaluation helpers
  tracking.py               runs/ JSON + MLflow (sqlite:///mlflow.db)
scripts/                    prepare_data, generate_synthetic, validate_simulator,
                            run_baseline, evaluate_baseline, md2pdf
notebooks/01_eda.ipynb      executed EDA
docs/                       literature review, proposal (+PDF), weekly progress notes
reports/                    baseline report (+PDF), figures
results/                    metrics JSON/CSV (per-window results are regenerated, not committed)
tests/                      pytest: GCC delay recovery, geometry, simulator labels and SNR
```

## Reproduce (Windows, Python 3.13)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e .
```

Download `Hydrophone.zip` from Mendeley Data 10.17632/tbrnp6vrnj.1 into `data/raw/` and extract it, so that
`data/raw/Hydrophone/{Branched,Looped,Background Noise}` exist. SHA-256 of the zip:
`d070b62306e1146072bc6929c64203af95e2a1df21a52ce6d93fe1a75395a38d`.

```bash
.venv/Scripts/python -m pytest
.venv/Scripts/python scripts/prepare_data.py        # catalog, split, data card
.venv/Scripts/python scripts/generate_synthetic.py  # 10k/1k/2k synthetic pairs (~45 s, 193 MB)
.venv/Scripts/python scripts/validate_simulator.py  # label check, spectra, reflections
.venv/Scripts/python scripts/run_baseline.py        # CC / PHAT / SCOT on synthetic + real test
.venv/Scripts/python scripts/evaluate_baseline.py   # SNR sweep, c sensitivity, latency, failures
.venv/Scripts/python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
.venv/Scripts/python scripts/md2pdf.py docs/proposal.md reports/baseline_report.md
```

Every result comes from seed 42 in `configs/default.yaml`. Synthetic sample *i* of a split comes from seed
`42·10⁷ + offset(split) + i`. Test data is never used for tuning.

## Conventions

Sensor 1 sits at x = 0 and sensor 2 at x = D. τ = t₂ − t₁. The leak distance from sensor 1 is d = (D − c·τ)/2.

## Baseline results (M2)

| | CC | PHAT | SCOT |
|---|---|---|---|
| Synthetic test median / p90 (m) | 0.008 / 1.00 | 0.015 / 10.4 | 0.014 / 10.0 |
| Synthetic SNR threshold (median ≤ 1 m) | −8 dB | −6 dB | −6 dB |
| Real test median (m) | 2.32 | 1.41 | 1.36 |
| PC latency per window (ms) | 0.52 | 0.55 | 0.64 |

Details: `reports/baseline_report.pdf`.
