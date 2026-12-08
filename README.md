# Leak localization with hydrophone pairs

Author: **Alykulov Alydin** | Group: **COMSE-23** | Course: **AI**  
Instructor: **Dr. Tauheed Khan** | Submission: **8 December 2026**

Working Python simulation, classical GCC baselines, a trained Deep-GCC model, and a stereo-WAV localization demo. This estimates the location of an assumed leak; it is not a leak-presence detector or deployed sensor system.

## Start (Windows, Python 3.13)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-submission.txt
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\python scripts/demo.py
```

The included example and checkpoint run without a data download or retraining. On Linux use `.venv/bin/python`. The pinned dependency set was installed in a fresh environment and passed `pip check`.

## Reproduce the experiment

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python scripts/run_submission.py
.\.venv\Scripts\python scripts/build_report.py
```

The runner generates 1,500 training / 300 validation / 600 test pairs, trains for six epochs, selects on validation only, and writes evidence into `results/submission/`. It uses 2 CPU threads. Installation requires internet; execution is offline. `requirements-lock.txt` records the complete tested clean environment.

## Current measured results

Synthetic data only, seed 42, calibrated simulator wave speed:

| Method | Median error (m) | p90 (m) | Within 1 m |
|---|---:|---:|---:|
| CC | 0.0081 | 0.102 | 90.8% |
| PHAT | 0.0221 | 14.497 | 76.5% |
| SCOT | 0.0192 | 13.539 | 79.0% |
| Deep-GCC | 0.0104 | 4.237 | 88.2% |

**CC performs best in the current simulation.** Deep-GCC improves on PHAT and SCOT. Epoch 1 was selected, not the final epoch. These are not field accuracy claims. See the report for mean error, nominal-speed sensitivity, timing, and limitations.

## Own stereo WAV

```powershell
.\.venv\Scripts\python scripts/localize_wav.py pair.wav --spacing 30 --speed 470 --method cc
```

Use synchronized stereo audio at 8 kHz, at least 4096 samples. Supply actual sensor spacing (m) and calibrated wave speed (m/s), not arbitrary values from this example. `--method deep_gcc` loads the included model. The output CSV contains window time, delay and position. Microphone capture and leak-presence decisions are outside this CLI.

## Submission

- `submission/Leak_Localization_Report.pdf`: eight-page report with all six required sections.
- `submission/Leak_Localization_Presentation.pptx` & `submission/Leak_Localization_Presentation.pdf`: 12-slide MidTerm evaluation presentation.
- `results/submission/`: checkpoint, sample WAV, full predictions, history, figures and configuration/version evidence.
- `scripts/build_report.py`: reproducible report source.
- `scripts/build_presentation.py`: reproducible presentation source.

## Original research workflow

The original workflow is retained in `docs/README_before_submission.md` and `configs/default.yaml`. It requires the external Hydrophone dataset: https://data.mendeley.com/datasets/tbrnp6vrnj/1 (CC BY 4.0). Download and extract it as described there before running real-data scripts. Historical reports and progress notes remain archival: their numerical results were not revalidated in this submission and future-dated notes are not evidence of completed deployment. Current report results use only `configs/submission.yaml` and `results/submission/`.

Geometry: sensor 1 at zero, sensor 2 at D; tau = t2 - t1; x = (D - c*tau)/2. The simulator simplifies propagation and assumes one stationary source. Field tests, multiple seeds, uncertainty estimates, leak/no-leak controls, live acquisition and MCU deployment remain future validation work.
