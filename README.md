# Experimental Evaluation of Adaptive Threshold Anomaly Detection in Drifting IoT and Server Telemetry Streams

Core simulation, scoring, adaptive thresholding, real-world validation pipelines, and unit tests accompanying the paper *"Experimental Evaluation of Adaptive Threshold Anomaly Detection in Drifting IoT and Server Telemetry Streams"*.

This repository intentionally contains **only the scientific code required to verify and reproduce the paper's numerical experiments and tests** (excluding figure-rendering utilities, manuscript drafts, and generated artifacts).

## Repository Structure

```text
src/iotcps/
├── config.py        # Frozen hyperparameters, seeds, drift levels, and edge budgets
├── simulator.py     # 5-sensor synthetic CPS telemetry generator with 4 drift components
├── anomalies.py     # Six non-overlapping anomaly types with drift-independent labels
├── features.py      # Causal O(1) EWMA + leave-one-out OLS analytical redundancy residuals
├── detectors.py     # Frozen scorers (EWMA+AR, OC-SVM, Isolation Forest, Hybrid) &
│                    # threshold rules (Fixed, RQ, Guarded RQ, Clean Window)
├── spot.py          # Streaming Peaks-Over-Threshold (SPOT / DSPOT) with Grimshaw GPD fit
├── metrics.py       # Pointwise, event-wise, paired bootstrap, and BH-FDR utilities
├── experiment.py    # Shared stream runner and exact per-stream hindsight oracle(FPR)
├── hai.py           # HAI 21.03 loader and channel filter (MAD/sd >= 0.05)
├── real_drift.py    # GECCO 2018 & SMD (28 hosts) loaders and FrozenScorer (q-only / r+q)
└── paths.py         # Workspace paths and JSON serialization helpers

scripts/             # Reproduction pipelines for Exp. 1--Exp. 6 (JSON + Parquet outputs)
tests/               # 47 unit tests covering causality, oracle exactness, window guard,
                     # c = 0 lock-out bound, causal bisection, and blind SMD stratification
```

## Quick Start

Tested on Python 3.12 (CPU-only; no GPU required).

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

Run the full unit test suite (47 tests, ~10 s):

```bash
pytest -q
```

Verify the 12 simulator and anomaly-generator invariants:

```bash
python scripts/01_validate_simulator.py
```

## Reproducing Paper Experiments (Exp. 1--Exp. 6)

All commands are run from the repository root and write structured JSON / Parquet artifacts to `outputs/`.

| Paper Protocol | Description | Commands |
| --- | --- | --- |
| **Simulator checks** | 12 invariance & drift checks (§3.3) | `python scripts/01_validate_simulator.py` |
| **Exp. 1 (Central)** | Nominal baseline, H1a/PR-AUC/anomaly types, DSPOT tuning, matched-FPR grid (Tab. 3, H1b, H2, H4) | `python scripts/08_tune_competitor.py`<br>`python scripts/02_run_experiments.py`<br>`python scripts/03_analyse.py`<br>`python scripts/16_matched_fpr.py` |
| **Exp. 2 (Sensitivity)** | Budget sweep, window sweep, drift-component attribution (§4.2) | `python scripts/12_budget_sensitivity.py`<br>`python scripts/13_window_sensitivity.py`<br>`python scripts/14_components_main.py` |
| **Exp. 3 (Boundary)** | Long (`×5`) & strong (`×2`) anomalies, `c* = 0.25`, pointwise degradation, per-stream `oracle(FPR)` & clean-window diagnostics (Tab. 4, §4.3) | `python scripts/20_long_anomalies.py`<br>`python scripts/20_long_anomalies.py --amp-scale 2 --c-fixed 0.25 --tag _strong`<br>`python scripts/21_long_anomalies_pointwise.py`<br>`python scripts/23_interpretation_checks.py` |
| **Exp. 4 (Edge cost)** | Single-sample streaming latency (median / p95 / p99), model size, isolated RQ / Guarded / DSPOT timings, batch control (§4.4, H3) | `python scripts/04_measure_cost.py` |
| **Exp. 5 (HAI 21.03)** | Confirmatory `q-only`, paired McNemar & 600 s block bootstrap, `train3` calibration, Guarded RQ `c`-sweep & Clean Window (§4.5) | `python scripts/15_validate_hai_confirmatory.py`<br>`python scripts/17_hai_paired.py`<br>`python scripts/18_hai_matched_fpr.py`<br>`python scripts/22_hai_window_guard.py` |
| **Exp. 6 (GECCO + SMD)** | Strictly causal `fit -> calib` bisection on GECCO 2018 (`q-only` & `r+q`) and 28 SMD hosts (Tab. 5, Tab. 6, §4.5) | `python scripts/24_validate_real_drift.py` |

## External Datasets (for Exp. 5 and Exp. 6)

Synthetic experiments (Exp. 1--Exp. 4) require **no external files**. For Exp. 5 and Exp. 6, place the three public datasets under `data/real/` (or point `IOTCPS_DATA_REAL` to your local directory):

1. **HAI 21.03** (Shin et al., CSET 2021, `https://github.com/icsdataset/hai`):
   place `train1.csv`, `train2.csv`, `train3.csv`, and `test1.csv`--`test5.csv` in `data/real/hai/`.
2. **GECCO Industrial Challenge 2018 Water Quality** (Moritz et al., Zenodo `https://doi.org/10.5281/zenodo.3884398`):
   place `gecco2018_water_quality.csv` in `data/real/gecco2018/`.
3. **Server Machine Dataset (SMD)** (Su et al., KDD 2019, `https://github.com/NetManAIOps/OmniAnomaly`):
   place `train/`, `test/`, and `test_label/` (28 `machine-*.txt` files each) in `data/real/smd/`.

## License

Released under the [MIT License](LICENSE).
