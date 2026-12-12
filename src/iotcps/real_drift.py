# -*- coding: utf-8 -*-
"""Frozen E18 protocol for drifting real telemetry (GECCO 2018 + SMD).

Mirrors `iotcps.hai`: every split, channel filter, scorer and drift-regime
stratification is defined here BEFORE evaluation so no test labels leak into
feature selection, calibration, or stratum assignment.

Datasets
--------
  GECCO 2018 (Drinking Water Quality, 1-min sampling, 97 days, 9 sensors):
      fit     0 .. 10 080           (week 1 — exact N_WARM of config.py)
      calib   10 080 .. 20 160      (week 2 — unsupervised threshold calibration)
      eval    20 160 .. end         (83 days, 43 events, med length 23 min)
      Note: GECCO 2018 is a single continuous stream with no separate attack-free
      training file; the first 14 days contain 0.71 % events (unlabeled at fit/cal).

  SMD (Server Machine Dataset, 28 independent servers, 38 metrics):
      fit     first 70 % of train/<machine>.txt   (clean, anomaly-free)
      calib   last  30 % of train/<machine>.txt   (clean, anomaly-free)
      eval    test/<machine>.txt + test_label/<machine>.txt (327 events total)

Label-blind drift stratification for SMD (decided without reading y):
      low_drift   static-99 % unlabeled alarm rate on test < 0.03
      mid_drift   0.03 <= static-99 % unlabeled alarm rate < 0.15
      high_drift  static-99 % unlabeled alarm rate >= 0.15
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import N_WARM
from .features import CrossSensorModel, FeatureScaler, temporal_residuals
from .hai import MIN_MAD_TO_SD, FrozenScorer, choose_channels, events_from_labels

GECCO18_FILE = "1_gecco2018_water_quality.csv"
GECCO18_FIT = N_WARM          # 10 080 samples = 7 days at 1 min
GECCO18_CALIB = N_WARM        # 10 080 samples = 7 days at 1 min

SMD_FIT_FRAC = 0.70           # 70 % fit / 30 % calib on official clean train
DRIFT_LOW_MAX = 0.03          # label-blind static-99 % alarm rate thresholds
DRIFT_MID_MAX = 0.15


def load_gecco18(root: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load GECCO 2018 water-quality sensors and binary EVENT labels."""
    path = root / GECCO18_FILE
    df = pd.read_csv(path, low_memory=False)
    ev_col = next(c for c in df.columns if c.lower() == "event")
    y = df[ev_col].astype(bool).astype(np.int8).to_numpy()
    drop = [c for c in df.columns if c.lower() in ("unnamed: 0", "time", "event")]
    num = df.drop(columns=drop).apply(pd.to_numeric, errors="coerce").ffill()
    return num, y


class FrozenRQTScorer:
    """Secondary scorer for 1-min streams: max(|r̃|, |q̃|) without harmonics.

    Same causal EWMA + frozen OLS analytical-redundancy recipe as `zscore_ewma`
    in the simulator, with wall-clock harmonics omitted so it matches `FrozenScorer`
    in external validation.
    """

    def __init__(self, channels: List[str]):
        self.channels = list(channels)

    def fit_and_score(self, fit_df: pd.DataFrame, cal_df: pd.DataFrame,
                      eval_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_fit = fit_df[self.channels].to_numpy(float)
        x_cal = cal_df[self.channels].to_numpy(float)
        x_ev = eval_df[self.channels].to_numpy(float)
        n_fit, n_cal = len(x_fit), len(x_cal)
        full = np.vstack([x_fit, x_cal, x_ev])
        t_full = np.arange(len(full), dtype=float)
        cross = CrossSensorModel(periods=()).fit(x_fit, t_full[:n_fit])
        r_full, _ = temporal_residuals(full)
        q_full = cross.residuals(full, t_full)
        scaler = FeatureScaler().fit((r_full[:n_fit], q_full[:n_fit]))
        rz, qz = scaler.standardise((r_full, q_full))
        s = np.maximum(np.abs(rz), np.abs(qz)).max(axis=1)
        return s[:n_fit], s[n_fit:n_fit + n_cal], s[n_fit + n_cal:]


def prepare_gecco18(root: Path, scorer_kind: str = "q_only") -> dict:
    """Apply frozen GECCO 2018 split and return calibration/evaluation scores."""
    num, y = load_gecco18(root)
    fit_df = num.iloc[:GECCO18_FIT].bfill()
    cal_df = num.iloc[GECCO18_FIT:GECCO18_FIT + GECCO18_CALIB]
    ev_df = num.iloc[GECCO18_FIT + GECCO18_CALIB:]
    y_ev = y[GECCO18_FIT + GECCO18_CALIB:]
    y_warm = y[:GECCO18_FIT + GECCO18_CALIB]

    channels = choose_channels(fit_df, min_ratio=MIN_MAD_TO_SD)
    if scorer_kind == "q_only":
        scorer = FrozenScorer(channels).fit(fit_df)
        fit_scores = scorer.score(fit_df)
        cal_scores = scorer.score(cal_df)
        ev_scores = scorer.score(ev_df)
    elif scorer_kind == "r_plus_q":
        fit_scores, cal_scores, ev_scores = FrozenRQTScorer(channels).fit_and_score(
            fit_df, cal_df, ev_df)
    else:
        raise ValueError(f"unknown scorer_kind: {scorer_kind}")

    return {
        "dataset": "gecco2018",
        "scorer_kind": scorer_kind,
        "channels": channels,
        "n_channels_total": int(num.shape[1]),
        "n_fit": int(len(fit_df)),
        "n_calib": int(len(cal_df)),
        "n_eval": int(len(ev_df)),
        "warmup_contamination": float(y_warm.mean()),
        "fit_scores": fit_scores,
        "calib_scores": cal_scores,
        "eval_scores": ev_scores,
        "y_eval": y_ev.astype(int),
        "events": events_from_labels(y_ev),
    }


def list_smd_machines(root: Path) -> List[str]:
    return sorted(p.stem for p in (root / "train").glob("*.txt"))


def prepare_smd_machine(root: Path, machine: str) -> dict:
    """Apply frozen 70/30 clean-train split on one SMD machine."""
    tr = pd.read_csv(root / "train" / f"{machine}.txt", header=None)
    te = pd.read_csv(root / "test" / f"{machine}.txt", header=None)
    y = np.loadtxt(root / "test_label" / f"{machine}.txt", dtype=np.int8)

    n_fit = int(SMD_FIT_FRAC * len(tr))
    fit_df = tr.iloc[:n_fit]
    cal_df = tr.iloc[n_fit:]

    channels = choose_channels(fit_df, min_ratio=MIN_MAD_TO_SD)
    scorer = FrozenScorer(channels).fit(fit_df)
    fit_scores = scorer.score(fit_df)
    cal_scores = scorer.score(cal_df)
    ev_scores = scorer.score(te)

    # Label-blind drift stratum from unlabeled static-99 % alarm rate
    tau99 = float(np.quantile(cal_scores, 0.99))
    static_alarm = float((ev_scores > tau99).mean())
    if static_alarm < DRIFT_LOW_MAX:
        stratum = "low_drift"
    elif static_alarm < DRIFT_MID_MAX:
        stratum = "mid_drift"
    else:
        stratum = "high_drift"

    q50_c, q99_c = np.quantile(cal_scores, [0.50, 0.99])
    q50_e, q99_e = np.quantile(ev_scores, [0.50, 0.99])

    return {
        "machine": machine,
        "channels": channels,
        "n_channels_total": int(tr.shape[1]),
        "n_fit": int(len(fit_df)),
        "n_calib": int(len(cal_df)),
        "n_eval": int(len(te)),
        "fit_scores": fit_scores,
        "calib_scores": cal_scores,
        "eval_scores": ev_scores,
        "y_eval": y.astype(int),
        "events": events_from_labels(y),
        "drift_stratum": stratum,
        "unlabeled_static99_alarm": static_alarm,
        "unlabeled_q50_ratio": float(q50_e / max(q50_c, 1e-9)),
        "unlabeled_q99_ratio": float(q99_e / max(q99_c, 1e-9)),
    }
