# -*- coding: utf-8 -*-
"""Frozen HAI protocol, shared so E11 and E13 cannot drift apart.

The confirmatory value of the HAI evaluation rests on the split being decided
once and applied unchanged. Keeping the loader, the channel filter and the
scorer here — rather than copied into each script — is what makes "the same
protocol" checkable instead of a claim.

Split (frozen before any test file was read):
    fit          train1 + train2   scaler, cross-sensor model, channel removal
    calibration  train3            thresholds; contains no attacks
    evaluation   test2…test5       45 labelled attacks, untouched
    development  test1             exploratory only, never reported as external
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import CrossSensorModel, FeatureScaler

MAD_TO_SIGMA = 1.4826

FIT_FILES = ("train1.csv.gz", "train2.csv.gz")
CALIB_FILE = "train3.csv.gz"
TEST_FILES = ("test2.csv.gz", "test3.csv.gz", "test4.csv.gz", "test5.csv.gz")
DEV_FILE = "test1.csv.gz"

# A channel whose robust scale has collapsed relative to its ordinary scale is
# an actuator state, not a measurement; dividing by that MAD turns one bit flip
# into a z-score of ~1e5. Decided on FIT data only and then frozen — deciding
# it on the test files would be leakage.
MIN_MAD_TO_SD = 0.05


def load(path: Path) -> tuple:
    """Numeric channels + attack labels (None when the file has no label column)."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    y = df["attack"].astype(int).to_numpy(np.int8) if "attack" in df else None
    drop = [c for c in df.columns
            if c.lower() == "time" or c.lower().startswith("attack")]
    num = (df.drop(columns=drop).apply(pd.to_numeric, errors="coerce")
           .ffill().bfill())
    return num, y


def choose_channels(fit: pd.DataFrame,
                    min_ratio: float = MIN_MAD_TO_SD) -> list:
    med = fit.median()
    mad = (fit - med).abs().median() * MAD_TO_SIGMA
    sd = fit.std()
    ratio = mad / sd.replace(0, np.nan)
    ok = (mad > 1e-9) & (sd > 1e-9) & (ratio >= min_ratio)
    return list(fit.columns[ok.fillna(False)])


class FrozenScorer:
    """Analytical-redundancy score, fitted once on FIT data and then frozen.

    Chosen — not re-selected — because E6 showed the designed max(|r̃|, |q̃|)
    pipeline does not transfer at 1 Hz while this block does. That choice was
    made on `test1`, which is why `test1` is development and not reported.
    """

    def __init__(self, channels: list):
        self.channels = channels

    def fit(self, fit_df: pd.DataFrame) -> "FrozenScorer":
        x = fit_df[self.channels].to_numpy(float)
        t = np.arange(x.shape[0], dtype=float)
        self.cross = CrossSensorModel(periods=()).fit(x, t)
        self.scaler = FeatureScaler().fit((self.cross.residuals(x, t),))
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.channels].to_numpy(float)
        t = np.arange(x.shape[0], dtype=float)
        (q_z,) = self.scaler.standardise((self.cross.residuals(x, t),))
        return np.abs(q_z).max(axis=1)


def events_from_labels(y: np.ndarray, offset: int = 0) -> list:
    """Contiguous runs of y == 1 become attack events."""
    events, t, n = [], 0, len(y)
    while t < n:
        if y[t]:
            t0 = t
            while t < n and y[t]:
                t += 1
            events.append({"event_id": len(events), "anomaly_type": "attack",
                           "channel": "?", "channel_idx": -1,
                           "t0": t0 + offset, "length": t - t0,
                           "t_end": t + offset})
        else:
            t += 1
    return events


def prepare(root: Path, max_fit: int = 250000,
            max_calib: int = 250000) -> dict:
    """Fit the scorer and build the calibration scores. No test file is read."""
    fit = pd.concat([load(root / f)[0] for f in FIT_FILES], ignore_index=True)
    if max_fit and len(fit) > max_fit:
        fit = fit.iloc[-max_fit:]
    channels = choose_channels(fit)
    scorer = FrozenScorer(channels).fit(fit)

    calib_df, calib_y = load(root / CALIB_FILE)
    if calib_y is not None and calib_y.sum() > 0:
        raise SystemExit(f"{CALIB_FILE} must be attack-free")
    if max_calib and len(calib_df) > max_calib:
        calib_df = calib_df.iloc[-max_calib:]

    return {"scorer": scorer, "channels": channels,
            "n_fit": int(len(fit)), "n_channels_total": int(fit.shape[1]),
            "calib_df": calib_df, "calib_scores": scorer.score(calib_df)}
