# -*- coding: utf-8 -*-
"""Causal O(1) feature extraction (Section 3.1 of the paper).

Two complementary residuals per sensor, because neither alone is enough:

  TEMPORAL   r_j,t = x_j,t − EWMA_j,t−1
      Sensitive to abrupt change. Blind to sustained faults: the EWMA absorbs a
      step within a few dozen samples, so for an interval anomaly only the
      onset is visible — measured directly, a 2σ bias is back inside the normal
      band after ~30 samples.

  ANALYTICAL REDUNDANCY   q_j,t = x_j,t − (a_j + Σ_{k≠j} β_jk·x_k,t + harmonics)
      Each sensor is predicted from the others plus known calendar harmonics,
      by an OLS model fitted on the warm-up. A fault in ONE channel breaks that
      prediction for its whole duration — unlike r, which the EWMA restores to
      zero within a few dozen samples. This is the classical analytical-
      redundancy idea from CPS fault detection, and it is what makes sustained
      anomalies detectable at all.

      The harmonics matter more than they look: without them the prediction
      error is dominated by each sensor's own seasonal phase, which the other
      sensors cannot reproduce, and the natural spread of q swamps the fault it
      is supposed to reveal. Wall-clock phase is available on any IoT node, so
      using it costs nothing. A drifting seasonal amplitude then makes the
      fitted coefficients stale — which is one of the ways drift inflates the
      false-alarm rate.

  VARIABILITY   v_j,t = EWMA(|r_j,t|)  — catches variance faults and, in the
      opposite direction, a frozen sensor.

φ_t = [ r̃ | |r̃| | q̃ | |q̃| | ṽ ] ∈ R^{5D}, robustly standardised by median/MAD
estimated ON THE WARM-UP AND FROZEN. Freezing matters: if the standardisation
kept re-estimating in the stream, every detector would become adaptive by
accident and the ablation of the threshold rule would measure nothing.

|·| is kept alongside the signed value because Isolation Forest splits on
axis-aligned thresholds and would otherwise need two cuts for a symmetric
outlier.

Two implementations of the same recipe: `extract` (vectorised, used for the
experiments) and `StreamingFeatures` (one sample at a time, used for latency).
They are checked against each other in tests/test_core.py
(`test_streaming_matches_vectorised`).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .config import EWMA_WINDOW, EWMA_VAR_WINDOW, P_DAY, P_WEEK

MAD_TO_SIGMA = 1.4826
EPS = 1e-12


def _lam(window: int) -> float:
    return 2.0 / (window + 1.0)


def _ewma(x: np.ndarray, lam: float, init: float) -> np.ndarray:
    """m_t = lam·x_t + (1−lam)·m_{t−1}, with m_{−1} = init. Shape preserved."""
    zi = np.array([(1.0 - lam) * init])
    out, _ = lfilter([lam], [1.0, -(1.0 - lam)], x, zi=zi)
    return out


def temporal_residuals(x: np.ndarray) -> tuple:
    """Causal one-step residuals r and local variability v for an (n, D) block."""
    n, d = x.shape
    lam_r, lam_v = _lam(EWMA_WINDOW), _lam(EWMA_VAR_WINDOW)
    r = np.empty((n, d), dtype=float)
    v = np.empty((n, d), dtype=float)
    for j in range(d):
        col = x[:, j].astype(float)
        m = _ewma(col, lam_r, init=col[0])
        m_prev = np.concatenate(([col[0]], m[:-1]))   # strictly causal
        r[:, j] = col - m_prev
        v[:, j] = _ewma(np.abs(r[:, j]), lam_v, init=float(abs(r[0, j])))
    return r, v


# (period_in_samples, harmonic orders) — defaults match the simulator's 1-minute
# sampling. Real datasets sample at other rates (SWaT is 1 Hz), so the periods
# are a parameter, not a constant; pass an empty tuple to drop the harmonics
# entirely when the sampling interval is unknown.
DEFAULT_PERIODS = ((P_DAY, (1, 2, 3)), (P_WEEK, (1,)))


def harmonics(t: np.ndarray, periods=DEFAULT_PERIODS) -> np.ndarray:
    """Calendar regressors from the wall clock."""
    cols = []
    for period, orders in periods:
        for h in orders:
            w = 2.0 * np.pi * h * t / period
            cols.append(np.cos(w))
            cols.append(np.sin(w))
    if not cols:
        return np.zeros((len(t), 0))
    return np.column_stack(cols)


class CrossSensorModel:
    """Leave-one-out linear predictor of every sensor from the others.

    q = x − (B·x + Hc·G + a) with B[j, j] = 0: one small matrix-vector product
    per sample, O(D² + D·H) with D = 5 and H = 8 — nothing on an edge node.
    """

    def __init__(self, periods=DEFAULT_PERIODS) -> None:
        self.periods = tuple(periods)
        self.B_: np.ndarray | None = None
        self.G_: np.ndarray | None = None
        self.a_: np.ndarray | None = None

    def fit(self, x: np.ndarray, t: np.ndarray) -> "CrossSensorModel":
        n, d = x.shape
        Hc = harmonics(t, self.periods)
        h = Hc.shape[1]
        B = np.zeros((d, d))
        G = np.zeros((d, h))
        a = np.zeros(d)
        for j in range(d):
            others = [k for k in range(d) if k != j]
            A = np.column_stack([x[:, others], Hc, np.ones(n)])
            coef, *_ = np.linalg.lstsq(A, x[:, j], rcond=None)
            B[j, others] = coef[:d - 1]
            G[j] = coef[d - 1:d - 1 + h]
            a[j] = coef[-1]
        self.B_, self.G_, self.a_ = B, G, a
        return self

    def residuals(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        return x - (x @ self.B_.T + harmonics(t, self.periods) @ self.G_.T
                    + self.a_)


class FeatureScaler:
    """Robust (median/MAD) scaler fitted on the warm-up and then frozen."""

    def __init__(self) -> None:
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, blocks: tuple) -> "FeatureScaler":
        stacked = np.concatenate(blocks, axis=1)
        med = np.median(stacked, axis=0)
        mad = np.median(np.abs(stacked - med), axis=0) * MAD_TO_SIGMA
        self.center_ = med
        self.scale_ = np.maximum(mad, EPS)
        return self

    def standardise(self, blocks: tuple) -> tuple:
        if self.center_ is None:
            raise RuntimeError("FeatureScaler.fit must be called first")
        stacked = np.concatenate(blocks, axis=1)
        z = (stacked - self.center_) / self.scale_
        out, i = [], 0
        for b in blocks:
            out.append(z[:, i:i + b.shape[1]])
            i += b.shape[1]
        return tuple(out)


def assemble(r_z: np.ndarray, q_z: np.ndarray, v_z: np.ndarray) -> np.ndarray:
    return np.concatenate([r_z, np.abs(r_z), q_z, np.abs(q_z), v_z], axis=1)


def extract(x_warm: np.ndarray, x_stream: np.ndarray,
            periods=DEFAULT_PERIODS) -> dict:
    """Fit scaler + cross-sensor model on the warm-up; return features.

    The EWMA state carries over from warm-up into the stream (the detector is
    not restarted at the boundary), so the full block is filtered at once and
    split afterwards.
    """
    n_warm = x_warm.shape[0]
    full = np.vstack([x_warm, x_stream])
    t = np.arange(full.shape[0], dtype=float)

    r, v = temporal_residuals(full)
    cross = CrossSensorModel(periods).fit(x_warm, t[:n_warm])
    q = cross.residuals(full, t)

    scaler = FeatureScaler().fit((r[:n_warm], q[:n_warm], v[:n_warm]))
    r_z, q_z, v_z = scaler.standardise((r, q, v))
    phi = assemble(r_z, q_z, v_z)

    # combined absolute residual, consumed by the statistical detector
    rq_z = np.maximum(np.abs(r_z), np.abs(q_z))

    return {
        "phi_warm": phi[:n_warm], "phi_stream": phi[n_warm:],
        "resid_warm": rq_z[:n_warm], "resid_stream": rq_z[n_warm:],
        "scaler": scaler, "cross": cross,
    }


def make_streaming(x_warm: np.ndarray, scaler: "FeatureScaler",
                   cross: "CrossSensorModel") -> "StreamingFeatures":
    """Streaming extractor warmed to the exact state `extract` ends warm-up in."""
    sf = StreamingFeatures(scaler, cross,
                           m0=x_warm[0].astype(float),
                           v0=np.zeros(x_warm.shape[1]))
    for t in range(x_warm.shape[0]):
        sf.update(x_warm[t])
    return sf


class StreamingFeatures:
    """Sample-at-a-time twin of `extract`, for honest per-sample latency."""

    def __init__(self, scaler: FeatureScaler, cross: CrossSensorModel,
                 m0: np.ndarray, v0: np.ndarray):
        self.lam_r = _lam(EWMA_WINDOW)
        self.lam_v = _lam(EWMA_VAR_WINDOW)
        self.m = np.array(m0, dtype=float)
        self.v = np.array(v0, dtype=float)
        self.center = scaler.center_
        self.scale = scaler.scale_
        self.B = cross.B_
        self.G = cross.G_
        self.a = cross.a_
        self.periods = cross.periods
        self.d = self.m.shape[0]
        self.t = 0.0

    def update(self, x_t: np.ndarray) -> np.ndarray:
        r = x_t - self.m
        self.m = self.lam_r * x_t + (1.0 - self.lam_r) * self.m
        self.v = self.lam_v * np.abs(r) + (1.0 - self.lam_v) * self.v
        hc = harmonics(np.array([self.t]), self.periods)
        self.t += 1.0
        q = x_t - (self.B @ x_t + self.G @ hc[0] + self.a)
        z = (np.concatenate([r, q, self.v]) - self.center) / self.scale
        d = self.d
        r_z, q_z, v_z = z[:d], z[d:2 * d], z[2 * d:]
        return np.concatenate([r_z, np.abs(r_z), q_z, np.abs(q_z), v_z])
