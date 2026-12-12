# -*- coding: utf-8 -*-
"""Anomaly scorers and threshold rules (Sections 3.1--3.2 of the paper).

Separation of concerns is the point of this module: a SCORER turns features
into S_t, a THRESHOLD RULE turns S_t into an alarm. The proposed contribution
lives entirely in the threshold rule, so the ablation can hold the scorer fixed
and swap only the rule — any quality difference is then attributable to the
rule and nothing else.
"""
from __future__ import annotations

import bisect
from typing import List

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from .config import (
    ALPHA_HYBRID, DSPOT_DEPTH, DSPOT_Q, GAMMA, IFOREST_ESTIMATORS, IFOREST_MAX_SAMPLES,
    KAPPA_FLOOR, OCSVM_FIT_SUBSAMPLE, OCSVM_GAMMA, OCSVM_NU, SPOT_LEVEL,
    SPOT_REFIT_EVERY, WINDOW_ADAPTIVE,
)
from .spot import SPOT

MAD_TO_SIGMA = 1.4826
EPS = 1e-12


def _robust_z(values: np.ndarray, center: float, scale: float) -> np.ndarray:
    return (values - center) / max(scale, EPS)


def _robust_params(values: np.ndarray) -> tuple:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med))) * MAD_TO_SIGMA
    return med, max(mad, EPS)


# ── scorers ──────────────────────────────────────────────────────────────────
class Scorer:
    """Interface: fit on warm-up features, score stream features."""
    key = "base"

    def fit(self, phi_warm: np.ndarray, resid_warm: np.ndarray) -> "Scorer":
        raise NotImplementedError

    def score(self, phi: np.ndarray, resid: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @property
    def warm_scores_(self) -> np.ndarray:
        return self._warm_scores


class ZScoreEWMA(Scorer):
    """Classical statistical limit: the largest standardised residual.

    `resid` already carries max(|r̃|, |q̃|) per channel (see features.extract),
    so this is the usual "any channel outside its control band" rule.
    """
    key = "zscore_ewma"

    def fit(self, phi_warm, resid_warm):
        self._warm_scores = self.score(phi_warm, resid_warm)
        return self

    def score(self, phi, resid):
        return np.max(resid, axis=1)


class IForest(Scorer):
    """Isolation Forest over the multivariate feature vector."""
    key = "iforest"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.model: IsolationForest | None = None

    def fit(self, phi_warm, resid_warm):
        self.model = IsolationForest(
            n_estimators=IFOREST_ESTIMATORS, max_samples=IFOREST_MAX_SAMPLES,
            contamination="auto", random_state=self.seed, n_jobs=1,
        ).fit(phi_warm)
        self._warm_scores = self.score(phi_warm, resid_warm)
        return self

    def score(self, phi, resid):
        return -self.model.decision_function(phi)


class OCSVM(Scorer):
    """One-Class SVM (RBF) on a subsample of the warm-up — O(n²) fit."""
    key = "ocsvm"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.model: OneClassSVM | None = None

    def fit(self, phi_warm, resid_warm):
        rng = np.random.Generator(np.random.PCG64(self.seed))
        n = phi_warm.shape[0]
        idx = (rng.choice(n, OCSVM_FIT_SUBSAMPLE, replace=False)
               if n > OCSVM_FIT_SUBSAMPLE else np.arange(n))
        self.model = OneClassSVM(nu=OCSVM_NU, kernel="rbf", gamma=OCSVM_GAMMA)
        self.model.fit(phi_warm[idx])
        self._warm_scores = self.score(phi_warm, resid_warm)
        return self

    def score(self, phi, resid):
        return -self.model.decision_function(phi)


class HybridScorer(Scorer):
    """Proposed score: S = α·S̃_IF + (1−α)·S̃_residual.

    Both components are mapped onto a common scale by a robust z-transform
    estimated on the warm-up, so α is interpretable as a genuine mixing weight
    and not an artefact of the two scores living on different scales.
    """
    key = "hybrid"

    def __init__(self, seed: int = 0, alpha: float = ALPHA_HYBRID):
        self.seed = seed
        self.alpha = alpha
        self.iforest = IForest(seed=seed)
        self.resid = ZScoreEWMA()

    def fit(self, phi_warm, resid_warm):
        self.iforest.fit(phi_warm, resid_warm)
        self.resid.fit(phi_warm, resid_warm)
        self._if_params = _robust_params(self.iforest.warm_scores_)
        self._r_params = _robust_params(self.resid.warm_scores_)
        self._warm_scores = self._mix(self.iforest.warm_scores_,
                                      self.resid.warm_scores_)
        return self

    def _mix(self, s_if: np.ndarray, s_r: np.ndarray) -> np.ndarray:
        a = _robust_z(s_if, *self._if_params)
        b = _robust_z(s_r, *self._r_params)
        return self.alpha * a + (1.0 - self.alpha) * b

    def score(self, phi, resid):
        return self._mix(self.iforest.score(phi, resid),
                         self.resid.score(phi, resid))


SCORERS = {
    "zscore_ewma": ZScoreEWMA,
    "iforest": IForest,
    "ocsvm": OCSVM,
    "hybrid": HybridScorer,
}


def make_scorer(key: str, seed: int = 0) -> Scorer:
    cls = SCORERS[key]
    return cls(seed=seed) if cls is not ZScoreEWMA else cls()


# ── threshold rules ──────────────────────────────────────────────────────────
class SlidingQuantile:
    """Sliding-window quantile over a stream.

    A sorted list with bisect insert/remove: O(log W) comparisons plus a
    contiguous shift. For W = 2880 the shift is ~23 KB of memmove, which is
    well under a microsecond — small enough that the adaptive rule stays inside
    the edge budget of H3, and small enough that the deployment claim is about
    a real implementation rather than an offline convenience.
    """

    def __init__(self, window: int, q: float):
        self.window = int(window)
        self.q = float(q)
        self._sorted: List[float] = []
        self._fifo: List[float] = []

    def push(self, value: float) -> None:
        bisect.insort(self._sorted, value)
        self._fifo.append(value)
        if len(self._fifo) > self.window:
            old = self._fifo.pop(0)
            i = bisect.bisect_left(self._sorted, old)
            self._sorted.pop(i)

    def quantile(self) -> float:
        n = len(self._sorted)
        if n == 0:
            return float("nan")
        # linear interpolation, same convention as numpy's default
        pos = self.q * (n - 1)
        lo = int(np.floor(pos))
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        return self._sorted[lo] * (1.0 - frac) + self._sorted[hi] * frac

    def __len__(self) -> int:
        return len(self._fifo)


class ThresholdRule:
    key = "base"

    def fit(self, warm_scores: np.ndarray) -> "ThresholdRule":
        raise NotImplementedError

    def apply(self, scores: np.ndarray) -> np.ndarray:
        """Return the threshold τ_t used at each stream index."""
        raise NotImplementedError


class FixedThreshold(ThresholdRule):
    """τ = Q_{1−γ}(S_warm), constant for the whole stream."""
    key = "fixed"

    def __init__(self, gamma: float = GAMMA):
        self.gamma = gamma

    def fit(self, warm_scores):
        self.tau_ = float(np.quantile(warm_scores, 1.0 - self.gamma))
        return self

    def apply(self, scores):
        return np.full(scores.shape[0], self.tau_)


class AdaptiveThreshold(ThresholdRule):
    """τ_t = max( Q_{1−γ}(S_{t−W:t−1}), τ_floor ) — the proposed rule.

    Strictly causal: the window holds scores up to t−1 only, so the sample being
    judged never contributes to its own threshold.

    τ_floor sits between the warm-up median and τ_fixed. Without it the
    threshold would slide down to the noise floor on long clean stretches and
    manufacture alarms out of ordinary variation; expressing it as an
    interpolation (rather than a multiple of τ_fixed) keeps it well defined when
    scores are negative, which robust z-scores routinely are.
    """
    key = "adaptive"

    def __init__(self, gamma: float = GAMMA, window: int = WINDOW_ADAPTIVE,
                 kappa: float = KAPPA_FLOOR):
        self.gamma = gamma
        self.window = window
        self.kappa = kappa

    def fit(self, warm_scores):
        self.tau_fixed_ = float(np.quantile(warm_scores, 1.0 - self.gamma))
        med = float(np.median(warm_scores))
        self.tau_floor_ = med + self.kappa * (self.tau_fixed_ - med)
        # seed the window with the tail of the warm-up so the stream starts warm
        self._seed = np.asarray(warm_scores[-self.window:], dtype=float)
        return self

    def apply(self, scores):
        sq = SlidingQuantile(self.window, 1.0 - self.gamma)
        for value in self._seed:
            sq.push(float(value))
        out = np.empty(scores.shape[0])
        floor = self.tau_floor_
        for t in range(scores.shape[0]):
            out[t] = max(sq.quantile(), floor)   # window holds scores < t
            sq.push(float(scores[t]))
        return out


class GuardedAdaptiveThreshold(AdaptiveThreshold):
    """Rolling quantile whose window is protected from its own alarms.

    Identical to `AdaptiveThreshold` except for what enters the window: instead
    of every score, it pushes min(v, τ + c·(τ − median)), where τ is the current
    threshold and the median is the window's. A sustained anomaly — a long
    attack — can then no longer fill the window and drag the threshold up after
    itself, which is what made the plain rule under-spend its budget and miss
    attacks on HAI.

    Why a MARGIN c and not simply dropping or clamping alarms:
      * dropping flagged values spirals: in normal operation a fraction γ is
        flagged; removing them leaves only the lower 1−γ, whose (1−γ) quantile
        is below τ, so the next τ is lower, more are flagged, and so on;
      * clamping at τ itself (c = 0) stops the spiral but FREEZES the threshold
        under upward drift. Every pushed value is ≤ the τ of its moment, so by
        induction τ never exceeds B = max(max(seed window), τ_floor): the window
        only ever holds values ≤ B, hence so is its quantile. Under sustained
        upward drift the scores leave B behind and the FPR grows without bound
        (tests/test_core.py checks the bound);
      * a small positive margin lets gradual drift creep through while still
        capping the far-out values a long attack produces.

    c = None disables the guard and reproduces `AdaptiveThreshold` bit-for-bit.
    """
    key = "adaptive_guarded"

    def __init__(self, gamma: float = GAMMA, window: int = WINDOW_ADAPTIVE,
                 kappa: float = KAPPA_FLOOR, c=0.1):
        super().__init__(gamma=gamma, window=window, kappa=kappa)
        self.c = c

    def apply(self, scores):
        if self.c is None:
            return super().apply(scores)
        hi = SlidingQuantile(self.window, 1.0 - self.gamma)
        md = SlidingQuantile(self.window, 0.5)
        for value in self._seed:
            hi.push(float(value))
            md.push(float(value))
        out = np.empty(scores.shape[0])
        floor = self.tau_floor_
        c = float(self.c)
        for t in range(scores.shape[0]):
            thr = max(hi.quantile(), floor)      # window holds scores < t
            out[t] = thr
            v = float(scores[t])
            cap = thr + c * max(thr - md.quantile(), 1e-12)
            pv = v if v <= cap else cap
            hi.push(pv)
            md.push(pv)
        return out


class OracleFixedThreshold(ThresholdRule):
    """τ = Q_{1−γ}(S_stream) — the best CONSTANT threshold, fitted on the future.

    Not deployable; it exists to make the comparison fair. An adaptive quantile
    threshold holds the alarm rate at γ essentially by construction, so beating
    an uncalibrated static threshold on FPR proves little on its own. This arm
    fixes the alarm budget at exactly γ for a constant threshold, so the
    remaining question is the one worth asking: does letting the threshold VARY
    IN TIME buy anything beyond calibration?

    WHICH ORACLE IS THIS. There are two distinct controls in this project and
    conflating them has already produced wrong statements in the documents:

      * `oracle_fixed` — THIS class. It takes the (1−γ) quantile of the WHOLE
        stream of scores. It does NOT read labels. What it is given for free is
        hindsight over the full stream, so it lands on an ALARM RATE of exactly
        γ — which on a contaminated stream is not an FPR of γ.
      * `oracle` — `experiment.oracle_fpr_threshold`, the arm used in E12. It
        takes the quantile of the NORMAL points only, so it DOES read labels
        and lands on a realised FPR of exactly the target.

    Statements of the form "the control sets its threshold using the labels"
    are true of `oracle`, not of this class.
    """
    key = "oracle_fixed"

    def __init__(self, gamma: float = GAMMA):
        self.gamma = gamma

    def fit(self, warm_scores):
        return self

    def apply(self, scores):
        tau = float(np.quantile(scores, 1.0 - self.gamma))
        self.tau_ = tau
        return np.full(scores.shape[0], tau)


class SPOTThreshold(ThresholdRule):
    """Competing adaptive threshold: SPOT / DSPOT (Siffer et al., KDD 2017).

    Included because automatic thresholding for streams is prior art. Sharing
    the interface means it sees exactly the same warm-up scores and the same
    stream as every other rule, so the comparison isolates the thresholding
    strategy and nothing else. `q` is set to γ, so it aims at the same alarm
    budget as the other arms by construction.
    """
    key = "spot"

    def __init__(self, gamma: float = DSPOT_Q, level: float = SPOT_LEVEL,
                 depth: int = 0, refit_every: int = SPOT_REFIT_EVERY):
        self.gamma = gamma
        self.level = level
        self.depth = depth
        self.refit_every = refit_every

    def fit(self, warm_scores):
        self._spot = SPOT(q=self.gamma, level=self.level, depth=self.depth,
                          refit_every=self.refit_every).fit(warm_scores)
        return self

    def apply(self, scores):
        return self._spot.run(scores)


class DSPOTThreshold(SPOTThreshold):
    """DSPOT — SPOT on the residual against a moving average (drift-aware)."""
    key = "dspot"

    def __init__(self, gamma: float = DSPOT_Q, level: float = SPOT_LEVEL,
                 depth: int = DSPOT_DEPTH, refit_every: int = SPOT_REFIT_EVERY):
        # gamma here is SPOT's q, calibrated on tuning seeds so the realised
        # alarm rate lands on the shared budget γ rather than 3× it.
        super().__init__(gamma=gamma, level=level, depth=depth,
                         refit_every=refit_every)


RULES = {"fixed": FixedThreshold, "adaptive": AdaptiveThreshold,
         "adaptive_guarded": GuardedAdaptiveThreshold,
         "oracle_fixed": OracleFixedThreshold,
         "spot": SPOTThreshold, "dspot": DSPOTThreshold}


def make_rule(key: str, **kwargs) -> ThresholdRule:
    return RULES[key](**kwargs)
