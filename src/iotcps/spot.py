# -*- coding: utf-8 -*-
"""SPOT / DSPOT — the competing adaptive threshold (Siffer et al., KDD 2017).

Reference: A. Siffer, P.-A. Fouque, A. Termier, C. Largouët, "Anomaly Detection
in Streams with Extreme Value Theory", KDD 2017. SPOT sets a streaming
threshold from extreme value theory: excesses over a high level `t` follow a
Generalised Pareto Distribution, whose fitted parameters give the quantile
`z_q` that is exceeded with probability `q`. DSPOT is the drift-aware variant —
SPOT applied to the residual against a moving average of the last `depth`
values that were not flagged.

Why this file exists: automatic thresholding for streams is not new, and this
project must not present a sliding quantile as if it were. SPOT is the
canonical prior method, so the study compares against it on identical streams,
seeds and anomaly scores, and the only claim left standing is about WHEN
adaptation pays off — not about having invented it.

Implementation notes:
  * GPD parameters are fitted by maximum likelihood using Grimshaw's
    reparametrisation (the method the original paper uses), with the
    exponential case (γ → 0) kept as an explicit candidate.
  * SPOT does not update its model on values it flags as anomalies; that is
    part of the algorithm, not an oversight, and it is what keeps a burst of
    anomalies from dragging the threshold up.
  * Refitting happens on every peak by default, as in the paper. `refit_every`
    exists only to bound runtime on long streams and is reported when used.
  * `max_peaks` bounds the excess buffer to the most recent N. The paper keeps
    every peak, which makes each refit O(N) and the whole stream O(N²): with
    the calibrated (smaller) q more values fall into the peak band, and a
    six-week stream pushed a single run past five minutes. Keeping the most
    excesses is also what a bounded-memory edge deployment would do.

    The cap was 4000 and the claim that this "changes the fitted tail
    negligibly" was WRONG; it is withdrawn. Truncating the buffer while letting
    n keep growing inflated n/n_peaks and pushed the threshold down — and
    because the cap only binds under strong drift (at g = 0 the peak count
    never approaches it), the bias was ONE-SIDED across drift levels and leaked
    straight into the budget-controllability comparison. Measured on
    zscore_ewma at g = 6: FPR 0.01464 capped vs 0.01306 uncapped, +12 %.

    Two changes: the cap is now 20000, which on these six-week streams never
    binds (the largest peak count observed is 4979) at a cost of ~15 % runtime;
    and `_n_effective()` keeps the POT rate estimate self-consistent should it
    ever bind on a longer stream. With the cap not binding, `_n_effective()`
    returns exactly n, so nothing else changes.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

EPS = 1e-12


# ── Generalised Pareto Distribution, ML fit ──────────────────────────────────
def _log_likelihood(y: np.ndarray, gamma: float, sigma: float) -> float:
    if sigma <= 0:
        return -np.inf
    n = y.shape[0]
    if abs(gamma) < 1e-10:                      # exponential limit
        return -n * np.log(sigma) - y.sum() / sigma
    z = 1.0 + gamma * y / sigma
    if np.any(z <= 0):
        return -np.inf
    return -n * np.log(sigma) - (1.0 + 1.0 / gamma) * np.log(z).sum()


def _grimshaw_w(x: float, y: np.ndarray) -> float:
    """u(x)·v(x) − 1, whose roots are the ML solutions (Grimshaw's trick)."""
    z = 1.0 + x * y
    if np.any(z <= 0):
        return np.nan
    u = np.mean(1.0 / z)
    v = 1.0 + np.mean(np.log(z))
    return u * v - 1.0


def _bisect(f, lo: float, hi: float, y: np.ndarray, iters: int = 60) -> Optional[float]:
    flo, fhi = f(lo, y), f(hi, y)
    if not (np.isfinite(flo) and np.isfinite(fhi)) or flo * fhi > 0:
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid, y)
        if not np.isfinite(fm):
            return None
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


def fit_gpd(y: np.ndarray, n_grid: int = 12) -> tuple:
    """Maximum-likelihood (γ, σ) for excesses `y` > 0. Returns (gamma, sigma)."""
    y = np.asarray(y, dtype=float)
    y = y[y > 0]
    if y.shape[0] < 5:
        m = float(y.mean()) if y.size else 1.0
        return 0.0, max(m, EPS)

    y_max, y_mean, y_min = float(y.max()), float(y.mean()), float(y.min())
    # candidate 1: the exponential case γ = 0, σ = mean(y)
    best = (0.0, max(y_mean, EPS))
    best_ll = _log_likelihood(y, *best)

    # Root search for x = γ/σ over the admissible domain (−1/y_max, +∞).
    #
    # Grimshaw's classical bracket for the positive side, (b, c) with
    # b = 2(ȳ−y_min)/(ȳ·y_min), degenerates when the smallest excess is close to
    # zero: on a sample with y_min ≈ 4e-4 it evaluates to (5.5e3, 1.9e7) while
    # the actual root sits at x ≈ 0.44. Searching there finds nothing and the
    # fit silently falls back to the exponential case, understating the tail.
    # A geometric scan of the whole domain is cheap and does not depend on
    # y_min behaving.
    eps = 1e-8
    neg_lim = (1.0 / y_max) * (1.0 - 1e-9)
    scale_inv = 1.0 / max(y_mean, EPS)
    xs = np.concatenate([
        -np.geomspace(neg_lim, eps, n_grid),                       # (−1/y_max, 0)
        np.geomspace(eps * scale_inv, 1e4 * scale_inv, 2 * n_grid),  # (0, +∞) scale-invariant
    ])
    # One broadcast instead of a Python loop over the grid: the scan is the hot
    # path (it runs on every refit, i.e. on every peak), and calling
    # _grimshaw_w 36 times per fit made the competitor cost hours over the grid.
    import warnings
    with np.errstate(divide="ignore", invalid="ignore"),             warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        zz = 1.0 + np.outer(xs, y)
        bad = np.any(zz <= 0, axis=1)
        zz = np.where(zz > 0, zz, np.nan)
        ws = np.nanmean(1.0 / zz, axis=1) * (1.0 + np.nanmean(np.log(zz), axis=1)) - 1.0
    ws[bad] = np.nan

    roots: List[float] = []
    for i in range(len(xs) - 1):
        w0, w1 = ws[i], ws[i + 1]
        if not (np.isfinite(w0) and np.isfinite(w1)) or w0 * w1 > 0:
            continue
        r = _bisect(_grimshaw_w, float(xs[i]), float(xs[i + 1]), y, iters=30)
        if r is not None and abs(r) > eps:
            roots.append(r)

    for x in roots:
        z = 1.0 + x * y
        if np.any(z <= 0):
            continue
        gamma = float(np.mean(np.log(z)))
        sigma = gamma / x
        ll = _log_likelihood(y, gamma, sigma)
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = (gamma, sigma), ll
    return best


def gpd_quantile(q: float, gamma: float, sigma: float, t: float,
                 n: int, n_peaks: int) -> float:
    """z_q: the level exceeded with probability q, given the fitted GPD tail."""
    if n_peaks <= 0:
        return t
    r = n * q / n_peaks
    if r <= 0 or r >= 1.0:
        return t
    if abs(gamma) < 1e-10:
        return t - sigma * np.log(r)
    return t + (sigma / gamma) * (r ** (-gamma) - 1.0)


# ── SPOT / DSPOT ─────────────────────────────────────────────────────────────
class SPOT:
    """Streaming Peaks-Over-Threshold threshold for a stream of scores.

    Parameters
    ----------
    q : target probability of exceeding the threshold (the alarm budget).
    level : quantile of the calibration batch used as the POT level `t`.
    depth : 0 → SPOT; > 0 → DSPOT on the residual against a moving average of
        the last `depth` non-flagged values.
    refit_every : refit the GPD on every k-th new peak (1 = every peak, as in
        the paper).
    """

    def __init__(self, q: float = 1e-2, level: float = 0.98, depth: int = 0,
                 refit_every: int = 1, max_peaks: int = 20000):
        self.q = float(q)
        self.level = float(level)
        self.depth = int(depth)
        self.refit_every = max(1, int(refit_every))
        self.max_peaks = int(max_peaks)

    # -- calibration ---------------------------------------------------------
    def fit(self, calibration: np.ndarray) -> "SPOT":
        cal = np.asarray(calibration, dtype=float)
        cal = cal[np.isfinite(cal)]
        if cal.size < 50:
            raise ValueError("calibration batch too short for SPOT")

        if self.depth > 0:
            self._window = list(cal[-self.depth:])
            self._wsum = float(np.sum(self._window))
            base = np.convolve(cal, np.ones(self.depth) / self.depth, mode="valid")
            work = cal[self.depth:] - base[:-1]
        else:
            self._window = []
            self._wsum = 0.0
            work = cal

        self.t_ = float(np.quantile(work, self.level))
        peaks = work[work > self.t_] - self.t_
        self.peaks_ = list(peaks)
        self.n_ = int(work.size)
        # Observation index at which each retained peak was seen. Needed only
        # when the buffer is capped: see _n_effective().
        self._peak_at = list(np.flatnonzero(work > self.t_).astype(int))
        self._since_refit = 0
        self.gamma_, self.sigma_ = fit_gpd(np.asarray(self.peaks_))
        self.z_ = gpd_quantile(self.q, self.gamma_, self.sigma_, self.t_,
                               self._n_effective(), len(self.peaks_))
        return self

    def _n_effective(self) -> int:
        """Observations the retained peaks were actually drawn from.

        `gpd_quantile` needs n and n_peaks to describe the SAME stretch of
        stream: the POT rate estimate is n_peaks / n. While the peak buffer is
        uncapped these agree by construction. Once `max_peaks` starts dropping
        the oldest excesses, n keeps growing while n_peaks stops — which
        inflates n/n_peaks and silently pushes the threshold DOWN. Because the
        cap only binds under strong drift (at g = 0 the peak count never
        reaches it), that bias appeared only in the drifted cells and leaked
        into the budget-controllability comparison.

        Fix: when the buffer is capped, count observations from the oldest
        RETAINED peak, so both quantities describe the same recent window.
        """
        if not self._peak_at or len(self.peaks_) < self.max_peaks:
            return self.n_
        return max(self.n_ - self._peak_at[0], len(self.peaks_))

    # -- streaming -----------------------------------------------------------
    def step(self, raw: float) -> float:
        """Process one sample causally and return its threshold in ORIGINAL score scale."""
        n_win = len(self._window)
        drift = (self._wsum / n_win) if (self.depth > 0 and n_win) else 0.0
        thr = self.z_ + drift
        x = raw - drift

        if not np.isfinite(x) or x > self.z_:
            return thr
        if x > self.t_:
            self.peaks_.append(x - self.t_)
            self._peak_at.append(self.n_)
            if len(self.peaks_) > self.max_peaks:
                del self.peaks_[0]
                del self._peak_at[0]
            self.n_ += 1
            self._since_refit += 1
            if self._since_refit >= self.refit_every:
                self._since_refit = 0
                self.gamma_, self.sigma_ = fit_gpd(np.asarray(self.peaks_))
                self.z_ = gpd_quantile(self.q, self.gamma_, self.sigma_,
                                       self.t_, self._n_effective(),
                                       len(self.peaks_))
        else:
            self.n_ += 1
        if self.depth > 0:
            self._window.append(raw)
            self._wsum += raw
            if len(self._window) > self.depth:
                self._wsum -= self._window.pop(0)
        return thr

    def run(self, scores: np.ndarray) -> np.ndarray:
        """Return the threshold used at each step, in the ORIGINAL score scale.

        Strictly causal: the threshold at t is computed from data before t.
        """
        scores = np.asarray(scores, dtype=float)
        out = np.empty(scores.shape[0])
        n_win = len(self._window)
        for i, raw in enumerate(scores):
            # running sum, not np.mean over the window: recomputing the mean of
            # a 2880-element list on every sample dominated the runtime (8.3 s
            # vs 2.3 s per stream) and produces the identical value.
            drift = (self._wsum / n_win) if (self.depth > 0 and n_win) else 0.0
            out[i] = self.z_ + drift
            x = raw - drift

            if not np.isfinite(x):
                continue
            if x > self.z_:
                continue                       # flagged: model is not updated
            if x > self.t_:
                self.peaks_.append(x - self.t_)
                self._peak_at.append(self.n_)
                if len(self.peaks_) > self.max_peaks:
                    del self.peaks_[0]
                    del self._peak_at[0]
                self.n_ += 1
                self._since_refit += 1
                if self._since_refit >= self.refit_every:
                    self._since_refit = 0
                    self.gamma_, self.sigma_ = fit_gpd(np.asarray(self.peaks_))
                    self.z_ = gpd_quantile(self.q, self.gamma_, self.sigma_,
                                           self.t_, self._n_effective(),
                                           len(self.peaks_))
            else:
                self.n_ += 1
            if self.depth > 0:
                self._window.append(raw)
                self._wsum += raw
                n_win += 1
                if n_win > self.depth:
                    self._wsum -= self._window.pop(0)
                    n_win -= 1
        return out
