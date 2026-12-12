# -*- coding: utf-8 -*-
"""Evaluation metrics (Sections 3.1 and 3.3 of the paper).

Two views of the same predictions, kept deliberately separate:

  * POINT-WISE — Precision/Recall/F1/FPR/PR-AUC over samples. FPR is always
    computed this way: a false alarm is operator load, and counting false
    alarms per event would understate the problem.
  * EVENT-WISE — an interval anomaly counts as detected if ANY sample inside
    it fires. This is the operationally meaningful notion of recall, and it is
    the only basis on which detection delay is defined.

Detection delay is averaged over DETECTED events only; the share of missed
events is reported alongside, because a delay averaged over a set that silently
excludes misses is otherwise uninterpretable.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def pointwise(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1, "fpr": fpr,
        "alarm_rate": float(y_pred.mean()),
    }


def ranking(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Threshold-free quality of the SCORER alone."""
    y_true = np.asarray(y_true).astype(int)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return {"pr_auc": float("nan"), "roc_auc": float("nan")}
    finite = np.isfinite(scores)
    if not finite.all():
        scores = np.where(finite, scores, np.nanmin(scores[finite]))
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }


def eventwise(events: Sequence[dict], y_pred: np.ndarray,
              offset: int) -> Dict[str, float]:
    """Event recall and detection delay.

    `events` carry absolute indices over the full horizon; `offset` is the
    index at which `y_pred` starts (the beginning of the stream segment).
    """
    y_pred = np.asarray(y_pred).astype(bool)
    n = y_pred.shape[0]
    delays: List[int] = []
    detected = 0
    for ev in events:
        a = ev["t0"] - offset
        b = min(ev["t_end"] - offset, n)
        if a < 0 or a >= n:
            continue
        window = y_pred[a:b]
        hit = np.flatnonzero(window)
        if hit.size:
            detected += 1
            delays.append(int(hit[0]))
    total = sum(1 for ev in events if 0 <= ev["t0"] - offset < n)
    return {
        "n_events": total,
        "events_detected": detected,
        "recall_event": detected / total if total else float("nan"),
        "miss_rate_event": 1.0 - detected / total if total else float("nan"),
        "mean_delay": float(np.mean(delays)) if delays else float("nan"),
        "median_delay": float(np.median(delays)) if delays else float("nan"),
        "delay_n": len(delays),
    }


def per_type(events: Sequence[dict], y_pred: np.ndarray,
             offset: int) -> Dict[str, Dict[str, float]]:
    """Event recall / delay broken down by anomaly type."""
    kinds = sorted({ev["anomaly_type"] for ev in events})
    return {k: eventwise([e for e in events if e["anomaly_type"] == k],
                         y_pred, offset)
            for k in kinds}


def evaluate(y_true: np.ndarray, scores: np.ndarray, y_pred: np.ndarray,
             events: Sequence[dict], offset: int) -> Dict[str, float]:
    """Full metric bundle for one (scorer, rule, scenario, seed) run."""
    out: Dict[str, float] = {}
    out.update(pointwise(y_true, y_pred))
    out.update(ranking(y_true, scores))
    ev = eventwise(events, y_pred, offset)
    out.update(ev)
    out["per_type"] = per_type(events, y_pred, offset)
    return out


# ── paired statistics over seeds ─────────────────────────────────────────────
def paired_bootstrap(a: Iterable[float], b: Iterable[float],
                     n_boot: int = 10000, seed: int = 12345,
                     alpha: float = 0.05) -> Dict[str, float]:
    """Bootstrap CI for the paired difference a − b across seeds.

    Seeds are the resampling unit: every method saw the same streams, so the
    pairing is exact and the CI reflects between-seed variability only.
    """
    a = np.asarray(list(a), dtype=float)
    b = np.asarray(list(b), dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = a.shape[0]
    if n == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    d = a - b
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1.0 - alpha / 2])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "n": int(n), "sd": float(d.std(ddof=1)) if n > 1 else float("nan")}


def equivalence(a: Iterable[float], b: Iterable[float], delta: float,
                **kw) -> Dict[str, float]:
    """TOST-style check: is the paired difference inside [−delta, +delta]?

    `verdict` separates the two ways a difference can leave the band, because
    they mean opposite things. H2 exists to rule out a COLLAPSE in recall, so
    "not equivalent" is only bad news when the CI sits below −delta; a CI above
    +delta means a is better than equivalent, which fails the letter of the
    equivalence test while satisfying its purpose.
    """
    res = paired_bootstrap(a, b, **kw)
    res["delta"] = float(delta)
    res["equivalent"] = bool(res["lo"] > -delta and res["hi"] < delta)
    if res["equivalent"]:
        res["verdict"] = "equivalent"
    elif res["lo"] >= delta:
        res["verdict"] = "better_than_equivalent"
    elif res["hi"] <= -delta:
        res["verdict"] = "worse"
    else:
        res["verdict"] = "inconclusive"
    res["no_collapse"] = bool(res["lo"] > -delta)
    return res


def bh_fdr(pvalues: Sequence[float], alpha: float = 0.05) -> np.ndarray:
    """Benjamini–Hochberg rejection mask."""
    p = np.asarray(list(pvalues), dtype=float)
    n = p.shape[0]
    order = np.argsort(p)
    thresh = alpha * (np.arange(1, n + 1) / n)
    passed = p[order] <= thresh
    k = np.flatnonzero(passed)
    mask = np.zeros(n, dtype=bool)
    if k.size:
        mask[order[:k[-1] + 1]] = True
    return mask
