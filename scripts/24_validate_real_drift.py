# -*- coding: utf-8 -*-
"""E18 — Confirmatory external validation on drifting real telemetry:
GECCO 2018 (physical water-quality CPS, 1-min, 43 events) and
SMD (28 independent server streams, 327 events, stratified label-blind by drift).

Protocol (frozen in `iotcps.real_drift` BEFORE evaluating test labels)
----------------------------------------------------------------------
  Scorer   FrozenScorer (analytical redundancy q-only, MIN_MAD_TO_SD = 0.05) —
           identical to HAI E11/E13/E14/E16. Secondary robustness check on
           GECCO 2018 also runs `r_plus_q` (zscore_ewma without harmonics).
  Targets  GECCO 2018: FPR ∈ {0.005, 0.01, 0.02}; SMD: primary FPR = 0.01.
  Calib    Deployable arms (`rolling_quantile`, `guarded` c=0.1, `dspot`) are
           calibrated exclusively on the calibration segment (no test labels),
           then frozen and evaluated causally on the test stream.
  Controls Three complementary controls:
           1. `fixed` (static threshold from calib) — measures drift severity.
           2. `oracle` (constant threshold at exact `target` FPR on normal test
              points) — matches E12/E14.
           3. `oracle_at_<arm>` (constant threshold at the EXACT realised FPR
              of `<arm>` on each stream) — matches E17 per-stream matching,
              eliminating any residual FPR mismatch on unseen streams.
  Diag     `clean_window` (normal-only sliding window, label-aware) isolates
           window contamination, identical to E16/E17.

Writes outputs/38_real_drift_validation.json and
       outputs/figures/fig19_real_drift_validation.png.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import stats

from iotcps.config import (
    BOOTSTRAP_REPLICATES, DSPOT_DEPTH, SPOT_LEVEL, SPOT_REFIT_EVERY,
    WINDOW_ADAPTIVE,
)
from iotcps.detectors import SlidingQuantile, make_rule
from iotcps.experiment import environment_meta
from iotcps.hai import events_from_labels
from iotcps.metrics import bh_fdr, paired_bootstrap
from iotcps.paths import DATA_REAL, OUTPUTS, console_utf8, ensure_dirs, write_json
from iotcps.real_drift import (
    DRIFT_LOW_MAX, DRIFT_MID_MAX, GECCO18_CALIB, GECCO18_FIT, SMD_FIT_FRAC,
    list_smd_machines, prepare_gecco18, prepare_smd_machine,
)

GECCO_TARGETS = (0.005, 0.01, 0.02)
SMD_TARGET = 0.01
GUARD_C_DEFAULT = 0.1
GUARD_C_E15 = 0.25
TOL_LO, TOL_HI = 0.9, 1.1
CALIB_CONV_TOL = 0.15
GECCO_BLOCK_LEN = 300   # 5 hours at 1 min (> longest GECCO event 253 min)
GECCO_BLOCK_SENSITIVITY = (120, 300, 600, 1440)
N_BLOCK_BOOT = 1000


def _make_arm_rule(arm: str, param: float, target: float = 0.01):
    if arm == "rolling_quantile":
        return make_rule("adaptive", gamma=param, window=WINDOW_ADAPTIVE)
    if arm == "guarded":
        return make_rule("adaptive_guarded", gamma=param, window=WINDOW_ADAPTIVE,
                         c=GUARD_C_DEFAULT)
    if arm == "guarded_c025":
        return make_rule("adaptive_guarded", gamma=param, window=WINDOW_ADAPTIVE,
                         c=GUARD_C_E15)
    if arm == "dspot":
        lvl = min(SPOT_LEVEL, 1.0 - 2.5 * target)
        return make_rule("dspot", gamma=param, level=lvl,
                         depth=DSPOT_DEPTH, refit_every=SPOT_REFIT_EVERY)
    raise ValueError(arm)


def apply_clean_window(scores: np.ndarray, calib: np.ndarray, gamma: float,
                       y: np.ndarray) -> np.ndarray:
    """Diagnostic label-aware rolling quantile: only y == 0 points enter window."""
    rule = make_rule("adaptive", gamma=gamma, window=WINDOW_ADAPTIVE).fit(calib)
    sq = SlidingQuantile(WINDOW_ADAPTIVE, 1.0 - gamma)
    for v in rule._seed:
        sq.push(float(v))
    floor = rule.tau_floor_
    out = np.empty(scores.shape[0])
    for t in range(scores.shape[0]):
        out[t] = max(sq.quantile(), floor)
        if y[t] == 0:
            sq.push(float(scores[t]))
    return out


def calibrate_on_stream(arm: str, fit_scores: np.ndarray,
                        calib_scores: np.ndarray, target: float,
                        n_grid: int = 13, n_bisect: int = 10) -> dict:
    """Strictly causal log-space bracketed bisection on calibration stream.

    Seeds the threshold rule strictly on `fit_scores` (prior to `calib_scores`)
    and evaluates realized alarm rate on `calib_scores` (zero look-ahead and
    zero DSPOT double-counting of `calib_scores`).
    """
    p_lo = max(target / 100.0, 1e-5)
    p_hi = min(target * 20.0, 0.25)
    if arm == "dspot":
        lvl = min(SPOT_LEVEL, 1.0 - 2.5 * target)
        p_hi = min(p_hi, max(1.0 - lvl - 1e-4, target * 2.0))

    def _eval(p: float) -> float:
        tau = _make_arm_rule(arm, p, target=target).fit(fit_scores).apply(calib_scores)
        return float((calib_scores > tau).mean())

    grid = np.geomspace(p_lo, p_hi, n_grid)
    hist = []
    for p in grid:
        pf = float(p)
        hist.append({"param": pf, "fpr": _eval(pf)})

    # Find tightest bracket crossing target on the coarse log-grid
    lo_b, hi_b = None, None
    for i in range(len(hist) - 1):
        f0, f1 = hist[i]["fpr"], hist[i + 1]["fpr"]
        if (f0 <= target <= f1) or (f1 <= target <= f0):
            lo_b, hi_b = hist[i], hist[i + 1]
            break

    if lo_b is not None and hi_b is not None:
        a_p, a_f = lo_b["param"], lo_b["fpr"]
        b_p, b_f = hi_b["param"], hi_b["fpr"]
        for _ in range(n_bisect):
            if min(abs(a_f - target), abs(b_f - target)) < 0.02 * target:
                break
            mid = float(np.sqrt(a_p * b_p))
            mf = _eval(mid)
            hist.append({"param": mid, "fpr": mf})
            if (a_f <= target <= mf) or (mf <= target <= a_f):
                b_p, b_f = mid, mf
            else:
                a_p, a_f = mid, mf

    best = min(hist, key=lambda r: abs(r["fpr"] - target))
    converged = bool(abs(best["fpr"] - target) <= CALIB_CONV_TOL * target)
    return {
        "param": best["param"],
        "calib_fpr": best["fpr"],
        "converged": converged,
        "n_evals": len(hist),
    }


def oracle_threshold(scores: np.ndarray, y: np.ndarray, target_fpr: float) -> np.ndarray:
    """Constant threshold hitting `target_fpr` on normal points of `scores`."""
    normal = scores[y == 0]
    if target_fpr <= 0.0:
        tau = float(np.max(normal)) + 1e-12
    elif target_fpr >= 1.0:
        tau = float(np.min(normal)) - 1e-12
    else:
        tau = float(np.quantile(normal, 1.0 - target_fpr))
    return np.full(scores.shape[0], tau)


def point_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "alarm_rate": (tp + fp) / len(y) if len(y) else 0.0,
        "recall": rec,
        "precision": prec,
        "f1": 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0,
    }


def event_hits(events: list, pred: np.ndarray) -> List[int]:
    return [int(pred[e["t0"]:e["t_end"]].any()) for e in events]


def mcnemar_exact(hits_a: List[int], hits_b: List[int]) -> dict:
    d = [a - b for a, b in zip(hits_a, hits_b)]
    b = sum(1 for v in d if v > 0)
    c = sum(1 for v in d if v < 0)
    n = b + c
    p = 1.0 if n == 0 else float(stats.binomtest(b, n, 0.5).pvalue)
    # Paired bootstrap over events
    rng = np.random.default_rng(19)
    da = np.asarray(d, dtype=float)
    idx = rng.integers(0, len(da), size=(BOOTSTRAP_REPLICATES, len(da)))
    boots = da[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "delta": float(da.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "only_a": int(b),
        "only_b": int(c),
        "n_discordant": int(n),
        "n_events": int(len(da)),
        "p_value": p,
        "significant_exact": bool(p < 0.05),
        "significant_ci": bool(lo > 0 or hi < 0),
    }


def block_bootstrap_paired(y: np.ndarray, pa: np.ndarray, pb: np.ndarray,
                           metric_key: str = "recall",
                           n_boot: int = N_BLOCK_BOOT,
                           block: int = GECCO_BLOCK_LEN, seed: int = 17) -> dict:
    """Exact paired block bootstrap using O(n) prefix sums per block."""
    rng = np.random.default_rng(seed)
    n = len(y)
    blk = min(block, n)
    n_blocks = max(1, n // blk)
    n_starts = max(1, n - blk + 1)

    def _block_sums(arr: np.ndarray) -> np.ndarray:
        cs = np.empty(n + 1, dtype=np.int64)
        cs[0] = 0
        np.cumsum(arr, out=cs[1:])
        return cs[blk:] - cs[:-blk]

    y1 = (y == 1).astype(np.int64)
    y0 = 1 - y1
    pa_i = (pa == 1).astype(np.int64)
    pb_i = (pb == 1).astype(np.int64)

    tp_a_b = _block_sums(pa_i & y1)
    fp_a_b = _block_sums(pa_i & y0)
    fn_a_b = _block_sums((1 - pa_i) & y1)

    tp_b_b = _block_sums(pb_i & y1)
    fp_b_b = _block_sums(pb_i & y0)
    fn_b_b = _block_sums((1 - pb_i) & y1)

    starts = rng.integers(0, n_starts, size=(n_boot, n_blocks))

    def _metric_vec(tp_b, fp_b, fn_b):
        tp = tp_b[starts].sum(axis=1).astype(float)
        fn = fn_b[starts].sum(axis=1).astype(float)
        if metric_key == "recall":
            den = tp + fn
            return np.where(den > 0, tp / np.maximum(den, 1.0), 0.0)
        fp = fp_b[starts].sum(axis=1).astype(float)
        den = 2.0 * tp + fp + fn
        return np.where(den > 0, 2.0 * tp / np.maximum(den, 1.0), 0.0)

    diffs = _metric_vec(tp_a_b, fp_a_b, fn_a_b) - _metric_vec(tp_b_b, fp_b_b, fn_b_b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point_diff = point_metrics(y, pa)[metric_key] - point_metrics(y, pb)[metric_key]
    return {
        "delta": float(point_diff),
        "boot_mean": float(diffs.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "n_boot": n_boot,
        "block": blk,
        "significant": bool(lo > 0 or hi < 0),
    }


def eval_stream_all_arms(fit_scores: np.ndarray, calib: np.ndarray,
                         scores: np.ndarray, y: np.ndarray,
                         events: list, target: float) -> dict:
    """Evaluate all deployable, control, and diagnostic arms on one stream."""
    calib_info = {}
    taus: Dict[str, np.ndarray] = {}

    taus["fixed"] = np.full(scores.shape[0], float(np.quantile(calib, 1.0 - target)))
    taus["oracle"] = oracle_threshold(scores, y, target)

    for arm in ("rolling_quantile", "guarded", "guarded_c025", "dspot"):
        c = calibrate_on_stream(arm, fit_scores, calib, target)
        calib_info[arm] = c
        taus[arm] = _make_arm_rule(arm, c["param"], target=target).fit(calib).apply(scores)

    taus["clean_window"] = apply_clean_window(
        scores, calib, calib_info["rolling_quantile"]["param"], y)

    preds: Dict[str, np.ndarray] = {}
    hits: Dict[str, List[int]] = {}
    metrics: Dict[str, dict] = {}

    for arm, tau in taus.items():
        pred = (scores > tau).astype(np.int8)
        preds[arm] = pred
        h = event_hits(events, pred)
        hits[arm] = h
        m = point_metrics(y, pred)
        m["recall_event"] = float(np.mean(h)) if h else float("nan")
        m["fpr_ratio"] = m["fpr"] / target
        m["matched"] = bool(TOL_LO <= m["fpr_ratio"] <= TOL_HI)
        metrics[arm] = m

    # E17 per-stream exact-FPR oracle controls for every adaptive arm
    for arm in ("rolling_quantile", "guarded", "guarded_c025", "dspot", "clean_window"):
        okey = f"oracle_at_{arm}"
        otau = oracle_threshold(scores, y, metrics[arm]["fpr"])
        opred = (scores > otau).astype(np.int8)
        preds[okey] = opred
        oh = event_hits(events, opred)
        hits[okey] = oh
        om = point_metrics(y, opred)
        om["recall_event"] = float(np.mean(oh)) if oh else float("nan")
        om["fpr_ratio"] = om["fpr"] / target
        om["fpr_gap_abs"] = abs(om["fpr"] - metrics[arm]["fpr"])
        metrics[okey] = om

    return {"calib": calib_info, "metrics": metrics, "preds": preds, "hits": hits}


def run_gecco18(root: Path, scorer_kind: str = "q_only") -> dict:
    prep = prepare_gecco18(root, scorer_kind=scorer_kind)
    fit_s, calib, scores, y, events = (
        prep["fit_scores"], prep["calib_scores"], prep["eval_scores"],
        prep["y_eval"], prep["events"],
    )
    lens = [e["length"] for e in events]
    q50_c, q99_c = np.quantile(calib, [0.50, 0.99])
    q50_e, q99_e = np.quantile(scores[y == 0], [0.50, 0.99])

    out = {
        "scorer_kind": scorer_kind,
        "n_fit": prep["n_fit"],
        "n_calib": prep["n_calib"],
        "n_eval": prep["n_eval"],
        "n_channels": len(prep["channels"]),
        "n_channels_total": prep["n_channels_total"],
        "channels": prep["channels"],
        "warmup_contamination": prep["warmup_contamination"],
        "eval_contamination": float(y.mean()),
        "n_events": len(events),
        "event_len_median": float(np.median(lens)),
        "event_len_max": int(max(lens)),
        "event_len_iqr": [float(np.quantile(lens, 0.25)), float(np.quantile(lens, 0.75))],
        "normal_q50_ratio": float(q50_e / max(q50_c, 1e-9)),
        "normal_q99_ratio": float(q99_e / max(q99_c, 1e-9)),
        "block_len": GECCO_BLOCK_LEN,
        "by_target": {},
        "block_sensitivity": {},
    }

    for target in GECCO_TARGETS:
        ev = eval_stream_all_arms(fit_s, calib, scores, y, events, target)
        contrasts = {}
        pairs = [
            ("rq_vs_oracle_at_rq", "rolling_quantile", "oracle_at_rolling_quantile"),
            ("guarded_vs_oracle_at_guarded", "guarded", "oracle_at_guarded"),
            ("guarded_c025_vs_oracle_at_guarded_c025", "guarded_c025", "oracle_at_guarded_c025"),
            ("dspot_vs_oracle_at_dspot", "dspot", "oracle_at_dspot"),
            ("clean_vs_oracle_at_clean", "clean_window", "oracle_at_clean_window"),
            ("rq_vs_oracle", "rolling_quantile", "oracle"),
            ("dspot_vs_oracle", "dspot", "oracle"),
            ("rq_vs_dspot", "rolling_quantile", "dspot"),
            ("guarded_vs_rq", "guarded", "rolling_quantile"),
            ("clean_vs_rq", "clean_window", "rolling_quantile"),
        ]
        for cname, a, b in pairs:
            contrasts[cname] = {
                "event_recall": mcnemar_exact(ev["hits"][a], ev["hits"][b]),
                "pointwise_recall": block_bootstrap_paired(
                    y, ev["preds"][a], ev["preds"][b], "recall", block=GECCO_BLOCK_LEN),
                "pointwise_f1": block_bootstrap_paired(
                    y, ev["preds"][a], ev["preds"][b], "f1", block=GECCO_BLOCK_LEN),
            }
        out["by_target"][str(target)] = {
            "calib": {k: {"param": v["param"], "calib_fpr": v["calib_fpr"],
                          "converged": v["converged"]}
                      for k, v in ev["calib"].items()},
            "metrics": ev["metrics"],
            "contrasts": contrasts,
        }
        if target in (0.01, 0.02):
            sens = {}
            for blk in GECCO_BLOCK_SENSITIVITY:
                sens[str(blk)] = {
                    cname: block_bootstrap_paired(
                        y, ev["preds"][a], ev["preds"][b], "recall", block=blk)
                    for cname, a, b in (
                        ("rq_vs_oracle_at_rq", "rolling_quantile", "oracle_at_rolling_quantile"),
                        ("guarded_vs_oracle_at_guarded", "guarded", "oracle_at_guarded"),
                        ("dspot_vs_oracle_at_dspot", "dspot", "oracle_at_dspot"),
                        ("clean_vs_oracle_at_clean", "clean_window", "oracle_at_clean_window"),
                    )
                }
            out["block_sensitivity"][str(target)] = sens

    # BH-FDR across the 3 GECCO targets for each primary vs-oracle arm contrast
    for cname in ("rq_vs_oracle_at_rq", "guarded_vs_oracle_at_guarded",
                  "guarded_c025_vs_oracle_at_guarded_c025",
                  "dspot_vs_oracle_at_dspot", "clean_vs_oracle_at_clean"):
        pvs = [out["by_target"][str(t)]["contrasts"][cname]["event_recall"]["p_value"]
               for t in GECCO_TARGETS]
        for t, ok in zip(GECCO_TARGETS, bh_fdr(pvs)):
            out["by_target"][str(t)]["contrasts"][cname]["event_recall"]["bh_significant"] = bool(ok)

    return out


def _smd_worker(args) -> dict:
    root, machine, target = args
    prep = prepare_smd_machine(root, machine)
    ev = eval_stream_all_arms(
        prep["fit_scores"], prep["calib_scores"], prep["eval_scores"],
        prep["y_eval"], prep["events"], target,
    )
    y = prep["y_eval"]
    q50_c, q99_c = np.quantile(prep["calib_scores"], [0.50, 0.99])
    q50_e, q99_e = np.quantile(prep["eval_scores"][y == 0], [0.50, 0.99])
    lens = [e["length"] for e in prep["events"]]
    return {
        "machine": machine,
        "drift_stratum": prep["drift_stratum"],
        "unlabeled_static99_alarm": prep["unlabeled_static99_alarm"],
        "unlabeled_q99_ratio": prep["unlabeled_q99_ratio"],
        "normal_q50_ratio": float(q50_e / max(q50_c, 1e-9)),
        "normal_q99_ratio": float(q99_e / max(q99_c, 1e-9)),
        "n_fit": prep["n_fit"],
        "n_calib": prep["n_calib"],
        "n_eval": prep["n_eval"],
        "n_channels": len(prep["channels"]),
        "n_events": len(prep["events"]),
        "contamination": float(y.mean()),
        "event_len_median": float(np.median(lens)) if lens else 0.0,
        "calib": {k: {"param": v["param"], "calib_fpr": v["calib_fpr"],
                      "converged": v["converged"]}
                  for k, v in ev["calib"].items()},
        "metrics": ev["metrics"],
        "hits": ev["hits"],
    }


def paired_machine_stats(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    """Paired bootstrap CI + paired t-test p-value across machines."""
    res = paired_bootstrap(a, b, seed=seed)
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) > 1 and np.std(d, ddof=1) > 0:
        t_res = stats.ttest_1samp(d, 0.0)
        p = float(t_res.pvalue)
        se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
        tcrit = float(stats.t.ppf(0.975, df=len(d) - 1))
        t_lo = float(np.mean(d) - tcrit * se)
        t_hi = float(np.mean(d) + tcrit * se)
    else:
        p = 1.0
        t_lo = float(res["diff"])
        t_hi = float(res["diff"])
    res["p_value"] = p
    res["t_ci_lo"] = t_lo
    res["t_ci_hi"] = t_hi
    res["significant_ci"] = bool(res["lo"] > 0 or res["hi"] < 0)
    res["significant_t"] = bool(p < 0.05)
    return res


def summarize_smd_group(rows: List[dict], target: float) -> dict:
    """Aggregate per-machine metrics, budget CV, calibration convergence, and paired contrasts."""
    n = len(rows)
    arms = ("fixed", "oracle", "rolling_quantile", "guarded", "guarded_c025", "dspot", "clean_window")

    # Budget controllability across independent streams
    controllability = {}
    for arm in ("fixed", "rolling_quantile", "guarded", "guarded_c025", "dspot", "clean_window"):
        ratios = np.array([r["metrics"][arm]["fpr_ratio"] for r in rows], dtype=float)
        mean_r = float(ratios.mean())
        sd_r = float(ratios.std(ddof=1)) if n > 1 else 0.0
        entry = {
            "n_streams": n,
            "fpr_ratio_mean": mean_r,
            "fpr_ratio_median": float(np.median(ratios)),
            "fpr_ratio_sd": sd_r,
            "fpr_ratio_cv": float(sd_r / mean_r) if mean_r > 0 else float("nan"),
            "fpr_ratio_iqr": [float(np.quantile(ratios, 0.25)),
                              float(np.quantile(ratios, 0.75))],
            "n_in_09_11": int(((ratios >= 0.9) & (ratios <= 1.1)).sum()),
            "n_in_05_15": int(((ratios >= 0.5) & (ratios <= 1.5)).sum()),
        }
        if arm in ("rolling_quantile", "guarded", "guarded_c025", "dspot"):
            entry["n_calib_converged"] = int(sum(1 for r in rows if r["calib"][arm]["converged"]))
        controllability[arm] = entry

    # Mean metrics across streams
    means = {}
    for arm in arms:
        means[arm] = {
            k: float(np.mean([r["metrics"][arm][k] for r in rows]))
            for k in ("fpr", "fpr_ratio", "recall", "f1", "recall_event")
        }

    # Paired contrasts across streams (unit = machine) + pooled event McNemar
    pairs = [
        ("rq_vs_oracle_at_rq", "rolling_quantile", "oracle_at_rolling_quantile"),
        ("guarded_vs_oracle_at_guarded", "guarded", "oracle_at_guarded"),
        ("guarded_c025_vs_oracle_at_guarded_c025", "guarded_c025", "oracle_at_guarded_c025"),
        ("dspot_vs_oracle_at_dspot", "dspot", "oracle_at_dspot"),
        ("clean_vs_oracle_at_clean", "clean_window", "oracle_at_clean_window"),
        ("rq_vs_dspot", "rolling_quantile", "dspot"),
        ("guarded_vs_rq", "guarded", "rolling_quantile"),
        ("clean_vs_rq", "clean_window", "rolling_quantile"),
    ]
    contrasts = {}
    for cname, a, b in pairs:
        rec_ev_a = np.array([r["metrics"][a]["recall_event"] for r in rows])
        rec_ev_b = np.array([r["metrics"][b]["recall_event"] for r in rows])
        rec_pw_a = np.array([r["metrics"][a]["recall"] for r in rows])
        rec_pw_b = np.array([r["metrics"][b]["recall"] for r in rows])
        f1_a = np.array([r["metrics"][a]["f1"] for r in rows])
        f1_b = np.array([r["metrics"][b]["f1"] for r in rows])

        pooled_a = [h for r in rows for h in r["hits"][a]]
        pooled_b = [h for r in rows for h in r["hits"][b]]

        contrasts[cname] = {
            "per_machine_event_recall": paired_machine_stats(rec_ev_a, rec_ev_b, seed=11),
            "per_machine_pointwise_recall": paired_machine_stats(rec_pw_a, rec_pw_b, seed=13),
            "per_machine_f1": paired_machine_stats(f1_a, f1_b, seed=17),
            "pooled_events": mcnemar_exact(pooled_a, pooled_b),
            "wins_event_recall": int((rec_ev_a > rec_ev_b + 1e-12).sum()),
            "losses_event_recall": int((rec_ev_a < rec_ev_b - 1e-12).sum()),
            "ties_event_recall": int((np.abs(rec_ev_a - rec_ev_b) <= 1e-12).sum()),
        }

    return {
        "n_machines": n,
        "n_events": int(sum(r["n_events"] for r in rows)),
        "controllability": controllability,
        "means": means,
        "contrasts": contrasts,
    }


def main() -> None:
    console_utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--gecco-root", default=str(DATA_REAL / "gecco2018"))
    ap.add_argument("--smd-root", default=str(DATA_REAL / "smd"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    ensure_dirs()
    gecco_root = Path(args.gecco_root)
    smd_root = Path(args.smd_root)
    t0 = time.perf_counter()

    print("E18 — Confirmatory validation on real-world drifting telemetry\n")

    # ── Part 1: GECCO 2018 ───────────────────────────────────────────────────
    print("1. GECCO 2018 (physical water sensors, 1 min, 43 events, q-only primary)")
    gecco_q = run_gecco18(gecco_root, scorer_kind="q_only")
    print(f"   channels: {gecco_q['n_channels']}/{gecco_q['n_channels_total']}, "
          f"normal Q50={gecco_q['normal_q50_ratio']:.2f}×, "
          f"Q99={gecco_q['normal_q99_ratio']:.2f}×, "
          f"med_len={gecco_q['event_len_median']:.0f} min")
    for t in GECCO_TARGETS:
        bt = gecco_q["by_target"][str(t)]
        print(f"\n   [GECCO 2018 q-only | target FPR = {t}]")
        for arm in ("fixed", "oracle", "rolling_quantile", "guarded", "dspot", "clean_window"):
            m = bt["metrics"][arm]
            print(f"     {arm:17s} FPR={m['fpr_ratio']:6.2f}× ({m['fpr']:.4f})  "
                  f"evRec={m['recall_event']:.3f}  pwRec={m['recall']:.3f}  F1={m['f1']:.3f}")
        for cname in ("rq_vs_oracle_at_rq", "guarded_vs_oracle_at_guarded",
                      "dspot_vs_oracle_at_dspot", "clean_vs_oracle_at_clean", "rq_vs_dspot"):
            c = bt["contrasts"][cname]
            ev, pw = c["event_recall"], c["pointwise_recall"]
            print(f"     {cname:29s} Δev={ev['delta']:+.3f} [{ev['lo']:+.3f};{ev['hi']:+.3f}] "
                  f"(p={ev['p_value']:.3f}, {ev['only_a']}/{ev['only_b']}) | "
                  f"Δpw={pw['delta']:+.3f} [{pw['lo']:+.3f};{pw['hi']:+.3f}]")

    print("\n1b. GECCO 2018 secondary robustness check (r+q, no harmonics)")
    gecco_rq = run_gecco18(gecco_root, scorer_kind="r_plus_q")
    bt1 = gecco_rq["by_target"]["0.01"]
    for arm in ("fixed", "oracle", "rolling_quantile", "guarded", "dspot", "clean_window"):
        m = bt1["metrics"][arm]
        print(f"     {arm:17s} FPR={m['fpr_ratio']:6.2f}×  evRec={m['recall_event']:.3f}  "
              f"pwRec={m['recall']:.3f}  F1={m['f1']:.3f}")
    for cname in ("rq_vs_oracle_at_rq", "guarded_vs_oracle_at_guarded", "dspot_vs_oracle_at_dspot"):
        c = bt1["contrasts"][cname]
        ev, pw = c["event_recall"], c["pointwise_recall"]
        print(f"     {cname:29s} Δev={ev['delta']:+.3f} (p={ev['p_value']:.3f}) | "
              f"Δpw={pw['delta']:+.3f} [{pw['lo']:+.3f};{pw['hi']:+.3f}]")

    # ── Part 2: SMD (28 machines) ────────────────────────────────────────────
    machines = list_smd_machines(smd_root)
    print(f"\n2. SMD ({len(machines)} independent servers, target FPR = {SMD_TARGET}, workers={args.workers})")
    tasks = [(smd_root, m, SMD_TARGET) for m in machines]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            smd_rows = list(ex.map(_smd_worker, tasks))
    else:
        smd_rows = [_smd_worker(tk) for tk in tasks]

    smd_all = summarize_smd_group(smd_rows, SMD_TARGET)
    by_stratum = {}
    for st in ("low_drift", "mid_drift", "high_drift"):
        sub = [r for r in smd_rows if r["drift_stratum"] == st]
        by_stratum[st] = summarize_smd_group(sub, SMD_TARGET)

    # BH-FDR across the 3 drift strata for all primary vs-oracle contrasts (event + pointwise)
    for cname in ("rq_vs_oracle_at_rq", "guarded_vs_oracle_at_guarded",
                  "guarded_c025_vs_oracle_at_guarded_c025",
                  "dspot_vs_oracle_at_dspot", "clean_vs_oracle_at_clean"):
        for mkey in ("per_machine_event_recall", "per_machine_pointwise_recall"):
            pvs = [by_stratum[st]["contrasts"][cname][mkey]["p_value"]
                   for st in ("low_drift", "mid_drift", "high_drift")]
            for st, passed_bh in zip(("low_drift", "mid_drift", "high_drift"), bh_fdr(pvs)):
                by_stratum[st]["contrasts"][cname][mkey]["bh_significant"] = bool(passed_bh)

    # Continuous label-blind drift correlation across all 28 SMD hosts (Spearman rho)
    drift_x = np.array([r["unlabeled_static99_alarm"] for r in smd_rows], dtype=float)
    continuous_drift = {}
    for arm in ("rolling_quantile", "guarded", "guarded_c025", "dspot", "clean_window"):
        d_ev = np.array([r["metrics"][arm]["recall_event"]
                         - r["metrics"][f"oracle_at_{arm}"]["recall_event"] for r in smd_rows])
        d_pw = np.array([r["metrics"][arm]["recall"]
                         - r["metrics"][f"oracle_at_{arm}"]["recall"] for r in smd_rows])
        r_ev = stats.spearmanr(drift_x, d_ev)
        r_pw = stats.spearmanr(drift_x, d_pw)
        continuous_drift[arm] = {
            "spearman_ev_rho": float(r_ev.statistic),
            "spearman_ev_p": float(r_ev.pvalue),
            "spearman_pw_rho": float(r_pw.statistic),
            "spearman_pw_p": float(r_pw.pvalue),
        }

    # Converged-only DSPOT budget check (disentangling calibration non-convergence from lock-out)
    dspot_conv_rows = [r for r in smd_rows if r["calib"]["dspot"]["converged"]]
    dspot_conv_summary = summarize_smd_group(dspot_conv_rows, SMD_TARGET)["controllability"]["dspot"] if dspot_conv_rows else {}

    print("\n   [SMD Budget controllability (all 28 hosts, target = 0.01)]")
    for arm in ("fixed", "rolling_quantile", "guarded", "guarded_c025", "dspot", "clean_window"):
        c = smd_all["controllability"][arm]
        conv = f"  calib_ok={c['n_calib_converged']:2d}/28" if "n_calib_converged" in c else ""
        print(f"     {arm:17s} mean={c['fpr_ratio_mean']:5.2f}×  med={c['fpr_ratio_median']:5.2f}×  "
              f"CV={c['fpr_ratio_cv']*100:5.1f}%  in[0.9,1.1]={c['n_in_09_11']:2d}/28  "
              f"in[0.5,1.5]={c['n_in_05_15']:2d}/28{conv}")
    print(f"     DSPOT converged-only ({len(dspot_conv_rows)}/28): "
          f"mean={dspot_conv_summary.get('fpr_ratio_mean', float('nan')):.2f}×  "
          f"CV={dspot_conv_summary.get('fpr_ratio_cv', float('nan'))*100:.1f}%")

    print("\n   [SMD Detection quality by drift stratum (vs exact per-stream oracle(FPR))]")
    for st in ("low_drift", "mid_drift", "high_drift"):
        g = by_stratum[st]
        print(f"\n   --- {st} (n={g['n_machines']} hosts, {g['n_events']} events; "
              f"fixed FPR={g['controllability']['fixed']['fpr_ratio_mean']:.1f}×) ---")
        for cname in ("rq_vs_oracle_at_rq", "guarded_vs_oracle_at_guarded",
                      "guarded_c025_vs_oracle_at_guarded_c025",
                      "dspot_vs_oracle_at_dspot", "clean_vs_oracle_at_clean", "rq_vs_dspot"):
            c = g["contrasts"][cname]
            em = c["per_machine_event_recall"]
            pm = c["per_machine_pointwise_recall"]
            pe = c["pooled_events"]
            print(f"     {cname:36s} Δev={em['diff']:+.3f} (p_t={em['p_value']:.3f}, "
                  f"W/L/T={c['wins_event_recall']}/{c['losses_event_recall']}/{c['ties_event_recall']}) | "
                  f"pooled p={pe['p_value']:.4f} | "
                  f"Δpw={pm['diff']:+.3f} (p_t={pm['p_value']:.3f})")

    # Strip per-event hit lists from JSON to keep file compact (all summary stats kept)
    smd_rows_clean = [{k: v for k, v in r.items() if k != "hits"} for r in smd_rows]
    smd_payload = {
        "target_fpr": SMD_TARGET,
        "n_machines": len(smd_rows),
        "all": smd_all,
        "by_stratum": by_stratum,
        "continuous_drift_spearman": continuous_drift,
        "dspot_converged_only_controllability": dspot_conv_summary,
        "per_machine": smd_rows_clean,
    }

    payload = {
        "meta": environment_meta(),
        "protocol": {
            "primary_scorer": "FrozenScorer (analytical redundancy q-only, MIN_MAD_TO_SD=0.05)",
            "window": WINDOW_ADAPTIVE,
            "guard_c": GUARD_C_DEFAULT,
            "dspot_depth": DSPOT_DEPTH,
            "spot_level": SPOT_LEVEL,
            "spot_refit_every": SPOT_REFIT_EVERY,
            "gecco18_split": {"fit": GECCO18_FIT, "calib": GECCO18_CALIB, "targets": list(GECCO_TARGETS)},
            "smd_split": {"fit_frac": SMD_FIT_FRAC, "target": SMD_TARGET,
                          "drift_low_max": DRIFT_LOW_MAX, "drift_mid_max": DRIFT_MID_MAX},
        },
        "gecco2018_q_only": gecco_q,
        "gecco2018_r_plus_q_secondary": gecco_rq,
        "smd": smd_payload,
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }

    out_json = OUTPUTS / "38_real_drift_validation.json"
    write_json(out_json, payload)
    print(f"\nwritten: {out_json}")
    print(f"done in {payload['wall_seconds']}s")


if __name__ == "__main__":
    main()
