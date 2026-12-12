# -*- coding: utf-8 -*-
"""E15 — does the central result depend on anomalies being SHORTER than the window?

Why this block exists
---------------------
An independent design review pointed out that the simulator separates time
scales: anomalies last 1–120 samples (mean ≈ 33), the rolling quantile's window
is W = 2880, and γ·W = 28.8. With events that short, a sustained anomaly can
never fill the window, so the rolling quantile tracks drift while no constant
threshold can — the central result is close to guaranteed by the setup.

On HAI the attacks are long (median 172 s against γ·W = 28.8; E16), and there
the rolling quantile falls well behind
DSPOT. A label-using diagnostic showed why: if only NORMAL points enter the
window, the rolling quantile matches DSPOT and the oracle. So the attacks get
into the window and drag the threshold up after themselves.

That leaves two questions this block answers on synthetic data, where drift and
anomaly length can be set independently:

  Q1  With anomalies long enough to contaminate the window, does the plain
      rolling quantile still beat the best constant threshold under drift?
      If not, the central claim holds only for short anomalies and must be
      scoped accordingly.

  Q2  Does a window guard — `adaptive_guarded`, which caps what enters the
      window at τ + c·(τ − median) — restore the advantage for long anomalies
      WITHOUT losing it for short ones?

Design (fixed before running)
-----------------------------
  anomaly length   length_scale ∈ {1, 5}   (measured on the reporting seeds by
                                           script 21: mean 31.8 = 1.1·γW vs
                                           154.4 = 5.4·γW; ≈ 38 vs ≈ 8 events
                                           per stream. An earlier "≈ 142" here
                                           came from a few smoke-test seeds)
  drift            g ∈ {0, 3, 6}
  scorer           zscore_ewma (the main one)
  target FPR       0.01
  rules            oracle (labels, exact FPR — the E12 control),
                   rq (plain rolling quantile), rq_guarded(c), dspot

Seeds, three DISJOINT sets:
  calibrate  tuning 9000–9005   each deployable rule's internal parameter is
                                calibrated per (rule, length_scale, g) to hit
                                the target FPR, then frozen
  select c   tuning 9006–9009   c is chosen here — see the rule below
  report     0–29               nothing is chosen on these

Rule for choosing c, stated before any result was seen:
  among c ∈ {0.05, 0.1, 0.25}, take the one with the largest mean event-recall
  difference (rq_guarded − oracle) over all six (length_scale, g) cells on the
  SELECTION seeds, among the values for which every cell's calibration lands in
  [0.9; 1.1]. HAI is NOT used to choose c: its test files were already looked at
  while exploring c, so it could no longer confirm the choice.

A cell counts as matched when realised/target FPR ∈ [0.9; 1.1]. Differences are
paired bootstrap over seeds; BH-FDR within the family of reported comparisons.

Writes outputs/34_long_anomalies.json and figures/fig17_long_anomalies.png.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import stats

from iotcps.config import (
    BOOTSTRAP_REPLICATES, DSPOT_DEPTH, REPORT_SEEDS, SPOT_LEVEL,
    SPOT_REFIT_EVERY, Scenario, TUNING_SEEDS, WINDOW_ADAPTIVE,
)
from iotcps.detectors import make_rule
from iotcps.experiment import environment_meta, oracle_fpr_threshold, score_once
from iotcps.metrics import bh_fdr, evaluate, paired_bootstrap
from iotcps.paths import OUTPUTS, console_utf8, ensure_dirs, write_json

console_utf8()
SCORER = "zscore_ewma"
TARGET = 0.01
LENGTH_SCALES = (1.0, 5.0)
DRIFTS = (0.0, 3.0, 6.0)
C_GRID = (0.05, 0.1, 0.25)
CALIB_SEEDS = TUNING_SEEDS[:6]
SELECT_SEEDS = TUNING_SEEDS[6:10]
TOL_LO, TOL_HI = 0.9, 1.1


def _rule(name, param, c=None):
    if name == "rq":
        return make_rule("adaptive", gamma=param, window=WINDOW_ADAPTIVE)
    if name == "rq_guarded":
        return make_rule("adaptive_guarded", gamma=param, window=WINDOW_ADAPTIVE, c=c)
    if name == "dspot":
        return make_rule("dspot", gamma=param, level=SPOT_LEVEL, depth=DSPOT_DEPTH,
                         refit_every=SPOT_REFIT_EVERY)
    raise ValueError(name)


def _tau(sc, name, param, c=None):
    if name == "oracle":
        return oracle_fpr_threshold(sc, SCORER, TARGET)
    return _rule(name, param, c).fit(sc["warm_scores"][SCORER]).apply(sc["scores"][SCORER])


def _fpr(sc, tau):
    s, y = sc["scores"][SCORER], sc["y"]
    return float((s[y == 0] > tau[y == 0]).mean())


def _calibrate(cache, name, c=None, steps=6):
    """Proportional search for the parameter that hits TARGET on the cache."""
    p, hist = TARGET, []
    for _ in range(steps + 1):
        got = float(np.mean([_fpr(sc, _tau(sc, name, p, c)) for sc in cache]))
        hist.append({"param": p, "fpr": got})
        if not np.isfinite(got) or got <= 0 or abs(got - TARGET) < 0.03 * TARGET:
            break
        p = float(np.clip(p * TARGET / got, TARGET / 200.0, TARGET * 20.0))
    best = min(hist, key=lambda h: abs(h["fpr"] - TARGET))
    return best["param"], best["fpr"]


def _metrics(sc, tau):
    s = sc["scores"][SCORER]
    m = evaluate(sc["y"], s, (s > tau).astype(np.int8), sc["events"], offset=sc["n_warm"])
    return {"recall_event": m["recall_event"], "recall": m["recall"],
            "f1": m["f1"], "fpr": _fpr(sc, tau)}


def run_cell(args):
    """One (length_scale, g): calibrate every rule, evaluate on selection+report."""
    ls, g, n_report, amp = args
    scen = Scenario(drift_magnitude=g, contamination=0.02, length_scale=ls,
                    amp_scale=amp)
    cal = [score_once(scen, s, [SCORER]) for s in CALIB_SEEDS]
    sel = [score_once(scen, s, [SCORER]) for s in SELECT_SEEDS]
    rep = [score_once(scen, s, [SCORER]) for s in REPORT_SEEDS[:n_report]]

    arms = [("rq", None), ("dspot", None)] + [("rq_guarded", c) for c in C_GRID]
    params = {}
    for name, c in arms:
        params[(name, c)] = _calibrate(cal, name, c)

    out = {"length_scale": ls, "amp_scale": amp, "drift": g, "params": {},
           "selection": {}, "report": {}}
    for (name, c), (p, cf) in params.items():
        key = name if c is None else f"{name}|{c}"
        out["params"][key] = {"param": p, "calib_fpr": cf}
    for split, streams in (("selection", sel), ("report", rep)):
        rows = {"oracle": [_metrics(sc, _tau(sc, "oracle", None)) for sc in streams]}
        for (name, c), (p, _) in params.items():
            key = name if c is None else f"{name}|{c}"
            rows[key] = [_metrics(sc, _tau(sc, name, p, c)) for sc in streams]
        out[split] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(REPORT_SEEDS))
    ap.add_argument("--workers", type=int, default=0)
    # E15b. Length alone does not reproduce HAI: its attacks are also STRONGER.
    # Measured as the share of anomalous samples above the best constant
    # threshold (the oracle's point-wise recall at g = 0): 0.38–0.40 for the
    # synthetic anomalies at either length, 0.54 on HAI (E14), 0.60–0.63 at
    # amplitude ×2 (all from 35_long_anomalies_pointwise.json / E14). E15b was
    # planned AFTER E15 had been seen, and reuses E15's c* so that c is not
    # re-selected after the fact.
    ap.add_argument("--length-scales", type=float, nargs="+", default=list(LENGTH_SCALES))
    ap.add_argument("--amp-scale", type=float, default=1.0)
    ap.add_argument("--c-fixed", type=float, default=None,
                    help="use this c instead of selecting it (E15b reuses E15's c*)")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()
    ensure_dirs()
    t0 = time.perf_counter()
    cells = [(ls, g, args.seeds, args.amp_scale)
             for ls in args.length_scales for g in DRIFTS]
    workers = args.workers or min(len(cells), max(1, (os.cpu_count() or 2) - 1))
    print(f"E15 — long anomalies: {len(cells)} cells, {workers} workers\n")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_cell, cells))
    print(f"   runtime: {(time.perf_counter() - t0) / 60:.1f} min")

    # ── choose c on the SELECTION seeds, by the rule fixed in the docstring ──
    print("\n1. Selecting c on selection seeds (9006-9009) — per docstring rule")
    score = {}
    for c in C_GRID:
        key = f"rq_guarded|{c}"
        ok = all(TOL_LO <= r["params"][key]["calib_fpr"] / TARGET <= TOL_HI for r in results)
        d = [np.mean([a["recall_event"] - b["recall_event"]
                      for a, b in zip(r["selection"][key], r["selection"]["oracle"])])
             for r in results]
        score[c] = {"mean_delta": float(np.mean(d)), "all_calibrated": bool(ok)}
        print(f"   c = {c:<5g} mean Δ vs oracle {np.mean(d):+.4f}   "
              f"all calibrated in band: {'yes' if ok else 'NO'}")
    eligible = [c for c in C_GRID if score[c]["all_calibrated"]] or list(C_GRID)
    c_star = max(eligible, key=lambda c: score[c]["mean_delta"])
    if args.c_fixed is not None:
        c_star = args.c_fixed
        print(f"   → c FIXED externally = {c_star:g} (selection above is reference only)")
    else:
        print(f"   → selected c* = {c_star:g}")

    # ── report on the reporting seeds ────────────────────────────────────────
    gkey = f"rq_guarded|{c_star}"
    rows, pvals = [], []
    print(f"\n2. Evaluation seeds (0-{args.seeds - 1}), event-wise recall; Δ = rule - oracle")
    print(f"   {'length':>8} {'g':>3} {'rule':16} {'FPR/tgt':>9} {'event':>8} "
          f"{'Δ':>8} {'95% CI':>18} {'matched':>8}")
    for r in results:
        orc = [m["recall_event"] for m in r["report"]["oracle"]]
        for name in ("rq", gkey, "dspot"):
            arm = r["report"][name]
            rec = [m["recall_event"] for m in arm]
            ratio = float(np.mean([m["fpr"] for m in arm])) / TARGET
            bs = paired_bootstrap(np.array(rec), np.array(orc), n_boot=BOOTSTRAP_REPLICATES)
            d = np.array(rec) - np.array(orc)
            sd = d.std(ddof=1)
            tstat = abs(d.mean()) / (sd / np.sqrt(len(d))) if sd > 0 else 0.0
            p = float(2 * stats.t.sf(tstat, df=len(d) - 1))
            pvals.append(p)
            label = "rq_guarded" if name == gkey else name
            row = {"length_scale": r["length_scale"], "drift": r["drift"], "rule": label,
                   "fpr_ratio": ratio, "matched": bool(TOL_LO <= ratio <= TOL_HI),
                   "recall_event": float(np.mean(rec)), "oracle": float(np.mean(orc)),
                   "diff": bs["diff"], "lo": bs["lo"], "hi": bs["hi"], "p_paired_t": p}
            rows.append(row)
            print(f"   {r['length_scale']:8g} {r['drift']:3g} {label:16} {ratio:9.2f} "
                  f"{row['recall_event']:8.3f} {bs['diff']:+8.3f} "
                  f"[{bs['lo']:+.3f}, {bs['hi']:+.3f}] {'yes' if row['matched'] else 'NO':>8}")
    for row, m in zip(rows, bh_fdr(pvals)):
        row["significant_fdr"] = bool(m)

    # ── the two questions ────────────────────────────────────────────────────
    def pick(ls, g, rule):
        return next((x for x in rows if x["length_scale"] == ls and x["drift"] == g
                     and x["rule"] == rule), None)
    long_ls = max(args.length_scales)
    q1 = pick(long_ls, 6.0, "rq")
    q2 = pick(long_ls, 6.0, "rq_guarded")
    short_plain, short_guard = pick(1.0, 6.0, "rq"), pick(1.0, 6.0, "rq_guarded")
    print("\n" + "=" * 70)
    print(f"Q1  long anomalies (×{long_ls:g}, amplitude ×{args.amp_scale:g}), g=6: "
          f"plain RQ vs oracle Δ = {q1['diff']:+.3f} [{q1['lo']:+.3f}, {q1['hi']:+.3f}]"
          f"  → {'gain HOLDS' if q1['lo'] > 0 else 'no gain established'}")
    print(f"Q2  long, g=6: guarded Δ = {q2['diff']:+.3f}"
          + (f"; short, g=6: guarded {short_guard['diff']:+.3f} vs plain "
             f"{short_plain['diff']:+.3f}" if short_plain else ""))
    print("=" * 70)

    res = {"meta": environment_meta(), "design": {
               "scorer": SCORER, "target_fpr": TARGET,
               "length_scales": list(args.length_scales), "amp_scale": args.amp_scale,
               "c_fixed_externally": args.c_fixed is not None,
               "drifts": list(DRIFTS), "c_grid": list(C_GRID),
               "calib_seeds": list(CALIB_SEEDS), "select_seeds": list(SELECT_SEEDS),
               "report_seeds": list(REPORT_SEEDS[:args.seeds]), "tolerance": [TOL_LO, TOL_HI]},
           "c_selection": {str(k): v for k, v in score.items()}, "c_star": c_star,
           "params": {f"{r['length_scale']}|{r['drift']}": r["params"] for r in results},
           "rows": rows,
           "q1": {"diff": q1["diff"], "lo": q1["lo"], "hi": q1["hi"],
                  "survives": bool(q1["lo"] > 0)},
           "q2": {"long_guarded": q2["diff"],
                  "short_guarded": short_guard["diff"] if short_guard else None,
                  "short_plain": short_plain["diff"] if short_plain else None},
           "wall_seconds": round(time.perf_counter() - t0, 1)}
    name = f"34_long_anomalies{args.tag}.json"
    write_json(OUTPUTS / name, res)
    print(f"\nwritten: {OUTPUTS / name}")
if __name__ == "__main__":
    main()
