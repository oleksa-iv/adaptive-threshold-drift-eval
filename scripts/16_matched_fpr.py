# -*- coding: utf-8 -*-
"""E12 — compare the rules at equal REALISED FPR, not at equal nominal γ.

Why this is necessary
---------------------
Everything reported so far compares "at the same alarm budget", but that has
meant the same NOMINAL γ. Measured, the realised loads differ:

  * the rolling quantile runs at 1.09–1.55× γ measured as ALARM RATE, but at
    0.41–1.58× (mean 0.94) measured as FPR — and FPR is the one that matters on
    a contaminated stream. Contamination (2 %) exceeds γ, so the anomalous —
    high — scores inside the window pull the (1−γ) quantile UP relative to clean
    data; the threshold ends up too high and the FPR below γ. The alarm-rate
    excess is true positives: at 2 % contamination they alone add ≈0.006;
  * DSPOT, even after per-(scorer, γ) calibration, lands between 0.40× and
    1.28× depending on the cell;
  * `oracle_fixed` targets an alarm RATE of γ, which on a contaminated stream
    is not an FPR of γ at all.

So part of every recall difference reported so far may simply be a difference
in false-alarm load. This block removes that confound: every rule is tuned
until its realised FPR sits on a common target, and only then compared.

Design
------
  scorers      zscore_ewma, hybrid, ocsvm, iforest
  drift        g ∈ {0, 3, 6}
  target FPR   {0.005, 0.01, 0.02}
  rules        oracle (exact), rolling quantile, DSPOT
  seeds        reporting 0–29; calibration on tuning seeds only

No new streams: the same (scenario, seed) streams and anomaly scores are reused.

The internal parameter of RQ (its quantile level) and of DSPOT (`q`) is
calibrated PER (method, scorer, g, target FPR) on TUNING seeds, then frozen and
applied to the reporting seeds. Calibrating per drift level uses knowledge of g,
so this is explicitly a **benchmark, not a deployment procedure**: the point is
to give each mechanism its fairest shot at one operating point, not to describe
how it would be configured in the field.

`oracle` is set directly to the exact target FPR on each evaluation stream
using the labels — non-deployable by construction, and the strongest possible
constant-threshold control.

A cell counts as matched when realised/target FPR ∈ [0.9, 1.1]. Cells that
cannot be brought inside that band are reported as a calibration limitation
rather than quietly compared.

Writes outputs/raw/e12_matched_fpr.parquet, outputs/19_matched_fpr.json,
figures/fig14_matched_fpr.png.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from iotcps.config import (
    BOOTSTRAP_REPLICATES, DSPOT_DEPTH, REPORT_SEEDS, SPOT_LEVEL,
    SPOT_REFIT_EVERY, Scenario, TUNING_SEEDS, WINDOW_ADAPTIVE,
)
from iotcps.experiment import (
    environment_meta, oracle_fpr_threshold, realised_fpr, score_once,
)
from iotcps.metrics import bh_fdr, evaluate, paired_bootstrap
from iotcps.paths import OUTPUTS, RAW, console_utf8, ensure_dirs, write_json

console_utf8()

SCORERS = ("zscore_ewma", "hybrid", "ocsvm", "iforest")
DRIFTS = (0.0, 3.0, 6.0)
TARGETS = (0.005, 0.01, 0.02)
CALIB_SEEDS = TUNING_SEEDS[:6]
TOL_LO, TOL_HI = 0.9, 1.1
PRIMARY = "zscore_ewma"


# ── calibration ──────────────────────────────────────────────────────────────
def _rq_fpr(cache, scorer, param):
    return float(np.mean([realised_fpr(sc, scorer, "adaptive", gamma=param,
                                       window=WINDOW_ADAPTIVE)
                          for sc in cache]))


def _dspot_fpr(cache, scorer, param):
    return float(np.mean([realised_fpr(sc, scorer, "dspot", gamma=param,
                                       level=SPOT_LEVEL, depth=DSPOT_DEPTH,
                                       refit_every=SPOT_REFIT_EVERY)
                          for sc in cache]))


def calibrate(fn, cache, scorer, target, steps=5):
    """Proportional search for the internal parameter hitting `target` FPR."""
    param, hist = target, []
    for _ in range(steps + 1):
        got = fn(cache, scorer, param)
        hist.append({"param": float(param), "fpr": got})
        if not np.isfinite(got) or got <= 0:
            break
        if abs(got - target) < 0.03 * target:
            break
        param = float(np.clip(param * (target / got), target / 200.0, target * 20.0))
    best = min(hist, key=lambda h: abs(h["fpr"] - target))
    return {"param": best["param"], "calib_fpr": best["fpr"], "history": hist}


def run_cell(args) -> list:
    """One (g, seed): evaluate every (scorer, target, rule) with frozen params."""
    g, seed, params = args
    sc = Scenario(drift_magnitude=g, contamination=0.02)
    scored = score_once(sc, seed, list(SCORERS))
    y, events, n_warm = scored["y"], scored["events"], scored["n_warm"]
    rows = []
    for scorer in SCORERS:
        s = scored["scores"][scorer]
        for target in TARGETS:
            key = f"{scorer}|{g}|{target}"
            specs = {
                "oracle": ("oracle", None),
                "rolling_quantile": ("adaptive", params["rq"][key]),
                "dspot": ("dspot", params["dspot"][key]),
            }
            for name, (rule, param) in specs.items():
                if rule == "oracle":
                    tau = oracle_fpr_threshold(scored, scorer, target)
                elif rule == "adaptive":
                    from iotcps.detectors import make_rule
                    tau = (make_rule("adaptive", gamma=param,
                                     window=WINDOW_ADAPTIVE)
                           .fit(scored["warm_scores"][scorer]).apply(s))
                else:
                    from iotcps.detectors import make_rule
                    tau = (make_rule("dspot", gamma=param, level=SPOT_LEVEL,
                                     depth=DSPOT_DEPTH,
                                     refit_every=SPOT_REFIT_EVERY)
                           .fit(scored["warm_scores"][scorer]).apply(s))
                pred = (s > tau).astype(np.int8)
                m = evaluate(y, s, pred, events, offset=n_warm)
                m.pop("per_type", None)
                rows.append({"rule": name, "scorer": scorer, "seed": seed,
                             "drift_magnitude": g, "target_fpr": target,
                             "param": float(param) if param is not None else np.nan,
                             **m})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(REPORT_SEEDS))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ensure_dirs()

    out_path = RAW / "e12_matched_fpr.parquet"
    meta_path = RAW / "e12_matched_fpr_meta.json"
    if out_path.exists() and not args.force:
        print(f"[E12] already completed — skipping ({out_path.name}). "
              "Use --force to overwrite.")
        df = pd.read_parquet(out_path)
        import json
        params = json.loads(meta_path.read_text(encoding="utf-8"))["params"]
    else:
        print("E12 — comparison under matched REALIZED FPR\n")
        print("1. Calibrating on tuning seeds "
              f"({CALIB_SEEDS[0]}..{CALIB_SEEDS[-1]}), per (rule, scorer, g, target)")
        t0 = time.perf_counter()
        params = {"rq": {}, "dspot": {}}
        calib_log = {}
        for g in DRIFTS:
            cache = [score_once(Scenario(drift_magnitude=g, contamination=0.02),
                                seed, list(SCORERS)) for seed in CALIB_SEEDS]
            for scorer in SCORERS:
                for target in TARGETS:
                    key = f"{scorer}|{g}|{target}"
                    r = calibrate(_rq_fpr, cache, scorer, target)
                    params["rq"][key] = r["param"]
                    d = calibrate(_dspot_fpr, cache, scorer, target)
                    params["dspot"][key] = d["param"]
                    calib_log[key] = {"rq": r, "dspot": d}
                    print(f"   {scorer:13} g={g:<4g} target={target:<6g} "
                          f"RQ γ={r['param']:.5f} (FPR {r['calib_fpr']:.4f})  "
                          f"DSPOT q={d['param']:.5f} (FPR {d['calib_fpr']:.4f})",
                          flush=True)
        print(f"   calibration: {(time.perf_counter() - t0) / 60:.1f} min")

        seeds = list(REPORT_SEEDS[:args.seeds])
        workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
        tasks = [(g, seed, params) for g in DRIFTS for seed in seeds]
        print(f"\n2. Evaluation grid: {len(tasks)} streams × "
              f"{len(SCORERS) * len(TARGETS) * 3} configs ({workers} workers)")
        rows, done, t1 = [], 0, time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(run_cell, tasks, chunksize=1):
                rows.extend(res)
                done += 1
                el = time.perf_counter() - t1
                print(f"\r   {done}/{len(tasks)}  {el/60:.1f} min  "
                      f"ETA {el/done*(len(tasks)-done)/60:.1f} min   ",
                      end="", flush=True)
        print()
        df = pd.DataFrame(rows)
        df.to_parquet(out_path, index=False)
        write_json(meta_path, {
            "meta": environment_meta(), "scorers": list(SCORERS),
            "drifts": list(DRIFTS), "targets": list(TARGETS),
            "calib_seeds": list(CALIB_SEEDS), "report_seeds": seeds,
            "params": params, "calibration": calib_log,
            "tolerance": [TOL_LO, TOL_HI], "n_rows": len(df),
            "note": "benchmark, not a deployment procedure: parameters are "
                    "calibrated per drift level on tuning seeds",
            "wall_seconds": round(time.perf_counter() - t0, 1)})
        print(f"[E12] {len(df)} rows → {out_path}")

    analyse(df)


def analyse(df: pd.DataFrame) -> None:
    res = {"scorers": list(SCORERS), "drifts": list(DRIFTS),
           "targets": list(TARGETS), "tolerance": [TOL_LO, TOL_HI],
           "matching": {}, "unmatched_cells": [],
           "rq_vs_oracle": [], "rq_vs_dspot": [], "interaction": {}}

    # ── 1. did the matching work? ───────────────────────────────────────────
    print("\n3. Verifying realized-FPR matching "
          f"(band [{TOL_LO}, {TOL_HI}]×)")
    print(f"   {'scorer':13} {'g':>4} {'target':>7} {'oracle':>8} {'RQ':>8} "
          f"{'DSPOT':>8}")
    for scorer in SCORERS:
        for g in DRIFTS:
            for t in TARGETS:
                cell, ratios = f"{scorer}|{g}|{t}", {}
                for rule in ("oracle", "rolling_quantile", "dspot"):
                    v = df[(df.scorer == scorer) & (df.drift_magnitude == g)
                           & (df.target_fpr == t) & (df.rule == rule)]["fpr"].mean()
                    ratios[rule] = float(v / t)
                res["matching"][cell] = ratios
                bad = [r for r in ("rolling_quantile", "dspot")
                       if not (TOL_LO <= ratios[r] <= TOL_HI)]
                if bad:
                    res["unmatched_cells"].append({"cell": cell, "rules": bad,
                                                   "ratios": ratios})
                if scorer == PRIMARY:
                    print(f"   {scorer:13} {g:4g} {t:7g} "
                          f"{ratios['oracle']:8.2f} "
                          f"{ratios['rolling_quantile']:8.2f} "
                          f"{ratios['dspot']:8.2f}")
    n_cells = len(res["matching"])
    n_bad = len(res["unmatched_cells"])
    res["n_cells"] = n_cells
    res["n_unmatched"] = n_bad
    print(f"\n   matched {n_cells - n_bad} of {n_cells} cells; "
          f"out-of-band {n_bad}")
    if n_bad:
        worst = sorted(res["unmatched_cells"],
                       key=lambda c: max(abs(np.log(c["ratios"][r]))
                                         for r in c["rules"]))[-5:]
        for c in worst:
            print(f"      {c['cell']:28} " +
                  " ".join(f"{r}={c['ratios'][r]:.2f}×" for r in c["rules"]))

    # ── 1b. budget controllability: dispersion across held-out streams ──────
    # The cell means above hide the operationally relevant question: can a rule
    # be HELD at a stated budget on a stream it was not calibrated on? The
    # calibration converged for both rules on the tuning seeds (0.97–1.03× in
    # all 36 cells), so anything that follows is transfer, not a failed search.
    print("\n3b. Budget controllability on evaluation streams (FPR/target across seeds)")
    print(f"   {'rule':18} {'g':>3} {'mean':>8} {'SD':>7} {'CV%':>6} "
          f"{'in band':>9}")
    ratio = df["fpr"] / df["target_fpr"]
    res["budget_control"] = {}
    for rule in ("oracle", "rolling_quantile", "dspot"):
        for g in DRIFTS:
            s = ratio[(df.rule == rule) & (df.drift_magnitude == g)]
            rec = {"mean": float(s.mean()), "sd": float(s.std()),
                   "cv": float(s.std() / s.mean()),
                   "in_band": float(((s >= TOL_LO) & (s <= TOL_HI)).mean()),
                   "min": float(s.min()), "max": float(s.max()),
                   "n": int(len(s))}
            res["budget_control"][f"{rule}|{g}"] = rec
            print(f"   {rule:18} {g:3g} {rec['mean']:8.3f} {rec['sd']:7.3f} "
                  f"{100 * rec['cv']:6.1f} {100 * rec['in_band']:8.1f}%")

    def matched(scorer, g, t):
        cell = res["matching"][f"{scorer}|{g}|{t}"]
        return all(TOL_LO <= cell[r] <= TOL_HI
                   for r in ("rolling_quantile", "dspot"))

    def matched_oracle(scorer, g, t):
        cell = res["matching"][f"{scorer}|{g}|{t}"]
        return TOL_LO <= cell["rolling_quantile"] <= TOL_HI

    # ── 2. E12.2 — the central result: RQ vs oracle at equal FPR ────────────
    print("\n4. E12.2 — rolling quantile vs oracle at EQUAL realized FPR "
          "(event-wise recall)")
    print(f"   {'scorer':13} {'g':>4} {'target':>7} {'oracle':>8} {'RQ':>8} "
          f"{'Δ':>8} {'95% CI':>20} {'matched':>8}")
    for scorer in SCORERS:
        for g in DRIFTS:
            for t in TARGETS:
                a = df[(df.scorer == scorer) & (df.drift_magnitude == g)
                       & (df.target_fpr == t)
                       & (df.rule == "rolling_quantile")].sort_values("seed")
                b = df[(df.scorer == scorer) & (df.drift_magnitude == g)
                       & (df.target_fpr == t)
                       & (df.rule == "oracle")].sort_values("seed")
                r = paired_bootstrap(a["recall_event"].values,
                                     b["recall_event"].values,
                                     n_boot=BOOTSTRAP_REPLICATES)
                r.update({"scorer": scorer, "drift_magnitude": float(g),
                          "target_fpr": float(t),
                          "mean_rq": float(a["recall_event"].mean()),
                          "mean_oracle": float(b["recall_event"].mean()),
                          "matched": bool(matched_oracle(scorer, g, t)),
                          "sign": ("gain" if r["lo"] > 0 else
                                   "cost" if r["hi"] < 0 else "neutral")})
                res["rq_vs_oracle"].append(r)
                if scorer == PRIMARY:
                    print(f"   {scorer:13} {g:4g} {t:7g} "
                          f"{r['mean_oracle']:8.3f} {r['mean_rq']:8.3f} "
                          f"{r['diff']:8.3f} [{r['lo']:7.3f}, {r['hi']:7.3f}] "
                          f"{'yes' if r['matched'] else 'NO':>8}")

    # BH-FDR on THIS family too — 36 simultaneous comparisons, and this is the
    # family that carries the central claim. Correcting only the competitor
    # family (18 cells) while leaving this one uncorrected would apply the
    # stricter standard exactly where it cuts the competitor's wins and the
    # looser one where it would cut our own count. Same procedure, both sides:
    # paired t on the seed-level differences, then BH within the family.
    ro = res["rq_vs_oracle"]
    for r in ro:
        ok = r.get("sd") and r["n"] > 1 and r["sd"] > 0
        tstat = abs(r["diff"]) / (r["sd"] / np.sqrt(r["n"])) if ok else 0.0
        r["p_paired_t"] = float(2 * stats.t.sf(tstat, df=r["n"] - 1))
    for r, m in zip(ro, bh_fdr([r["p_paired_t"] for r in ro])):
        r["significant_fdr"] = bool(m)

    def _counts(g):
        cells = [r for r in ro if r["drift_magnitude"] == g and r["matched"]]
        ben = [r for r in cells if r["significant_fdr"] and r["diff"] > 0]
        cost = [r for r in cells if r["significant_fdr"] and r["diff"] < 0]
        ben_ci = [r for r in cells if r["lo"] > 0]
        cost_ci = [r for r in cells if r["hi"] < 0]
        return cells, ben, cost, ben_ci, cost_ci

    hi, hi_pos, _, hi_pos_ci, _ = _counts(6.0)
    mid, mid_pos, _, mid_pos_ci, _ = _counts(3.0)
    lo0, _, lo_neg, _, lo_neg_ci = _counts(0.0)
    res["summary_rq_vs_oracle"] = {
        "g6_matched_cells": len(hi), "g6_benefit_cells": len(hi_pos),
        "g6_benefit_cells_ci": len(hi_pos_ci),
        "g6_mean_diff": float(np.mean([r["diff"] for r in hi])) if hi else None,
        "g3_matched_cells": len(mid), "g3_benefit_cells": len(mid_pos),
        "g3_benefit_cells_ci": len(mid_pos_ci),
        "g0_matched_cells": len(lo0), "g0_cost_cells": len(lo_neg),
        "g0_cost_cells_ci": len(lo_neg_ci),
        "survives": bool(hi and len(hi_pos) == len(hi)),
    }
    print(f"\n   AFTER BH-FDR across family of {len(ro)} cells:")
    print(f"   at g=6: gain in {len(hi_pos)} of {len(hi)} matched cells"
          + (f", mean Δ = {res['summary_rq_vs_oracle']['g6_mean_diff']:+.3f}"
             if hi else "")
          + f"   (uncorrected {len(hi_pos_ci)})")
    print(f"   at g=3: gain in {len(mid_pos)} of {len(mid)} matched cells"
          f"   (uncorrected {len(mid_pos_ci)})")
    print(f"   at g=0: loss in {len(lo_neg)} of {len(lo0)} matched cells"
          f"   (uncorrected {len(lo_neg_ci)})")
    for r in ro:
        if r["matched"] and (r["lo"] > 0 or r["hi"] < 0) and not r["significant_fdr"]:
            print(f"   dropped after BH: {r['scorer']} g={r['drift_magnitude']:.0f} "
                  f"target={r['target_fpr']:g}  Δ={r['diff']:+.4f}  "
                  f"p={r['p_paired_t']:.4f}")

    # ── 2b. head-to-head against the canonical competitor, matched cells ────
    print("\n4b. Rolling quantile vs DSPOT in jointly matched cells "
          "(event-wise recall)")
    print(f"   {'scorer':13} {'g':>4} {'target':>7} {'DSPOT':>8} {'RQ':>8} "
          f"{'Δ':>8} {'95% CI':>20}")
    for scorer in SCORERS:
        for g in DRIFTS:
            for t in TARGETS:
                if not matched(scorer, g, t):
                    continue
                a = df[(df.scorer == scorer) & (df.drift_magnitude == g)
                       & (df.target_fpr == t)
                       & (df.rule == "rolling_quantile")].sort_values("seed")
                b = df[(df.scorer == scorer) & (df.drift_magnitude == g)
                       & (df.target_fpr == t)
                       & (df.rule == "dspot")].sort_values("seed")
                r = paired_bootstrap(a["recall_event"].values,
                                     b["recall_event"].values,
                                     n_boot=BOOTSTRAP_REPLICATES)
                r.update({"scorer": scorer, "drift_magnitude": float(g),
                          "target_fpr": float(t),
                          "mean_rq": float(a["recall_event"].mean()),
                          "mean_dspot": float(b["recall_event"].mean()),
                          "sign": ("RQ better" if r["lo"] > 0 else
                                   "DSPOT better" if r["hi"] < 0 else "n.s.")})
                res["rq_vs_dspot"].append(r)
                print(f"   {scorer:13} {g:4g} {t:7g} "
                      f"{r['mean_dspot']:8.3f} {r['mean_rq']:8.3f} "
                      f"{r['diff']:8.3f} [{r['lo']:7.3f}, {r['hi']:7.3f}]  "
                      f"{r['sign']}")
    # BH-FDR across this protocol x metric family. 18 cells tested at
    # once: without the correction the head-to-head count is inflated. The
    # p-value is a paired t on the seed-level differences — with n = 30 the
    # normal approximation is anticonservative, and one cell sits close enough
    # to the BH boundary that the choice decides its verdict.
    hh = res["rq_vs_dspot"]
    for r in hh:
        ok = r.get("sd") and r["n"] > 1 and r["sd"] > 0
        tstat = abs(r["diff"]) / (r["sd"] / np.sqrt(r["n"])) if ok else 0.0
        r["p_paired_t"] = float(2 * stats.t.sf(tstat, df=r["n"] - 1))
    for r, m in zip(hh, bh_fdr([r["p_paired_t"] for r in hh])):
        r["significant_fdr"] = bool(m)
        r["sign_fdr"] = ("RQ better" if m and r["diff"] > 0 else
                         "DSPOT better" if m and r["diff"] < 0 else
                         "n.s.")
    res["summary_rq_vs_dspot"] = {
        "cells": len(hh),
        # CI-based (uncorrected) counts, kept so the effect of BH is visible
        "rq_better_ci": sum(1 for r in hh if r["lo"] > 0),
        "dspot_better_ci": sum(1 for r in hh if r["hi"] < 0),
        "tie_ci": sum(1 for r in hh if r["lo"] <= 0 <= r["hi"]),
        # canonical counts: after BH-FDR
        "rq_better": sum(1 for r in hh if r["significant_fdr"] and r["diff"] > 0),
        "dspot_better": sum(1 for r in hh if r["significant_fdr"] and r["diff"] < 0),
        "tie": sum(1 for r in hh if not r["significant_fdr"]),
        "mean_diff": float(np.mean([r["diff"] for r in hh])) if hh else None}
    s2 = res["summary_rq_vs_dspot"]
    print(f"\n   of {s2['cells']} matched cells AFTER BH-FDR: RQ better in "
          f"{s2['rq_better']}, DSPOT better in {s2['dspot_better']}, "
          f"no difference established in {s2['tie']}")
    print(f"   (uncorrected would be "
          f"{s2['rq_better_ci']} / {s2['dspot_better_ci']} / {s2['tie_ci']})")
    for r in hh:
        if (r["lo"] > 0 or r["hi"] < 0) and not r["significant_fdr"]:
            print(f"   dropped after BH: {r['scorer']} g={r['drift_magnitude']:.0f} "
                  f"γ={r['target_fpr']:g}  Δ={r['diff']:+.3f}  p={r['p_paired_t']:.4f}")

    # ── 3. E12.1 — interaction test on matched data ────────────────────────
    print("\n5. E12.1 — scorer x drift interaction test on matched data")
    deltas = []
    for scorer in SCORERS:
        for g in DRIFTS:
            for t in TARGETS:
                if not matched(scorer, g, t):
                    continue
                a = df[(df.scorer == scorer) & (df.drift_magnitude == g)
                       & (df.target_fpr == t)
                       & (df.rule == "rolling_quantile")].sort_values("seed")
                b = df[(df.scorer == scorer) & (df.drift_magnitude == g)
                       & (df.target_fpr == t)
                       & (df.rule == "dspot")].sort_values("seed")
                n = min(len(a), len(b))
                for metric in ("recall_event", "f1"):
                    for i in range(n):
                        deltas.append({
                            "scorer": scorer, "g": float(g), "target": float(t),
                            "seed": int(a["seed"].values[i]), "metric": metric,
                            "delta": float(a[metric].values[i] - b[metric].values[i])})
    dd = pd.DataFrame(deltas)
    if dd.empty:
        print("   no matched cells — test impossible")
        res["interaction"] = {"possible": False}
    else:
        for metric in ("recall_event", "f1"):
            sub = dd[dd.metric == metric].copy()
            covered = sub.groupby("scorer")["g"].nunique()
            if len(covered) < 2 or covered.min() < 2:
                print(f"   {metric}: insufficient coverage for interaction test "
                      f"({dict(covered)})")
                res["interaction"][metric] = {
                    "possible": False, "coverage": {k: int(v) for k, v in covered.items()}}
                continue
            sub["seed"] = sub["seed"].astype(str)
            full = smf.mixedlm("delta ~ C(scorer) * g", sub,
                               groups=sub["seed"]).fit(reml=False)
            red = smf.mixedlm("delta ~ C(scorer) + g", sub,
                              groups=sub["seed"]).fit(reml=False)
            lr = 2.0 * (full.llf - red.llf)
            dfree = int(full.df_modelwc - red.df_modelwc)
            p = float(stats.chi2.sf(lr, dfree)) if dfree > 0 else float("nan")
            res["interaction"][metric] = {
                "possible": True, "lr_stat": float(lr), "df": dfree,
                "p_value": p, "significant": bool(np.isfinite(p) and p < 0.05),
                "n_obs": int(len(sub)),
                "cells": int(sub.groupby(["scorer", "g", "target"]).ngroups)}
            print(f"   {metric}: LR = {lr:.1f}, df = {dfree}, p = {p:.3g} → "
                  f"{'SUPPORTED' if p < 0.05 else 'NOT supported'} "
                  f"({res['interaction'][metric]['cells']} matched cells)")

    # ── 4. paired DiD per scorer, matched cells only ───────────────────────
    print("\n6. Per-scorer DiD on matched cells "
          "(event-wise recall, Δ = RQ - DSPOT)")
    did = []
    for scorer in SCORERS:
        lo_cells = [(g, t) for g in [0.0] for t in TARGETS if matched(scorer, g, t)]
        hi_cells = [(g, t) for g in [6.0] for t in TARGETS if matched(scorer, g, t)]
        common_t = sorted({t for _, t in lo_cells} & {t for _, t in hi_cells})
        if not common_t:
            did.append({"scorer": scorer, "possible": False})
            print(f"   {scorer:13} no common matched targets — skipped")
            continue
        lo_v, hi_v = [], []
        for t in common_t:
            a0 = df[(df.scorer == scorer) & (df.drift_magnitude == 0.0)
                    & (df.target_fpr == t) & (df.rule == "rolling_quantile")].sort_values("seed")
            b0 = df[(df.scorer == scorer) & (df.drift_magnitude == 0.0)
                    & (df.target_fpr == t) & (df.rule == "dspot")].sort_values("seed")
            a6 = df[(df.scorer == scorer) & (df.drift_magnitude == 6.0)
                    & (df.target_fpr == t) & (df.rule == "rolling_quantile")].sort_values("seed")
            b6 = df[(df.scorer == scorer) & (df.drift_magnitude == 6.0)
                    & (df.target_fpr == t) & (df.rule == "dspot")].sort_values("seed")
            lo_v.append(a0["recall_event"].values - b0["recall_event"].values)
            hi_v.append(a6["recall_event"].values - b6["recall_event"].values)
        lo_v = np.mean(lo_v, axis=0)
        hi_v = np.mean(hi_v, axis=0)
        r = paired_bootstrap(hi_v, lo_v, n_boot=BOOTSTRAP_REPLICATES)
        tstat = (abs(r["diff"]) / (r["sd"] / np.sqrt(r["n"]))
                 if r.get("sd") and r["n"] > 1 and r["sd"] > 0 else 0.0)
        r.update({"scorer": scorer, "possible": True,
                  "targets_used": common_t,
                  "delta_g0": float(np.mean(lo_v)),
                  "delta_g6": float(np.mean(hi_v)),
                  "p_paired_t": float(2 * stats.t.sf(tstat, df=r["n"] - 1))})
        did.append(r)
        print(f"   {scorer:13} Δ(g=0)={r['delta_g0']:+.3f} "
              f"Δ(g=6)={r['delta_g6']:+.3f}  DiD={r['diff']:+.3f} "
              f"[{r['lo']:+.3f}, {r['hi']:+.3f}]  targets {common_t}")
    ok = [r for r in did if r.get("possible")]
    if ok:
        mask = bh_fdr([r["p_paired_t"] for r in ok])
        for r, m in zip(ok, mask):
            r["significant_fdr"] = bool(m)
    res["did"] = did

    # ── verdict ─────────────────────────────────────────────────────────────
    inter = res["interaction"].get("recall_event", {})
    print("\n" + "=" * 66)
    s1 = res["summary_rq_vs_oracle"]
    if s1["survives"]:
        print(f"E12.2: central result SURVIVES under matched FPR — "
              f"gain in {s1['g6_benefit_cells']}/{s1['g6_matched_cells']} "
              f"matched cells at g=6")
    else:
        print(f"E12.2: under matched FPR, gain remained in "
              f"{s1['g6_benefit_cells']}/{s1['g6_matched_cells']} cells — "
              "result weakened")
    if inter.get("possible"):
        print(f"E12.1: scorer x drift interaction — "
              f"{'SUPPORTED' if inter['significant'] else 'NOT supported'} "
              f"(p = {inter['p_value']:.3g})")
    else:
        print("E12.1: interaction test could not be run — too few matched cells")
    print("=" * 66)

    write_json(OUTPUTS / "19_matched_fpr.json", res)
    print(f"\nwritten: {OUTPUTS / '19_matched_fpr.json'}")
if __name__ == "__main__":
    main()
