# -*- coding: utf-8 -*-
"""E17 — checks on the INTERPRETATION of E8, E9, E12 and E15 (fourth review).

Why this block exists
---------------------
The fourth independent review found that several readings in the canon rest on
comparisons that are not budget-matched, or on indirect evidence:

  C1  E8 and E9 compare the rolling quantile with `oracle_fixed` at a NOMINAL
      budget. `oracle_fixed` hits an alarm rate, not an FPR, and on these
      contaminated streams the rolling quantile runs at 1.2–2.8× its FPR. The
      g = 0 conclusion was withdrawn on exactly that ground; the g >= 3
      "robust to budget and window" conclusions must be verified similarly.
  S1  E12 matches at the MEAN level: at g = 0 the rolling quantile runs at
      0.90–0.96× the target while the oracle is exact, so part of the measured
      "cost of adaptation" may be budget.
  S2  The claim that the long-anomaly failure is window contamination leaned
      on DSPOT, which differs from the rolling quantile in more than what enters
      its estimates. The direct test is a window that admits only normal points.
  C2  The "compromise in c" was read off an event-recall selection statistic on
      four seeds. The direct check is pointwise recall on the reporting seeds
      for every c of the pre-registered grid.

Blocks
------
  A  seed-matched oracle. On every stream the label-using constant threshold is
     set to the rolling quantile's REALISED FPR on that very stream, so both
     rules make the same number of false alarms. Applied to
       E12  rolling quantile with E12's frozen, calibrated γ;
       E8   rolling quantile at the nominal γ ∈ {0.005, 0.01, 0.02};
       E9   rolling quantile at γ = 0.01 and window W ∈ {720, 1440, 2880, 5760}.
  B  clean window on the E12 cells: the rolling quantile whose window admits
     only NORMAL points (it reads labels — a diagnostic, not a method). Its γ is
     calibrated per (scorer, g, target) on 9000–9005 exactly as E12 calibrates,
     then frozen and evaluated on the reporting seeds against E12's oracle.
  C  E15 regimes (length ×1/×5 × amplitude ×1/×2, zscore_ewma, target 0.01):
     the clean window (calibrated as in B) and the guard at EVERY c of E15's
     pre-registered grid with E15's frozen parameters.

Reproduction first: A's standard-oracle comparison must equal E12's saved
differences, the rolling quantile of E8/E9 must equal their parquet rows, and
C's plain and c* arms must equal the per-seed values E15 saved. Otherwise
nothing is written.

BH-FDR families: one per block × metric (and, in C, per arm type).

Writes outputs/37_interpretation_checks.json.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import stats

from iotcps.config import BOOTSTRAP_REPLICATES, REPORT_SEEDS, Scenario, TUNING_SEEDS, \
    WINDOW_ADAPTIVE
from iotcps.detectors import make_rule
from iotcps.experiment import environment_meta, oracle_fpr_threshold, score_once
from iotcps.metrics import bh_fdr, evaluate, paired_bootstrap
from iotcps.paths import OUTPUTS, RAW, console_utf8, write_json

console_utf8()
_HERE = Path(__file__).resolve().parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, _HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SCORERS = ("zscore_ewma", "hybrid", "ocsvm", "iforest")
DRIFTS = (0.0, 3.0, 6.0)
TARGETS = (0.005, 0.01, 0.02)          # E12
GAMMAS = (0.005, 0.01, 0.02)           # E8
WINDOWS = (720, 1440, 2880, 5760)      # E9
E9_GAMMA = 0.01
CALIB_SEEDS = TUNING_SEEDS[:6]
TOL_LO, TOL_HI = 0.9, 1.1
REGIMES = (("34_long_anomalies.json", 1.0, 1.0), ("34_long_anomalies.json", 5.0, 1.0),
           ("34_long_anomalies_strong.json", 1.0, 2.0),
           ("34_long_anomalies_strong.json", 5.0, 2.0))
C_GRID = (0.05, 0.1, 0.25)


# ── thresholds on cached scores ──────────────────────────────────────────────
def _rq(sc, scorer, gamma, window=WINDOW_ADAPTIVE):
    return (make_rule("adaptive", gamma=gamma, window=window)
            .fit(sc["warm_scores"][scorer]).apply(sc["scores"][scorer]))


def _clean(sc, scorer, gamma):
    """Rolling quantile whose window admits only normal points (labels)."""
    e16 = _load("e16", "22_hai_window_guard.py")
    return e16.windowed(sc["scores"][scorer], sc["warm_scores"][scorer], gamma,
                        "clean", sc["y"])


def _oracle_at(sc, scorer, fpr):
    s = sc["scores"][scorer]
    return np.full(s.shape[0], float(np.quantile(s[sc["y"] == 0], 1.0 - fpr)))


def _fpr(sc, scorer, tau):
    s, y = sc["scores"][scorer], sc["y"]
    return float((s[y == 0] > tau[y == 0]).mean())


def _m(sc, scorer, tau):
    s = sc["scores"][scorer]
    m = evaluate(sc["y"], s, (s > tau).astype(np.int8), sc["events"], offset=sc["n_warm"])
    return m["recall_event"], m["recall"], _fpr(sc, scorer, tau)


def _calibrate(fn, cache, target, steps=5):
    """E12's proportional search, verbatim."""
    param, hist = target, []
    for _ in range(steps + 1):
        got = float(np.mean([fn(sc, param) for sc in cache]))
        hist.append({"param": float(param), "fpr": got})
        if not np.isfinite(got) or got <= 0:
            break
        if abs(got - target) < 0.03 * target:
            break
        param = float(np.clip(param * (target / got), target / 200.0, target * 20.0))
    best = min(hist, key=lambda h: abs(h["fpr"] - target))
    return {"param": best["param"], "calib_fpr": best["fpr"], "history": hist}


# ── workers ──────────────────────────────────────────────────────────────────
def calib_clean_e12(args):
    """Phase 1: clean-window γ per (scorer, g, target) on 9000–9005."""
    g, scorer = args
    cache = [score_once(Scenario(drift_magnitude=g, contamination=0.02), s, [scorer])
             for s in CALIB_SEEDS]
    out = {}
    for t in TARGETS:
        out[f"{scorer}|{g}|{t}"] = _calibrate(
            lambda sc, p: _fpr(sc, scorer, _clean(sc, scorer, p)), cache, t)
    return out


def e12_stream(args):
    """Phase 2: one reporting stream, blocks A (E12, E8, E9) and B."""
    g, seed, rq_params, clean_params = args
    sc = score_once(Scenario(drift_magnitude=g, contamination=0.02), seed, list(SCORERS))
    rows = []
    for scorer in SCORERS:
        for t in TARGETS:
            key = f"{scorer}|{g}|{t}"
            tau = _rq(sc, scorer, rq_params[key])
            ev, pw, f = _m(sc, scorer, tau)
            oev, opw, of = _m(sc, scorer, oracle_fpr_threshold(sc, scorer, t))
            sev, spw, sf = _m(sc, scorer, _oracle_at(sc, scorer, f))
            cev, cpw, cf = _m(sc, scorer, _clean(sc, scorer, clean_params[key]["param"]))
            rows.append({"block": "e12", "scorer": scorer, "drift": g, "key": t,
                         "seed": seed, "rq_ev": ev, "rq_pw": pw, "rq_fpr": f,
                         "orc_ev": oev, "orc_pw": opw, "orc_fpr": of,
                         "sm_ev": sev, "sm_pw": spw, "sm_fpr": sf,
                         "clean_ev": cev, "clean_pw": cpw, "clean_fpr": cf})
        for gm in GAMMAS:
            ev, pw, f = _m(sc, scorer, _rq(sc, scorer, gm))
            sev, spw, sf = _m(sc, scorer, _oracle_at(sc, scorer, f))
            rows.append({"block": "e8", "scorer": scorer, "drift": g, "key": gm,
                         "seed": seed, "rq_ev": ev, "rq_pw": pw, "rq_fpr": f,
                         "sm_ev": sev, "sm_pw": spw, "sm_fpr": sf})
        for w in WINDOWS:
            ev, pw, f = _m(sc, scorer, _rq(sc, scorer, E9_GAMMA, window=w))
            sev, spw, sf = _m(sc, scorer, _oracle_at(sc, scorer, f))
            rows.append({"block": "e9", "scorer": scorer, "drift": g, "key": w,
                         "seed": seed, "rq_ev": ev, "rq_pw": pw, "rq_fpr": f,
                         "sm_ev": sev, "sm_pw": spw, "sm_fpr": sf})
    return rows


def e15_cell(args):
    """Block C: one E15 regime × g, calibration and reporting seeds."""
    src, ls, amp, g, n = args
    e15 = _load("e15", "20_long_anomalies.py")
    P = json.loads((OUTPUTS / src).read_text(encoding="utf-8"))["params"][f"{ls}|{g}"]
    scen = Scenario(drift_magnitude=g, contamination=0.02, length_scale=ls, amp_scale=amp)
    S = e15.SCORER
    cache = [score_once(scen, s, [S]) for s in CALIB_SEEDS]
    cal = _calibrate(lambda sc, p: _fpr(sc, S, _clean(sc, S, p)), cache, e15.TARGET)
    rows = []
    for seed in REPORT_SEEDS[:n]:
        sc = score_once(scen, seed, [S])
        r = {"source": src, "length_scale": ls, "amp_scale": amp, "drift": g, "seed": seed}
        taus = {"oracle": e15._tau(sc, "oracle", None),
                "rq": e15._tau(sc, "rq", P["rq"]["param"]),
                "clean": _clean(sc, S, cal["param"])}
        for c in C_GRID:
            taus[f"guard{c}"] = e15._tau(sc, "rq_guarded", P[f"rq_guarded|{c}"]["param"], c)
        for arm, tau in taus.items():
            ev, pw, f = _m(sc, S, tau)
            r[f"{arm}_ev"], r[f"{arm}_pw"], r[f"{arm}_fpr"] = ev, pw, f
        ev, pw, f = _m(sc, S, _oracle_at(sc, S, r["rq_fpr"]))
        r["sm_ev"], r["sm_pw"], r["sm_fpr"] = ev, pw, f
        rows.append(r)
    return {"cell": [src, ls, amp, g], "clean_calibration": cal, "rows": rows}


# ── statistics ───────────────────────────────────────────────────────────────
def _compare(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    bs = paired_bootstrap(a, b, n_boot=BOOTSTRAP_REPLICATES)
    d = a - b
    sd = d.std(ddof=1)
    t = abs(d.mean()) / (sd / np.sqrt(len(d))) if sd > 0 else 0.0
    return {"diff": bs["diff"], "lo": bs["lo"], "hi": bs["hi"],
            "p_paired_t": float(2 * stats.t.sf(t, df=len(d) - 1))}


def _family(rows):
    for r, f in zip(rows, bh_fdr([r["p_paired_t"] for r in rows])):
        r["significant_fdr"] = bool(f)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(REPORT_SEEDS))
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    t0 = time.perf_counter()
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    e12 = pd.read_parquet(RAW / "e12_matched_fpr.parquet")
    rq_params = {f"{r.scorer}|{r.drift_magnitude}|{r.target_fpr}": float(r.param)
                 for r in e12[e12.rule == "rolling_quantile"].drop_duplicates(
                     ["scorer", "drift_magnitude", "target_fpr"]).itertuples()}
    print(f"E17 — interpretation checks ({workers} workers)\n")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        fut_c = [pool.submit(e15_cell, (src, ls, amp, g, args.seeds))
                 for src, ls, amp in REGIMES for g in DRIFTS]
        clean_params = {}
        for part in pool.map(calib_clean_e12, [(g, s) for g in DRIFTS for s in SCORERS]):
            clean_params.update(part)
        print(f"   clean-window calibration (E12): {(time.perf_counter() - t0) / 60:.1f} min")
        rows = []
        for res in pool.map(e12_stream, [(g, s, rq_params, clean_params) for g in DRIFTS
                                         for s in REPORT_SEEDS[:args.seeds]]):
            rows.extend(res)
        print(f"   blocks A and B: {(time.perf_counter() - t0) / 60:.1f} min")
        cells_c = [f.result() for f in fut_c]
    print(f"   block C: {(time.perf_counter() - t0) / 60:.1f} min\n")
    df = pd.DataFrame(rows)

    # ── reproduction checks ──────────────────────────────────────────────────
    bad = []
    if args.seeds == len(REPORT_SEEDS):
        ref = json.loads((OUTPUTS / "19_matched_fpr.json").read_text(encoding="utf-8"))
        for r in ref["rq_vs_oracle"]:
            d = df[(df.block == "e12") & (df.scorer == r["scorer"])
                   & (df.drift == r["drift_magnitude"]) & (df.key == r["target_fpr"])]
            got = float((d.rq_ev - d.orc_ev).mean())
            if abs(got - r["diff"]) > 1e-12:
                bad.append(f"E12 {r['scorer']} g={r['drift_magnitude']} t={r['target_fpr']}: "
                           f"{r['diff']} → {got}")
    for blk, pq, keycol, rule in (("e8", "e8_budget.parquet", "gamma", "adaptive"),
                                  ("e9", "e9_window.parquet", "window", "adaptive")):
        old = pd.read_parquet(RAW / pq)
        old = old[old.rule == rule]
        new = df[df.block == blk]
        mg = new.merge(old, left_on=["scorer", "drift", "key", "seed"],
                       right_on=["scorer", "drift_magnitude", keycol, "seed"])
        if len(mg) != len(new):
            bad.append(f"{blk}: matched {len(mg)} rows of {len(new)}")
        gap = float((mg.rq_ev - mg.recall_event).abs().max()) if len(mg) else np.inf
        if gap > 1e-12:
            bad.append(f"{blk}: RQ event-wise recall differs by {gap}")
    ps = json.loads((OUTPUTS / "35_long_anomalies_pointwise.json").read_text(encoding="utf-8"))
    for cell in cells_c:
        src, ls, amp, g = cell["cell"]
        ref = next(p for p in ps["per_seed"] if p["source"] == src
                   and p["length_scale"] == ls and p["drift"] == g)
        n = len(cell["rows"])
        for arm, old in (("rq", "rq"), ("guard0.25", "rq_guarded"), ("oracle", "oracle")):
            got = np.array([r[f"{arm}_pw"] for r in cell["rows"]])
            exp = np.array(ref["per"][old]["recall"][:n])
            if np.max(np.abs(got - exp)) > 1e-12:
                bad.append(f"E15 {src} ×{ls:g} g={g:g} {arm}: differs from 35")
    if bad:
        print("FAILED TO REPRODUCE:\n   " + "\n   ".join(bad))
        sys.exit(1)
    print("   reproduction: E12 (36 cells), E8, E9, and E15 match saved artifacts within 1e-12\n")

    # ── aggregate ────────────────────────────────────────────────────────────
    res = {"meta": environment_meta(), "design": {
               "scorers": list(SCORERS), "drifts": list(DRIFTS), "targets": list(TARGETS),
               "gammas_e8": list(GAMMAS), "windows_e9": list(WINDOWS),
               "calib_seeds": list(CALIB_SEEDS),
               "report_seeds": list(REPORT_SEEDS[:args.seeds]),
               "tolerance": [TOL_LO, TOL_HI], "c_grid": list(C_GRID)},
           "clean_calibration_e12": clean_params}

    def seedmatch_block(blk):
        out = {"recall_event": [], "recall": []}
        for (scorer, g, key), d in df[df.block == blk].groupby(["scorer", "drift", "key"]):
            ratio = float(d.rq_fpr.mean()) / (key if blk == "e12" else
                                              (key if blk == "e8" else E9_GAMMA))
            for met, a, b in (("recall_event", "rq_ev", "sm_ev"), ("recall", "rq_pw", "sm_pw")):
                r = {"scorer": scorer, "drift": g, "key": key, **_compare(d[a], d[b]),
                     "rq_fpr_ratio": ratio, "rq_in_band": bool(TOL_LO <= ratio <= TOL_HI),
                     "oracle_fpr_gap": float((d.sm_fpr - d.rq_fpr).abs().max())}
                if blk == "e12":
                    r["standard"] = _compare(d[a], d["orc_ev" if a == "rq_ev" else "orc_pw"])
                out[met].append(r)
        for met in out:
            _family(out[met])
        return out

    res["seedmatch_e12"] = seedmatch_block("e12")
    res["seedmatch_e8"] = seedmatch_block("e8")
    res["seedmatch_e9"] = seedmatch_block("e9")

    clean = {"recall_event": [], "recall": []}
    for (scorer, g, key), d in df[df.block == "e12"].groupby(["scorer", "drift", "key"]):
        ratio = float(d.clean_fpr.mean()) / key
        for met, a, b in (("recall_event", "clean_ev", "orc_ev"), ("recall", "clean_pw", "orc_pw")):
            clean[met].append({"scorer": scorer, "drift": g, "key": key, **_compare(d[a], d[b]),
                               "clean_fpr_ratio": ratio,
                               "clean_in_band": bool(TOL_LO <= ratio <= TOL_HI),
                               "vs_rq": _compare(d[a], d["rq_ev" if a == "clean_ev" else "rq_pw"])})
    for met in clean:
        _family(clean[met])
    res["clean_e12"] = clean

    e15 = {"cells": [], "vs_oracle": {"recall_event": [], "recall": []}}
    for cell in cells_c:
        src, ls, amp, g = cell["cell"]
        R = cell["rows"]
        info = {"source": src, "length_scale": ls, "amp_scale": amp, "drift": g,
                "clean_calibration": cell["clean_calibration"],
                "fpr_ratio": {arm: float(np.mean([r[f"{arm}_fpr"] for r in R])) / 0.01
                              for arm in ("oracle", "rq", "clean", "sm") +
                              tuple(f"guard{c}" for c in C_GRID)}}
        e15["cells"].append(info)
        for met, sfx in (("recall_event", "ev"), ("recall", "pw")):
            for arm in ("clean",) + tuple(f"guard{c}" for c in C_GRID):
                e15["vs_oracle"][met].append({
                    "source": src, "length_scale": ls, "amp_scale": amp, "drift": g,
                    "arm": arm, **_compare([r[f"{arm}_{sfx}"] for r in R],
                                           [r[f"oracle_{sfx}"] for r in R]),
                    "fpr_ratio": info["fpr_ratio"][arm],
                    "matched": bool(TOL_LO <= info["fpr_ratio"][arm] <= TOL_HI)})
            e15["vs_oracle"][met].append({
                "source": src, "length_scale": ls, "amp_scale": amp, "drift": g,
                "arm": "rq_vs_seedmatched", **_compare([r[f"rq_{sfx}"] for r in R],
                                                        [r[f"sm_{sfx}"] for r in R]),
                "fpr_ratio": info["fpr_ratio"]["rq"], "matched": True})
    for met in e15["vs_oracle"]:
        for fam in ("clean", "guard", "rq_vs_seedmatched"):
            _family([r for r in e15["vs_oracle"][met] if r["arm"].startswith(fam)])
    res["e15"] = e15
    res["wall_seconds"] = round(time.perf_counter() - t0, 1)

    # ── print the headline tables ────────────────────────────────────────────
    def show(title, rows, keyname):
        print(title)
        for r in rows:
            mk = "*" if r["significant_fdr"] else " "
            print(f"   {r['scorer']:12} g={r['drift']:g} {keyname}={r['key']:<6g} "
                  f"Δ {r['diff']:+.3f}{mk} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
                  + (f"   (standard oracle {r['standard']['diff']:+.3f})" if "standard" in r else "")
                  + ("" if r.get("rq_in_band", True) else "   RQ out of band"))
    show("A. E12, per-stream oracle(FPR), event-wise recall",
         res["seedmatch_e12"]["recall_event"], "target")
    show("\nA. E8, per-stream oracle(FPR), event-wise recall",
         res["seedmatch_e8"]["recall_event"], "γ")
    show("\nA. E9, per-stream oracle(FPR), event-wise recall",
         res["seedmatch_e9"]["recall_event"], "W")
    print("\nB. Clean Window across E12 cells (vs E12 oracle)")
    for met in ("recall_event", "recall"):
        for r in res["clean_e12"][met]:
            mk = "*" if r["significant_fdr"] else " "
            print(f"   {met:12} {r['scorer']:12} g={r['drift']:g} target={r['key']:<6g} "
                  f"Δ {r['diff']:+.3f}{mk} [{r['lo']:+.3f}, {r['hi']:+.3f}]  "
                  f"FPR {r['clean_fpr_ratio']:.2f}×")
    print("\nC. E15 regimes (vs oracle)")
    for met in ("recall_event", "recall"):
        for r in res["e15"]["vs_oracle"][met]:
            mk = "*" if r["significant_fdr"] else " "
            print(f"   {met:12} ×{r['length_scale']:g} amp×{r['amp_scale']:g} g={r['drift']:g} "
                  f"{r['arm']:18} Δ {r['diff']:+.3f}{mk} [{r['lo']:+.3f}, {r['hi']:+.3f}]  "
                  f"FPR {r['fpr_ratio']:.2f}×")
    if args.seeds == len(REPORT_SEEDS):
        write_json(OUTPUTS / "37_interpretation_checks.json", res)
        print(f"\nwritten: {OUTPUTS / '37_interpretation_checks.json'}")
    else:
        print("\n(partial seed run — artifact not written)")


if __name__ == "__main__":
    main()
