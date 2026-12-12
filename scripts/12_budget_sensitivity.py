# -*- coding: utf-8 -*-
"""E8 — does the RQ↔DSPOT ordering survive a different alarm budget?

Everything in this project is compared at a matched alarm budget, and that
budget has so far been a single value (γ = 0.01). A ranking that only holds at
one operating point is not a finding about the methods. So the whole threshold
layer is re-run at γ ∈ {0.005, 0.01, 0.02}.

Scope: threshold layer only. Scorers are NOT refitted and no new streams are
generated — the same (scenario, seed) streams and the same anomaly scores are
reused, so every γ sees identical inputs and the only thing that changes is the
budget.

Grid: γ ∈ {0.005, 0.01, 0.02} × g ∈ {0, 3, 6} × 4 scorers × 30 report seeds,
rules {oracle_fixed, rolling quantile, DSPOT} plus `fixed` as a diagnostic
reference.

DSPOT's `q` is calibrated SEPARATELY FOR EACH (scorer, γ), on tuning seeds
9000–9003 only (`TUNING_SEEDS[:4]`), and then frozen.

Per-scorer, not just per-γ: a first pass calibrated one q per γ on
`zscore_ewma` and applied it to all four scorers. Measured afterwards, that
left DSPOT running anywhere between 0.14× and 2.38× of the nominal budget
depending on the scorer — because the scorers produce differently shaped score
distributions and SPOT's EVT extrapolation is not invariant to that. A method
allowed to spend twice the alarm budget will of course find more, so the
comparison was not matched where it mattered most.

Writes outputs/raw/e8_budget.parquet, outputs/16_budget.json,
figures/fig10_budget.png.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from iotcps.config import (
    BOOTSTRAP_REPLICATES, DSPOT_DEPTH, REPORT_SEEDS, SPOT_LEVEL,
    SPOT_REFIT_EVERY, Scenario, TUNING_SEEDS, WINDOW_ADAPTIVE,
)
from iotcps.experiment import (
    environment_meta, realised_alarm_rate, run_threshold_cell, score_once,
)
from iotcps.metrics import bh_fdr, paired_bootstrap
from iotcps.paths import OUTPUTS, RAW, console_utf8, ensure_dirs, write_json

console_utf8()

GAMMAS = (0.005, 0.01, 0.02)
DRIFTS = (0.0, 3.0, 6.0)
SCORERS = ("zscore_ewma", "hybrid", "ocsvm", "iforest")
CALIB_SEEDS = TUNING_SEEDS[:4]
CALIB_DRIFTS = (0.0, 3.0, 6.0)
PRIMARY = "zscore_ewma"


def calibrate_dspot_q(gamma: float, cache: dict, scorer: str,
                      steps: int = 4) -> dict:
    """Pick DSPOT's q so its realised alarm rate lands on `gamma` FOR `scorer`.

    Tuning seeds only. Proportional correction — the realised rate is close to
    monotone in q, so this converges in a few evaluations.
    """
    q, hist = gamma, []
    for _ in range(steps + 1):
        rates = [realised_alarm_rate(sc, scorer, "dspot", gamma=q,
                                     level=SPOT_LEVEL, depth=DSPOT_DEPTH,
                                     refit_every=SPOT_REFIT_EVERY)
                 for sc in cache.values()]
        rate = float(np.mean(rates))
        hist.append({"q": float(q), "alarm_rate": rate})
        if rate <= 0 or abs(rate - gamma) < 0.05 * gamma:
            break
        q = float(np.clip(q * (gamma / rate), gamma / 50.0, gamma * 5.0))
    return {"gamma": gamma, "scorer": scorer, "q": float(q),
            "realised": hist[-1]["alarm_rate"], "history": hist}


def build_configs(gamma: float, q_by_scorer: dict) -> list:
    cfgs = []
    for scorer in SCORERS:
        q_dspot = q_by_scorer[scorer]
        cfgs += [
            {"name": f"fixed@{gamma:g}", "scorer": scorer, "rule": "fixed",
             "kwargs": {"gamma": gamma}, "meta": {"gamma": gamma}},
            {"name": f"oracle_fixed@{gamma:g}", "scorer": scorer,
             "rule": "oracle_fixed", "kwargs": {"gamma": gamma},
             "meta": {"gamma": gamma}},
            {"name": f"rolling_quantile@{gamma:g}", "scorer": scorer,
             "rule": "adaptive",
             "kwargs": {"gamma": gamma, "window": WINDOW_ADAPTIVE},
             "meta": {"gamma": gamma}},
            {"name": f"dspot@{gamma:g}", "scorer": scorer, "rule": "dspot",
             "kwargs": {"gamma": q_dspot, "level": SPOT_LEVEL,
                        "depth": DSPOT_DEPTH, "refit_every": SPOT_REFIT_EVERY},
             "meta": {"gamma": gamma, "dspot_q": q_dspot}},
        ]
    return cfgs


def main() -> None:
    import argparse
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(REPORT_SEEDS))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ensure_dirs()

    out_path = RAW / "e8_budget.parquet"
    if out_path.exists() and not args.force:
        print(f"[E8] already completed — skipping ({out_path.name}). "
              "Use --force to overwrite.")
        df = pd.read_parquet(out_path)
    else:
        # ── 1. calibrate DSPOT per γ on tuning seeds ────────────────────────
        print("E8 — alarm-budget sensitivity\n")
        print("1. Calibrating DSPOT separately for each γ (tuning seeds only)")
        cache = {}
        for g in CALIB_DRIFTS:
            for seed in CALIB_SEEDS:
                cache[(g, seed)] = score_once(
                    Scenario(drift_magnitude=g, contamination=0.02),
                    seed, list(SCORERS))
        calib = {}
        print(f"   {'scorer':13} {'γ':>7} {'q':>9} {'realized':>9} "
              f"{'nominal':>10}")
        for scorer in SCORERS:
            for gamma in GAMMAS:
                c = calibrate_dspot_q(gamma, cache, scorer)
                calib[f"{scorer}|{gamma}"] = c
                print(f"   {scorer:13} {gamma:7g} {c['q']:9.5f} "
                      f"{c['realised']:9.4f} "
                      f"{c['history'][0]['alarm_rate']:10.4f}")

        # ── 2. the grid ─────────────────────────────────────────────────────
        seeds = list(REPORT_SEEDS[:args.seeds])
        workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
        tasks = []
        for g in DRIFTS:
            sc = Scenario(drift_magnitude=g, contamination=0.02)
            for seed in seeds:
                cfgs = []
                for gamma in GAMMAS:
                    q_by = {sc: calib[f"{sc}|{gamma}"]["q"] for sc in SCORERS}
                    cfgs += build_configs(gamma, q_by)
                tasks.append((sc, seed, list(SCORERS), cfgs, None))
        print(f"\n2. Grid: {len(DRIFTS)} drift levels × {len(seeds)} seeds "
              f"= {len(tasks)} streams, {len(tasks[0][3])} configs each "
              f"({workers} workers)")

        rows, done, t0 = [], 0, time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(run_threshold_cell, tasks, chunksize=1):
                rows.extend(res)
                done += 1
                el = time.perf_counter() - t0
                print(f"\r   {done}/{len(tasks)} streams  {el/60:.1f} min  "
                      f"ETA {el/done*(len(tasks)-done)/60:.1f} min   ",
                      end="", flush=True)
        print()
        df = pd.DataFrame(rows)
        df.to_parquet(out_path, index=False)
        write_json(RAW / "e8_budget_meta.json",
                   {"meta": environment_meta(), "gammas": list(GAMMAS),
                    "drifts": list(DRIFTS), "scorers": list(SCORERS),
                    "seeds": seeds, "dspot_calibration": calib,
                    "n_rows": len(df),
                    "wall_seconds": round(time.perf_counter() - t0, 1)})
        print(f"[E8] {len(df)} rows → {out_path}")

    analyse(df)


def analyse(df: pd.DataFrame) -> None:
    meta_p = RAW / "e8_budget_meta.json"
    calib = {}
    if meta_p.exists():
        import json
        calib = json.loads(meta_p.read_text(encoding="utf-8")).get(
            "dspot_calibration", {})

    res = {"gammas": list(GAMMAS), "drifts": list(DRIFTS),
           "dspot_calibration": calib, "primary_scorer": PRIMARY,
           "alarm_rate": {}, "recall_event": {}, "rq_vs_dspot": [],
           "rq_vs_oracle": []}

    rule_of = {"fixed": "fixed", "oracle_fixed": "oracle_fixed",
               "adaptive": "rolling_quantile", "dspot": "dspot"}
    sub = df[df.scorer == PRIMARY]

    print(f"\n3. Realized alarm rate (scorer {PRIMARY}) — "
          "verifying budget alignment")
    print(f"   {'γ':>7} {'g':>4} " +
          " ".join(f"{rule_of[r]:>16}" for r in rule_of))
    for gamma in GAMMAS:
        for g in DRIFTS:
            row = []
            for r in rule_of:
                v = sub[(sub.rule == r) & (sub.gamma == gamma)
                        & (sub.drift_magnitude == g)]["alarm_rate"].mean()
                row.append(v)
                res["alarm_rate"].setdefault(rule_of[r], {})[f"{gamma}|{g}"] = float(v)
            print(f"   {gamma:7g} {g:4g} " + " ".join(f"{v:16.4f}" for v in row))

    print(f"\n4. Event-wise recall (scorer {PRIMARY})")
    print(f"   {'γ':>7} {'g':>4} " +
          " ".join(f"{rule_of[r]:>16}" for r in rule_of))
    for gamma in GAMMAS:
        for g in DRIFTS:
            row = []
            for r in rule_of:
                v = sub[(sub.rule == r) & (sub.gamma == gamma)
                        & (sub.drift_magnitude == g)]["recall_event"].mean()
                row.append(v)
                res["recall_event"].setdefault(rule_of[r], {})[f"{gamma}|{g}"] = float(v)
            print(f"   {gamma:7g} {g:4g} " + " ".join(f"{v:16.3f}" for v in row))

    # ── budget compliance: the check that would have caught the E4 error ────
    # A recall comparison only means something if both arms actually spend the
    # budget they were given. This flags any cell where a rule's realised alarm
    # rate falls outside [0.7, 1.4]× of nominal, so an unmatched comparison is
    # visible instead of being quietly reported as a win.
    print("\n4b. Budget compliance: realized alarm rate / γ "
          "(outside [0.7, 1.4] — comparison in this cell is UNMATCHED)")
    print(f"   {'scorer':13} {'γ':>7} {'g':>4} {'RQ':>8} {'DSPOT':>8} "
          f"{'oracle':>8}")
    compliance, offbudget = {}, []
    for scorer in SCORERS:
        for gamma in GAMMAS:
            for g in DRIFTS:
                cell = {}
                for rule, label in (("adaptive", "rq"), ("dspot", "dspot"),
                                    ("oracle_fixed", "oracle")):
                    v = df[(df.scorer == scorer) & (df.rule == rule)
                           & (df.gamma == gamma)
                           & (df.drift_magnitude == g)]["alarm_rate"].mean()
                    cell[label] = float(v / gamma)
                key = f"{scorer}|{gamma}|{g}"
                compliance[key] = cell
                for label in ("rq", "dspot"):
                    if not (0.7 <= cell[label] <= 1.4):
                        offbudget.append({"cell": key, "rule": label,
                                          "ratio": cell[label]})
                if scorer == PRIMARY:
                    print(f"   {scorer:13} {gamma:7g} {g:4g} "
                          f"{cell['rq']:8.2f} {cell['dspot']:8.2f} "
                          f"{cell['oracle']:8.2f}")
    res["budget_compliance"] = compliance
    res["off_budget_cells"] = offbudget
    if offbudget:
        worst = sorted(offbudget, key=lambda r: abs(np.log(max(r["ratio"], 1e-9))))[-5:]
        print(f"   WARNING: {len(offbudget)} of {len(compliance) * 2} cells "
              "outside budget; worst:")
        for r in worst:
            print(f"      {r['cell']:32} {r['rule']:6} {r['ratio']:.2f}×")
    else:
        print("   all cells within [0.7, 1.4]× — comparison is aligned")

    # ── does the RQ↔DSPOT ordering flip with the budget? ────────────────────
    print("\n5. Rolling quantile vs DSPOT at each budget "
          "(paired bootstrap, all scorers)")
    print(f"   {'scorer':13} {'γ':>7} {'g':>4} {'DSPOT':>8} {'RQ':>8} "
          f"{'Δ':>8} {'95% CI':>20} {'verdict':>14}")
    for scorer in SCORERS:
        s2 = df[df.scorer == scorer]
        for gamma in GAMMAS:
            for g in DRIFTS:
                a = s2[(s2.rule == "adaptive") & (s2.gamma == gamma)
                       & (s2.drift_magnitude == g)].sort_values("seed")
                b = s2[(s2.rule == "dspot") & (s2.gamma == gamma)
                       & (s2.drift_magnitude == g)].sort_values("seed")
                r = paired_bootstrap(a["recall_event"].values,
                                     b["recall_event"].values,
                                     n_boot=BOOTSTRAP_REPLICATES)
                verdict = ("RQ better" if r["lo"] > 0
                           else "DSPOT better" if r["hi"] < 0 else "tie")
                r.update({"scorer": scorer, "gamma": float(gamma),
                          "drift_magnitude": float(g),
                          "mean_rq": float(a["recall_event"].mean()),
                          "mean_dspot": float(b["recall_event"].mean()),
                          "verdict": verdict})
                res["rq_vs_dspot"].append(r)
                if scorer == PRIMARY:
                    print(f"   {scorer:13} {gamma:7g} {g:4g} "
                          f"{r['mean_dspot']:8.3f} {r['mean_rq']:8.3f} "
                          f"{r['diff']:8.3f} [{r['lo']:7.3f}, {r['hi']:7.3f}] "
                          f"{verdict:>14}")

    # ── does the cost→benefit conclusion survive? RQ vs oracle ──────────────
    print("\n6. Does the cost -> benefit transition persist "
          "(rolling quantile vs oracle) across budgets")
    print(f"   {'scorer':13} {'γ':>7} {'g':>4} {'Δ':>8} {'95% CI':>20} {'sign':>12}")
    for scorer in SCORERS:
        s2 = df[df.scorer == scorer]
        for gamma in GAMMAS:
            for g in DRIFTS:
                a = s2[(s2.rule == "adaptive") & (s2.gamma == gamma)
                       & (s2.drift_magnitude == g)].sort_values("seed")
                b = s2[(s2.rule == "oracle_fixed") & (s2.gamma == gamma)
                       & (s2.drift_magnitude == g)].sort_values("seed")
                r = paired_bootstrap(a["recall_event"].values,
                                     b["recall_event"].values,
                                     n_boot=BOOTSTRAP_REPLICATES)
                sign = ("gain" if r["lo"] > 0
                        else "cost" if r["hi"] < 0 else "neutral")
                r.update({"scorer": scorer, "gamma": float(gamma),
                          "drift_magnitude": float(g), "sign": sign})
                res["rq_vs_oracle"].append(r)
                if scorer == PRIMARY:
                    print(f"   {scorer:13} {gamma:7g} {g:4g} {r['diff']:8.3f} "
                          f"[{r['lo']:7.3f}, {r['hi']:7.3f}] {sign:>12}")

    # BH-FDR across the whole family (paired t-test, df = n - 1)
    for fam in ("rq_vs_dspot", "rq_vs_oracle"):
        from scipy import stats as st
        rows = res[fam]
        pv = []
        for r in rows:
            if r.get("sd") and r["n"] > 1 and r["sd"] > 0:
                tval = abs(r["diff"]) / (r["sd"] / np.sqrt(r["n"]))
                pv.append(float(2 * st.t.sf(tval, df=r["n"] - 1)))
            else:
                pv.append(1.0)
        for r, p, m in zip(rows, pv, bh_fdr(pv)):
            r["p_paired_t"] = p
            r["significant_fdr"] = bool(m)

    # ── verdict: is the ordering budget-invariant? ──────────────────────────
    order = {}
    for r in res["rq_vs_dspot"]:
        order.setdefault((r["scorer"], r["drift_magnitude"]), set()).add(r["verdict"])
    flipped = {f"{k[0]}|g={k[1]:g}": sorted(v) for k, v in order.items()
               if len({x for x in v if x != "tie"}) > 1}
    res["ordering_flips"] = flipped
    res["ordering_budget_invariant"] = not flipped
    print("\n" + "=" * 62)
    if flipped:
        print("VERDICT: RQ<->DSPOT ordering FLIPS with budget in cells:")
        for k, v in flipped.items():
            print(f"   {k}: {v}")
        print("  Ordering conclusion cannot be stated independently of γ.")
    else:
        print("VERDICT: RQ<->DSPOT ordering does NOT flip across tested "
              "budgets\n  γ ∈ {0.005, 0.01, 0.02} — conclusion is robust to "
              "budget choice.")
    print("=" * 62)

    write_json(OUTPUTS / "16_budget.json", res)
    print(f"\nwritten: {OUTPUTS / '16_budget.json'}")
if __name__ == "__main__":
    main()
