# -*- coding: utf-8 -*-
"""E10 — repeat the drift-component attribution on the MAIN scorer.

The mechanistic claim of this project — that false-alarm inflation is driven
almost entirely by LEVEL SHIFT rather than by growing noise or drifting
seasonality — currently rests on E3c, which was run on the `hybrid` score.
`hybrid` then turned out to be the weaker detector and is not the recommended
configuration. A mechanism demonstrated only on a configuration we advise
against is not a mechanism we may generalise.

So the attribution is redone on `zscore_ewma`: components {none, level, noise,
gain, season, all}, g = 4, 30 seeds, rules {fixed, rolling quantile, DSPOT}
plus oracle_fixed as reference.

Beyond the usual metrics this records what the components do to the ANOMALY
SCORE DISTRIBUTION itself — Q95 and Q99 on normal samples, early vs late in
the stream. That is the quantity the whole cost/benefit story is about, and
measuring it directly is stronger than inferring it from FPR.

If level shift dominates again, the mechanistic claim holds for the main
scorer. If it does not, the old claim must be restricted to `hybrid`.

Writes outputs/raw/e10_components_main.parquet, outputs/18_components_main.json,
figures/fig12_components_main.png.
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

from iotcps.config import (
    DRIFT_COMPONENTS, DSPOT_DEPTH, DSPOT_Q, GAMMA, REPORT_SEEDS, SPOT_LEVEL,
    SPOT_REFIT_EVERY, Scenario, WINDOW_ADAPTIVE,
)
from iotcps.experiment import (
    apply_threshold_configs, environment_meta, score_once,
)
from iotcps.metrics import paired_bootstrap
from iotcps.paths import OUTPUTS, RAW, console_utf8, ensure_dirs, write_json

console_utf8()

SCORER = "zscore_ewma"
DRIFT_G = 4.0
COMPONENT_SETS = [("none", ()), *[(c, (c,)) for c in DRIFT_COMPONENTS],
                  ("all", DRIFT_COMPONENTS)]
COMP_LABEL = {"none": "no drift", "level": "level shift",
              "noise": "noise growth", "gain": "coupling shift",
              "season": "seasonality", "all": "all combined"}


def configs() -> list:
    return [
        {"name": "fixed", "scorer": SCORER, "rule": "fixed",
         "kwargs": {"gamma": GAMMA}},
        {"name": "oracle_fixed", "scorer": SCORER, "rule": "oracle_fixed",
         "kwargs": {"gamma": GAMMA}},
        {"name": "rolling_quantile", "scorer": SCORER, "rule": "adaptive",
         "kwargs": {"gamma": GAMMA, "window": WINDOW_ADAPTIVE}},
        {"name": "dspot", "scorer": SCORER, "rule": "dspot",
         "kwargs": {"gamma": DSPOT_Q, "level": SPOT_LEVEL,
                    "depth": DSPOT_DEPTH, "refit_every": SPOT_REFIT_EVERY}},
    ]


def score_shift(scored: dict) -> dict:
    """How far the NORMAL-sample score distribution moves across the stream.

    Compared on normal samples only, first sixth vs last sixth, so anomalies
    cannot drive the statistic.
    """
    s = scored["scores"][SCORER]
    normal = s[scored["y"] == 0]
    if normal.size < 12:
        return {}
    parts = np.array_split(normal, 6)
    out = {}
    for q, name in ((0.95, "q95"), (0.99, "q99")):
        early = float(np.quantile(parts[0], q))
        late = float(np.quantile(parts[-1], q))
        out[f"{name}_early"] = early
        out[f"{name}_late"] = late
        out[f"{name}_shift"] = late - early
        out[f"{name}_ratio"] = late / early if abs(early) > 1e-9 else float("nan")
    out["median_shift"] = float(np.median(parts[-1]) - np.median(parts[0]))
    return out


def run_one(args) -> list:
    comp_name, comps, seed = args
    sc = Scenario(drift_magnitude=DRIFT_G, contamination=0.02,
                  drift_components=comps)
    scored = score_once(sc, seed, [SCORER])
    shift = score_shift(scored)
    meta = {"component": comp_name, "seed": seed, "drift_magnitude": DRIFT_G,
            **shift}
    return apply_threshold_configs(scored, configs(), extra=meta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(REPORT_SEEDS))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ensure_dirs()

    out_path = RAW / "e10_components_main.parquet"
    if out_path.exists() and not args.force:
        print(f"[E10] already completed — skipping ({out_path.name}). "
              "Use --force to overwrite.")
        df = pd.read_parquet(out_path)
    else:
        seeds = list(REPORT_SEEDS[:args.seeds])
        workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
        tasks = [(name, comps, seed) for name, comps in COMPONENT_SETS
                 for seed in seeds]
        print(f"E10 — drift components on primary scorer '{SCORER}'\n")
        print(f"  g = {DRIFT_G:g}, {len(COMPONENT_SETS)} sets × "
              f"{len(seeds)} seeds = {len(tasks)} streams, {workers} workers\n")
        rows, done, t0 = [], 0, time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(run_one, tasks, chunksize=1):
                rows.extend(res)
                done += 1
                el = time.perf_counter() - t0
                print(f"\r  {done}/{len(tasks)} streams  {el/60:.1f} min  "
                      f"ETA {el/done*(len(tasks)-done)/60:.1f} min   ",
                      end="", flush=True)
        print()
        df = pd.DataFrame(rows)
        df.to_parquet(out_path, index=False)
        write_json(RAW / "e10_components_main_meta.json",
                   {"meta": environment_meta(), "scorer": SCORER,
                    "drift_magnitude": DRIFT_G,
                    "components": [c for c, _ in COMPONENT_SETS],
                    "seeds": seeds, "n_rows": len(df),
                    "wall_seconds": round(time.perf_counter() - t0, 1)})
        print(f"[E10] {len(df)} rows → {out_path}")

    analyse(df)


def analyse(df: pd.DataFrame) -> None:
    order = [c for c, _ in COMPONENT_SETS]
    res = {"scorer": SCORER, "drift_magnitude": DRIFT_G,
           "components": order, "by_component": {}, "attribution": {}}

    print("\nAnomaly-score distribution shift on NORMAL samples "
          "(first vs last sixth of stream)")
    print(f"   {'component':18} {'Q95 early':>9} {'Q95 late':>10} "
          f"{'Q99 early':>9} {'Q99 late':>10} {'Q99 ratio':>10}")
    one = df[df.config == "fixed"]
    for c in order:
        d = one[one.component == c]
        row = {k: float(d[k].mean()) for k in
               ("q95_early", "q95_late", "q99_early", "q99_late", "q99_ratio")}
        res["by_component"].setdefault(c, {})["score_shift"] = row
        print(f"   {COMP_LABEL[c]:18} {row['q95_early']:9.2f} {row['q95_late']:10.2f} "
              f"{row['q99_early']:9.2f} {row['q99_late']:10.2f} "
              f"{row['q99_ratio']:10.3f}")

    print(f"\nMetrics by drift component (g = {DRIFT_G:g}, scorer {SCORER})")
    for cfg in ("fixed", "oracle_fixed", "rolling_quantile", "dspot"):
        print(f"\n  ── {cfg}")
        print(f"   {'component':18} {'alarms':>9} {'FPR':>9} "
              f"{'event':>9} {'F1':>8}")
        for c in order:
            d = df[(df.component == c) & (df.config == cfg)]
            row = {"alarm_rate": float(d.alarm_rate.mean()),
                   "fpr": float(d.fpr.mean()),
                   "recall_event": float(d.recall_event.mean()),
                   "f1": float(d.f1.mean())}
            res["by_component"].setdefault(c, {})[cfg] = row
            print(f"   {COMP_LABEL[c]:18} {row['alarm_rate']:9.4f} "
                  f"{row['fpr']:9.4f} {row['recall_event']:9.3f} "
                  f"{row['f1']:8.3f}")

    # ── attribution: how much of the `all` inflation each component explains ─
    base = res["by_component"]["none"]["fixed"]["fpr"]
    total = res["by_component"]["all"]["fixed"]["fpr"] - base
    print("\nAttribution of static-threshold FPR inflation")
    print(f"   baseline (no drift) FPR = {base:.4f}; "
          f"all combined = {res['by_component']['all']['fixed']['fpr']:.4f}; "
          f"excess = {total:.4f}")
    print(f"   {'component':18} {'FPR':>9} {'excess':>9} {'share of excess':>16}")
    for c in DRIFT_COMPONENTS:
        v = res["by_component"][c]["fixed"]["fpr"]
        share = (v - base) / total if abs(total) > 1e-12 else float("nan")
        res["attribution"][c] = {"fpr": v, "excess": v - base, "share": share}
        print(f"   {COMP_LABEL[c]:18} {v:9.4f} {v - base:9.4f} {share:16.1%}")

    dominant = max(DRIFT_COMPONENTS,
                   key=lambda c: res["attribution"][c]["share"])
    dom_share = res["attribution"][dominant]["share"]
    res["dominant_component"] = dominant
    res["dominant_share"] = float(dom_share)

    # paired test: is `level` alone different from `all`?
    a = df[(df.component == "level") & (df.config == "fixed")].sort_values("seed")
    b = df[(df.component == "all") & (df.config == "fixed")].sort_values("seed")
    r = paired_bootstrap(a["fpr"].values, b["fpr"].values)
    res["level_vs_all"] = r
    print(f"\n   'level shift only' vs 'all combined', FPR: "
          f"Δ = {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] → "
          f"{'indistinguishable' if r['lo'] <= 0 <= r['hi'] else 'different'}")

    # ── verdict ─────────────────────────────────────────────────────────────
    holds = dominant == "level" and dom_share > 0.5
    res["mechanistic_claim_holds_for_main_scorer"] = bool(holds)
    print("\n" + "=" * 62)
    if holds:
        print(f"VERDICT: on primary scorer '{SCORER}', the SAME component "
              f"dominates —\n  {COMP_LABEL[dominant]} ({dom_share:.0%} of excess). "
              "The mechanistic attribution\n  holds for the primary configuration, "
              "not just hybrid.")
    else:
        print(f"VERDICT: on primary scorer '{SCORER}', '{COMP_LABEL[dominant]}' "
              f"dominates ({dom_share:.0%}),\n  rather than level shift. Restrict "
              "the mechanistic attribution\n  to hybrid.")
    print("=" * 62)

    write_json(OUTPUTS / "18_components_main.json", res)
    print(f"\nwritten: {OUTPUTS / '18_components_main.json'}")
if __name__ == "__main__":
    main()
