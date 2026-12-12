# -*- coding: utf-8 -*-
"""E9 — is the rolling-quantile result specific to W = 2880?

Window design is a substantive part of any sliding-window threshold, not an
implementation detail. Every RQ number reported so far comes from one window
(2880 samples = two simulator days), so the sign of `RQ − oracle` and
`RQ − DSPOT` could be an artefact of that single choice.

Grid: W ∈ {720, 1440, 2880, 5760} ≈ {0.5, 1, 2, 4} daily periods,
g ∈ {0, 3, 6}, γ = 0.01, contamination 0.02, medium noise, 30 seeds,
all four scorers. Only the RQ arm is recomputed — the anomaly scores are
reused, and DSPOT / oracle values are read from the existing E4 artefact
because their inputs and parameters have not changed.

THIS IS A SENSITIVITY ANALYSIS, NOT TUNING. No "best W" is selected afterwards.
W stays 2880 everywhere else regardless of what comes out here; picking the
window that flatters the result after seeing the results is exactly the failure
this check exists to detect.

Writes outputs/raw/e9_window.parquet, outputs/17_window.json,
figures/fig11_window.png.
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
    BOOTSTRAP_REPLICATES, GAMMA, P_DAY, REPORT_SEEDS, Scenario,
)
from iotcps.experiment import environment_meta, run_threshold_cell
from iotcps.metrics import paired_bootstrap
from iotcps.paths import OUTPUTS, RAW, console_utf8, ensure_dirs, write_json

console_utf8()

WINDOWS = (720, 1440, 2880, 5760)
DRIFTS = (0.0, 3.0, 6.0)
SCORERS = ("zscore_ewma", "hybrid", "ocsvm", "iforest")
BASELINE_W = 2880
PRIMARY = "zscore_ewma"


def build_configs() -> list:
    return [{"name": f"rq_W{w}", "scorer": s, "rule": "adaptive",
             "kwargs": {"gamma": GAMMA, "window": w}, "meta": {"window": w}}
            for s in SCORERS for w in WINDOWS]


def reference_arms() -> pd.DataFrame:
    """oracle_fixed and DSPOT from E4 — same streams, same params, not re-run."""
    p = RAW / "e3_compete.parquet"
    if not p.exists():
        raise SystemExit("E9 requires e3_compete.parquet (compete block)")
    df = pd.read_parquet(p)
    df = df[df.rule.isin(["oracle_fixed", "dspot"])
            & df.drift_magnitude.isin(DRIFTS)]
    return df[["scorer", "rule", "seed", "drift_magnitude",
               "recall_event", "f1", "alarm_rate"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=len(REPORT_SEEDS))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ensure_dirs()

    out_path = RAW / "e9_window.parquet"
    if out_path.exists() and not args.force:
        print(f"[E9] already completed — skipping ({out_path.name}). "
              "Use --force to overwrite.")
        df = pd.read_parquet(out_path)
    else:
        seeds = list(REPORT_SEEDS[:args.seeds])
        workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
        cfgs = build_configs()
        tasks = [(Scenario(drift_magnitude=g, contamination=0.02), seed,
                  list(SCORERS), cfgs, None)
                 for g in DRIFTS for seed in seeds]
        print("E9 — rolling-quantile sensitivity to window length\n")
        print(f"  W ∈ {WINDOWS} (≈ {[round(w / P_DAY, 1) for w in WINDOWS]} days), "
              f"g ∈ {DRIFTS}, γ = {GAMMA:g}")
        print(f"  {len(tasks)} streams × {len(cfgs)} configs, "
              f"{workers} workers\n")

        rows, done, t0 = [], 0, time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(run_threshold_cell, tasks, chunksize=1):
                rows.extend(res)
                done += 1
                el = time.perf_counter() - t0
                print(f"\r  {done}/{len(tasks)} streams  {el/60:.1f} min  "
                      f"ETA {el/done*(len(tasks)-done)/60:.1f} min   ",
                      end="", flush=True)
        print()
        df = pd.DataFrame(rows)
        df.to_parquet(out_path, index=False)
        write_json(RAW / "e9_window_meta.json",
                   {"meta": environment_meta(), "windows": list(WINDOWS),
                    "drifts": list(DRIFTS), "gamma": GAMMA,
                    "scorers": list(SCORERS), "seeds": seeds,
                    "n_rows": len(df),
                    "wall_seconds": round(time.perf_counter() - t0, 1)})
        print(f"[E9] {len(df)} rows → {out_path}")

    analyse(df)


def analyse(df: pd.DataFrame) -> None:
    ref = reference_arms()
    res = {"windows": list(WINDOWS), "drifts": list(DRIFTS), "gamma": GAMMA,
           "baseline_window": BASELINE_W, "primary_scorer": PRIMARY,
           "note": "sensitivity analysis only; W is NOT re-selected from this",
           "recall_by_window": {}, "vs_oracle": [], "vs_dspot": [],
           "alarm_rate_by_window": {}}

    print(f"\nRolling-quantile event-wise recall across windows (scorer {PRIMARY})")
    print(f"   {'g':>4} " + " ".join(f"{'W=' + str(w):>10}" for w in WINDOWS))
    sub = df[df.scorer == PRIMARY]
    for g in DRIFTS:
        row = []
        for w in WINDOWS:
            v = sub[(sub.window == w) & (sub.drift_magnitude == g)]["recall_event"].mean()
            row.append(v)
            res["recall_by_window"][f"{g}|{w}"] = float(v)
        print(f"   {g:4g} " + " ".join(f"{v:10.3f}" for v in row))

    print(f"\nRealized alarm rate across windows (target γ = {GAMMA:g})")
    print(f"   {'g':>4} " + " ".join(f"{'W=' + str(w):>10}" for w in WINDOWS))
    for g in DRIFTS:
        row = []
        for w in WINDOWS:
            v = sub[(sub.window == w) & (sub.drift_magnitude == g)]["alarm_rate"].mean()
            row.append(v)
            res["alarm_rate_by_window"][f"{g}|{w}"] = float(v)
        print(f"   {g:4g} " + " ".join(f"{v:10.4f}" for v in row))

    # ── sign stability of RQ − oracle and RQ − DSPOT ────────────────────────
    for other, key, label in (("oracle_fixed", "vs_oracle", "oracle"),
                              ("dspot", "vs_dspot", "DSPOT")):
        print(f"\nSign of 'rolling quantile - {label}' across windows "
              "(event-wise recall, paired bootstrap)")
        print(f"   {'scorer':13} {'g':>4} " +
              " ".join(f"{'W=' + str(w):>12}" for w in WINDOWS))
        for scorer in SCORERS:
            for g in DRIFTS:
                cells = []
                for w in WINDOWS:
                    a = df[(df.scorer == scorer) & (df.window == w)
                           & (df.drift_magnitude == g)].sort_values("seed")
                    b = ref[(ref.scorer == scorer) & (ref.rule == other)
                            & (ref.drift_magnitude == g)].sort_values("seed")
                    n = min(len(a), len(b))
                    r = paired_bootstrap(a["recall_event"].values[:n],
                                         b["recall_event"].values[:n],
                                         n_boot=BOOTSTRAP_REPLICATES)
                    sign = "+" if r["lo"] > 0 else "−" if r["hi"] < 0 else "0"
                    r.update({"scorer": scorer, "window": int(w),
                              "drift_magnitude": float(g), "sign": sign,
                              "vs": other})
                    res[key].append(r)
                    cells.append(f"{r['diff']:+.3f}{sign}")
                if scorer == PRIMARY:
                    print(f"   {scorer:13} {g:4g} " +
                          " ".join(f"{c:>12}" for c in cells))

        # is the sign the same across windows in every cell?
        flips = {}
        for scorer in SCORERS:
            for g in DRIFTS:
                signs = {r["sign"] for r in res[key]
                         if r["scorer"] == scorer and r["drift_magnitude"] == g}
                decided = {s for s in signs if s != "0"}
                if len(decided) > 1:
                    flips[f"{scorer}|g={g:g}"] = sorted(signs)
        res[f"{key}_sign_flips"] = flips
        res[f"{key}_sign_stable"] = not flips
        if flips:
            print(f"   WARNING: sign flips with window in: {flips}")
        else:
            print("   sign is stable across all windows in every cell")

    stable = res["vs_oracle_sign_stable"] and res["vs_dspot_sign_stable"]
    res["conclusions_window_robust"] = bool(stable)
    print("\n" + "=" * 62)
    if stable:
        print("VERDICT: conclusions are not specific to W = 2880 — the sign of\n"
              "  both contrasts holds across all four window sizes.")
    else:
        print("VERDICT: the sign of AT LEAST one contrast depends on W.\n"
              "  Conclusions must be qualified by window length.")
    print("  (W is NOT re-selected from these results — sensitivity only, "
          "not tuning.)")
    print("=" * 62)

    write_json(OUTPUTS / "17_window.json", res)
    print(f"\nwritten: {OUTPUTS / '17_window.json'}")
if __name__ == "__main__":
    main()
