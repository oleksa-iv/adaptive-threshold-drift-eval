# -*- coding: utf-8 -*-
"""E1–E4 — the main experiment grid.

Four blocks, all evaluated on the SAME streams per (scenario, seed) so every
method comparison is paired:

  E3a  drift sweep       — drift_magnitude across DRIFT_SWEEP, the central figure
  E3b  factorial         — drift × noise × contamination
  E3c  drift components  — which part of the degradation drives the effect
  E4   compete           — head-to-head against SPOT/DSPOT on the sweep scenarios

A block whose parquet already exists is SKIPPED. Re-running a block silently
replaces numbers that are already cited in outputs/RESULTS_INDEX.md, so
overwriting has to be asked for explicitly with --force.

Each block writes a tidy parquet of per-(seed, scenario, method) rows into
outputs/raw/ plus a JSON provenance block. Aggregation and hypothesis tests
live in 03_analyse.py so that re-analysis never requires re-running the grid.

Usage (from the project root):
    python scripts/02_run_experiments.py                # everything
    python scripts/02_run_experiments.py --block sweep  # one block
    python scripts/02_run_experiments.py --seeds 5      # quick smoke run
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from iotcps.config import (
    CONTAMINATION_LEVELS, DRIFT_COMPONENTS, DRIFT_LEVELS, DRIFT_SWEEP,
    NOISE_LEVELS, REPORT_SEEDS, Scenario,
)
from iotcps.experiment import (
    COMPETE_COMBOS, DEFAULT_COMBOS, environment_meta, run_one,
)
from iotcps.paths import RAW, console_utf8, ensure_dirs, write_json

console_utf8()


def build_blocks(seeds):
    """Scenario lists per block. Seeds are shared so blocks stay comparable."""
    sweep = [Scenario(drift_magnitude=g) for g in DRIFT_SWEEP]

    factorial = [
        Scenario(drift_magnitude=g, noise_level=n, contamination=c)
        for g in DRIFT_LEVELS.values()
        for n in NOISE_LEVELS
        for c in CONTAMINATION_LEVELS
    ]

    # one component at a time, plus the full set and the empty set as anchors
    components = [Scenario(drift_magnitude=g, drift_components=comps)
                  for g in (DRIFT_LEVELS["weak"], DRIFT_LEVELS["strong"])
                  for comps in [(), *[(c,) for c in DRIFT_COMPONENTS],
                                DRIFT_COMPONENTS]]

    # same scenarios as `sweep`, so the shared arms reproduce it exactly and
    # any divergence is a bug rather than a finding
    compete = list(sweep)

    return {"sweep": sweep, "factorial": factorial, "components": components,
            "compete": compete}


def run_block(name, scenarios, seeds, workers, force=False):
    out_path = RAW / f"e3_{name}.parquet"
    if out_path.exists() and not force:
        print(f"\n[{name}] already completed — skipping ({out_path.name}). "
              "Use --force to overwrite.")
        return None
    combos = COMPETE_COMBOS if name == "compete" else DEFAULT_COMBOS
    tasks = [(sc, seed, combos) for sc in scenarios for seed in seeds]
    total = len(tasks)
    print(f"\n[{name}] {len(scenarios)} scenarios × {len(seeds)} seeds "
          f"= {total} runs, {len(combos)} methods each")

    rows, done, t0 = [], 0, time.perf_counter()
    if workers == 1:
        for task in tasks:
            rows.extend(run_one(task))
            done += 1
            _progress(done, total, t0)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(run_one, tasks, chunksize=1):
                rows.extend(result)
                done += 1
                _progress(done, total, t0)
    print()

    df = pd.DataFrame(rows)
    out = out_path
    df.to_parquet(out, index=False)
    write_json(RAW / f"e3_{name}_meta.json", {
        "block": name,
        "meta": environment_meta(),
        "seeds": list(seeds),
        "n_scenarios": len(scenarios),
        "n_rows": len(df),
        "combos": [f"{a}+{b}" for a, b in combos],
        "scenarios": [sc.to_dict() for sc in scenarios],
        "wall_seconds": round(time.perf_counter() - t0, 1),
    })
    print(f"[{name}] {len(df)} rows → {out}")
    return df


def _progress(done, total, t0):
    elapsed = time.perf_counter() - t0
    eta = elapsed / done * (total - done)
    print(f"\r  {done}/{total} runs  elapsed {elapsed / 60:.1f} min  "
          f"ETA {eta / 60:.1f} min   ", end="", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block",
                    choices=["sweep", "factorial", "components", "compete", "all"],
                    default="all")
    ap.add_argument("--seeds", type=int, default=len(REPORT_SEEDS),
                    help="number of report seeds (default: all 30)")
    ap.add_argument("--workers", type=int, default=0,
                    help="processes; 0 = cpu_count-1")
    ap.add_argument("--force", action="store_true",
                    help="re-run and OVERWRITE blocks that already exist")
    args = ap.parse_args()

    import os
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    seeds = list(REPORT_SEEDS[:args.seeds])
    ensure_dirs()

    print(f"seeds: {seeds[0]}..{seeds[-1]} ({len(seeds)})   workers: {workers}")
    blocks = build_blocks(seeds)
    chosen = blocks if args.block == "all" else {args.block: blocks[args.block]}

    t0 = time.perf_counter()
    for name, scenarios in chosen.items():
        run_block(name, scenarios, seeds, workers, force=args.force)
    print(f"\ntotal wall time: {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
