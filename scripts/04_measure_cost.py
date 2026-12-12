# -*- coding: utf-8 -*-
"""E5 / H3 — computational cost on an edge budget.

Measured on the STREAMING implementation, one sample at a time, not on the
vectorised path used by the experiments. The vectorised path amortises work
across 60 000 samples and would flatter every method; an edge node processes
one reading at a time and pays the per-call overhead, so that is what is timed.

Reported per method:
    inference_us_median / p95   time to turn one raw reading into an alarm,
                                including feature update, scoring and threshold
    peak_rss_mb                 RSS growth while the stream is processed
    model_size_kb               pickled size of everything that must be shipped

The threshold rules are timed separately from the scorers so the cost of
ADAPTATION is visible on its own — that is the part H3 is really about.

Run from the project root; writes outputs/20_cost.json.
"""
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import psutil

from iotcps.config import (
    GAMMA, KAPPA_FLOOR, MODEL_SIZE_MAX_KB, SENSOR_KEYS, T_MAX_US_PER_SAMPLE,
    WINDOW_ADAPTIVE, Scenario,
)
from iotcps.detectors import SlidingQuantile, make_scorer
from iotcps.experiment import build_stream, environment_meta
from iotcps.features import extract, make_streaming
from iotcps.paths import OUTPUTS, console_utf8, ensure_dirs, write_json

console_utf8()

N_TIMED = 5000       # samples actually timed (after a warm-up of the code path)
N_JIT = 300          # untimed calls first, so caches and branch predictors settle
SEEDS = (0, 1, 2)
SCORERS = ("zscore_ewma", "iforest", "ocsvm", "hybrid")


def time_stream(scorer, sf, x_stream, rule_kind):
    """Per-sample latency for the full pipeline: features → score → threshold."""
    sq = None
    tau = 0.0
    if rule_kind == "adaptive":
        sq = SlidingQuantile(WINDOW_ADAPTIVE, 1.0 - GAMMA)
        warm = np.asarray(scorer.warm_scores_, dtype=float)
        for v in warm[-WINDOW_ADAPTIVE:]:
            sq.push(float(v))
        med = float(np.median(warm))
        tau_fixed = float(np.quantile(warm, 1.0 - GAMMA))
        floor = med + KAPPA_FLOOR * (tau_fixed - med)
    else:
        tau = float(np.quantile(scorer.warm_scores_, 1.0 - GAMMA))
        floor = tau

    d = len(SENSOR_KEYS)

    def step(x_t):
        phi = sf.update(x_t)
        # φ = [r̃ | |r̃| | q̃ | |q̃| | ṽ ]; the residual score consumes max(|r̃|, |q̃|)
        resid = np.maximum(phi[d:2 * d], phi[3 * d:4 * d])[None, :]
        s = scorer.score(phi[None, :], resid)[0]
        if sq is not None:
            t = max(sq.quantile(), floor)
            sq.push(float(s))
        else:
            t = tau
        return s > t

    for t in range(N_JIT):
        step(x_stream[t])

    times = np.empty(N_TIMED)
    for i in range(N_TIMED):
        x_t = x_stream[N_JIT + i]
        t0 = time.perf_counter_ns()
        step(x_t)
        times[i] = time.perf_counter_ns() - t0
    return times / 1000.0   # → microseconds


def measure_threshold_rules() -> dict:
    """Measure threshold rules in isolation at true steady-state (full W + N_JIT)."""
    from iotcps.config import DSPOT_DEPTH, SPOT_LEVEL, SPOT_REFIT_EVERY
    from iotcps.spot import SPOT

    print("\nThreshold-rule cost in isolation (steady-state full window)")
    rng = np.random.Generator(np.random.PCG64(0))
    n_pre = WINDOW_ADAPTIVE + N_JIT
    stream = rng.standard_normal(n_pre + N_JIT + N_TIMED)
    sq = SlidingQuantile(WINDOW_ADAPTIVE, 1.0 - GAMMA)
    for v in stream[:n_pre]:
        sq.push(float(v))
    times = np.empty(N_TIMED)
    for i in range(N_TIMED):
        t0 = time.perf_counter_ns()
        _ = sq.quantile()
        sq.push(float(stream[n_pre + i]))
        times[i] = time.perf_counter_ns() - t0
    times /= 1000.0

    sq_hi = SlidingQuantile(WINDOW_ADAPTIVE, 1.0 - GAMMA)
    sq_md = SlidingQuantile(WINDOW_ADAPTIVE, 0.5)
    for v in stream[:n_pre]:
        sq_hi.push(float(v))
        sq_md.push(float(v))
    t_guard = np.empty(N_TIMED)
    c_guard = 0.1
    for i in range(N_TIMED):
        v = float(stream[n_pre + i])
        t0 = time.perf_counter_ns()
        tau = sq_hi.quantile()
        med = sq_md.quantile()
        pv = min(v, tau + c_guard * max(tau - med, 0.0))
        sq_hi.push(pv)
        sq_md.push(pv)
        t_guard[i] = time.perf_counter_ns() - t0
    t_guard /= 1000.0

    sp = SPOT(q=GAMMA, level=SPOT_LEVEL, depth=DSPOT_DEPTH,
              refit_every=SPOT_REFIT_EVERY).fit(stream[:n_pre])
    for v in stream[n_pre:n_pre + N_JIT]:
        sp.step(float(v))
    t_dspot = np.empty(N_TIMED)
    for i in range(N_TIMED):
        v = float(stream[n_pre + N_JIT + i]) if (n_pre + N_JIT + i) < len(stream) else float(stream[n_pre + i])
        t0 = time.perf_counter_ns()
        _ = sp.step(v)
        t_dspot[i] = time.perf_counter_ns() - t0
    t_dspot /= 1000.0

    out = {
        "adaptive_us_median": round(float(np.median(times)), 3),
        "adaptive_us_p95": round(float(np.percentile(times, 95)), 3),
        "guarded_us_median": round(float(np.median(t_guard)), 3),
        "guarded_us_p95": round(float(np.percentile(t_guard, 95)), 3),
        "dspot_us_median": round(float(np.median(t_dspot)), 3),
        "dspot_us_p95": round(float(np.percentile(t_dspot, 95)), 3),
        "dspot_us_p99": round(float(np.percentile(t_dspot, 99)), 3),
        "dspot_us_mean": round(float(np.mean(t_dspot)), 3),
        "window": WINDOW_ADAPTIVE,
        "prewarm": n_pre,
        "fixed_us_median": 0.0,
    }
    print(f"  adaptive sliding quantile (W = {WINDOW_ADAPTIVE}, full-window steady-state): "
          f"median {out['adaptive_us_median']:.3f} µs, p95 {out['adaptive_us_p95']:.3f} µs")
    print(f"  guarded sliding quantile  (W = {WINDOW_ADAPTIVE}, c = {c_guard}): "
          f"median {out['guarded_us_median']:.3f} µs, p95 {out['guarded_us_p95']:.3f} µs")
    print(f"  DSPOT (per-sample):       median {out['dspot_us_median']:.3f} µs, "
          f"p95 {out['dspot_us_p95']:.3f} µs, p99 {out['dspot_us_p99']:.3f} µs, "
          f"mean {out['dspot_us_mean']:.3f} µs")
    return out


def main() -> None:
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold-only", action="store_true",
                    help="Re-measure only steady-state threshold_rule_only in 20_cost.json")
    args = ap.parse_args()
    ensure_dirs()
    cost_path = OUTPUTS / "20_cost.json"
    if args.threshold_only and cost_path.exists():
        results = json.loads(cost_path.read_text(encoding="utf-8"))
        results["threshold_rule_only"] = measure_threshold_rules()
        write_json(cost_path, results)
        print(f"updated threshold_rule_only in {cost_path}")
        return

    print("E5 — computational cost (streaming implementation)\n")
    proc = psutil.Process()
    results = {"meta": environment_meta(),
               "budget": {"t_max_us_per_sample": T_MAX_US_PER_SAMPLE,
                          "model_size_max_kb": MODEL_SIZE_MAX_KB},
               "n_timed": N_TIMED, "seeds": list(SEEDS), "methods": {}}

    sc = Scenario(drift_magnitude=1.5, contamination=0.02)

    for scorer_key in SCORERS:
        for rule_kind in ("fixed", "adaptive"):
            name = f"{scorer_key}+{rule_kind}"
            all_times, sizes, rss = [], [], []
            for seed in SEEDS:
                data = build_stream(sc, seed)
                x = data["x"]
                feats = extract(x[:sc.n_warm], x[sc.n_warm:])
                scorer = make_scorer(scorer_key, seed=seed)
                scorer.fit(feats["phi_warm"], feats["resid_warm"])
                sf = make_streaming(x[:sc.n_warm], feats["scaler"], feats["cross"])

                rss_before = proc.memory_info().rss
                t = time_stream(scorer, sf, x[sc.n_warm:], rule_kind)
                rss.append((proc.memory_info().rss - rss_before) / 1e6)
                all_times.append(t)

                payload = {"scorer": scorer, "scaler": feats["scaler"],
                           "cross": feats["cross"]}
                sizes.append(len(pickle.dumps(payload)) / 1024.0)

            t = np.concatenate(all_times)
            entry = {
                "inference_us_median": round(float(np.median(t)), 2),
                "inference_us_mean": round(float(np.mean(t)), 2),
                "inference_us_p95": round(float(np.percentile(t, 95)), 2),
                "inference_us_p99": round(float(np.percentile(t, 99)), 2),
                "model_size_kb": round(float(np.mean(sizes)), 1),
                "peak_rss_mb": round(float(np.max(rss)), 2),
                "meets_latency_budget": bool(np.percentile(t, 95) < T_MAX_US_PER_SAMPLE),
                "meets_size_budget": bool(np.mean(sizes) < MODEL_SIZE_MAX_KB),
            }
            results["methods"][name] = entry
            print(f"  {name:24} median {entry['inference_us_median']:7.2f} µs  "
                  f"p95 {entry['inference_us_p95']:7.2f} µs  "
                  f"model {entry['model_size_kb']:8.1f} KB  "
                  f"RSS +{entry['peak_rss_mb']:.2f} MB")

    results["threshold_rule_only"] = measure_threshold_rules()

    # ── where the time actually goes: per-call overhead vs algorithmic cost ──
    # Without this, "Isolation Forest costs 4.8 ms per sample" would read as a
    # statement about the algorithm. It is not: scoring the same samples in a
    # batch of 1000 costs ~10 µs each, so the gap is scikit-learn's per-call
    # dispatch. The single-sample figure is still the right one for an edge node
    # that receives one reading at a time — but the limit is the implementation,
    # not the method, and a native or micro-batched port would clear the budget.
    print("\nPer-call overhead vs algorithmic cost")
    data = build_stream(sc, 0)
    feats = extract(data["x"][:sc.n_warm], data["x"][sc.n_warm:])
    phi, rsd = feats["phi_stream"], feats["resid_stream"]
    overhead = {}
    for key in SCORERS:
        s = make_scorer(key, seed=0).fit(feats["phi_warm"], feats["resid_warm"])
        for i in range(50):
            s.score(phi[i:i + 1], rsd[i:i + 1])
        ts = []
        for i in range(500):
            t0 = time.perf_counter_ns()
            s.score(phi[i:i + 1], rsd[i:i + 1])
            ts.append(time.perf_counter_ns() - t0)
        single = float(np.median(ts)) / 1000.0
        s.score(phi[:1000], rsd[:1000])
        t0 = time.perf_counter_ns()
        s.score(phi[:1000], rsd[:1000])
        per_batch = (time.perf_counter_ns() - t0) / 1000.0 / 1000.0
        overhead[key] = {
            "single_call_us": round(single, 2),
            "amortised_in_batch_us": round(per_batch, 3),
            "overhead_factor": round(single / per_batch, 1) if per_batch else None,
        }
        print(f"  {key:14} single call {single:8.1f} µs   "
              f"batch {per_batch:7.3f} µs/sample   "
              f"overhead ×{single / per_batch:.0f}")
    results["per_call_overhead"] = overhead

    # ── H3 verdict, per method ───────────────────────────────────────────────
    results["H3"] = {"t_max_us": T_MAX_US_PER_SAMPLE,
                     "model_size_max_kb": MODEL_SIZE_MAX_KB, "by_method": {}}
    print(f"\nH3 (budget: p95 < {T_MAX_US_PER_SAMPLE:g} µs and model "
          f"< {MODEL_SIZE_MAX_KB:g} KB)")
    for name, e in results["methods"].items():
        ok = bool(e["meets_latency_budget"] and e["meets_size_budget"])
        results["H3"]["by_method"][name] = ok
        print(f"  {name:24} p95 {e['inference_us_p95']:9.2f} µs  "
              f"model {e['model_size_kb']:8.1f} KB  "
              f"→ {'SUPPORTED' if ok else 'NOT supported'}")

    proposed = results["methods"]["hybrid+adaptive"]
    results["H3"]["proposed_method"] = "hybrid+adaptive"
    results["H3"]["proposed_supported"] = results["H3"]["by_method"]["hybrid+adaptive"]
    results["H3"]["cheapest_supported"] = next(
        (n for n, ok in results["H3"]["by_method"].items()
         if ok and n.endswith("adaptive")), None)
    print(f"\n  Pre-registered proposal 'hybrid+adaptive': "
          f"{'SUPPORTED' if results['H3']['proposed_supported'] else 'NOT SUPPORTED'}"
          f" (p95 {proposed['inference_us_p95']:.0f} µs, "
          f"{proposed['model_size_kb']:.0f} KB)")
    print(f"  Cheapest supported adaptive variant: "
          f"{results['H3']['cheapest_supported']}")

    out = write_json(OUTPUTS / "20_cost.json", results)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
