# -*- coding: utf-8 -*-
"""E11 — HAI as a genuine out-of-sample check, with the protocol frozen first.

Why E6 does not count as confirmatory
-------------------------------------
E6 used HAI `test1` twice: first to compare score variants (the designed
`max(|r̃|, |q̃|)` pipeline against the analytical-redundancy block alone), then
to compare threshold rules using the variant that won that comparison. The
scorer was therefore selected after looking at labelled PR-AUC on `test1`.
That makes `test1` a DEVELOPMENT set. Reporting it as external validation
would be reporting a choice as a confirmation.

Frozen protocol (fixed before any test file below is read)
----------------------------------------------------------
  fit           train1 + train2  — scaler, cross-sensor model, channel removal
  calibration   train3           — normal stream for the fixed threshold, the
                                   initial RQ window and DSPOT's q
  evaluation    test2…test5      — untouched until now; 45 labelled attacks
  development   test1            — declared exploratory, NOT reported here

  scorer  = analytical redundancy only  (fixed, not re-selected)
  RQ      = W 2880, γ 0.01              (fixed regardless of E9 — using E9 to
                                         pick W here would be post-hoc tuning)
  DSPOT   = q calibrated on train3 to reach γ, using NO attack labels
  oracle  = computed per test stream post hoc, as a non-deployable upper
            control only

Reporting
---------
Per test stream AND pooled. Event metrics get a bootstrap over attack EVENTS;
point-wise metrics get a BLOCK bootstrap, because neighbouring samples in a
1 Hz control system are nowhere near independent and an iid bootstrap would
report intervals several times too narrow.

Distribution shift versus the train3 calibration stream (Q99 ratio, Wasserstein)
is recorded as EXPLORATORY ONLY. The old "1.57× < 1.75×" reasoning is not used
as a confirmatory criterion: the project's own reanalysis showed no scalar
normalisation of drift predicts the break-even.

Writes outputs/31_hai_confirmatory.json, figures/fig13_hai.png.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from iotcps.config import (
    DSPOT_DEPTH, GAMMA, SPOT_LEVEL, SPOT_REFIT_EVERY, WINDOW_ADAPTIVE,
)
from iotcps.detectors import make_rule
from iotcps.experiment import environment_meta
from iotcps.hai import (
    CALIB_FILE, DEV_FILE, FIT_FILES, TEST_FILES,
    FrozenScorer, choose_channels, events_from_labels, load,
)
from iotcps.metrics import evaluate
from iotcps.paths import DATA_REAL, OUTPUTS, console_utf8, ensure_dirs, write_json

console_utf8()

# Protocol constants, loader, channel filter, scorer and event extraction all
# come from iotcps.hai — the single frozen definition shared with E13. They were
# duplicated here until 23.09, which meant the claimed structural guarantee that
# E11 and E13 cannot drift apart did not actually exist.
N_BOOT = 10000
BLOCK_LEN = 600          # 10 min at 1 Hz — longer than any HAI attack


def block_bootstrap_ci(y: np.ndarray, pred: np.ndarray, fn, n_boot=N_BOOT,
                       block=BLOCK_LEN, seed=17) -> dict:
    """CI for a point-wise metric under serial dependence.

    An iid bootstrap on 1 Hz control-system telemetry treats ~600 correlated
    samples as 600 independent ones and produces intervals that are far too
    narrow. Resampling contiguous blocks keeps the local dependence intact.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(y)
    n_blocks = max(1, n // block)
    starts_pool = np.arange(0, max(1, n - block + 1))
    vals = []
    for _ in range(n_boot // 20):                # 500 reps: block boot is heavy
        idx = np.concatenate([np.arange(s, min(s + block, n))
                              for s in rng.choice(starts_pool, n_blocks)])
        v = fn(y[idx], pred[idx])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return {"lo": float("nan"), "hi": float("nan"), "n_boot": 0}
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"lo": float(lo), "hi": float(hi), "n_boot": len(vals)}


def event_bootstrap_ci(events: list, pred: np.ndarray, n_boot=N_BOOT,
                       seed=23) -> dict:
    """CI for event recall, resampling ATTACK EVENTS (the unit of analysis)."""
    hits = np.array([1.0 if pred[e["t0"]:e["t_end"]].any() else 0.0
                     for e in events])
    if hits.size == 0:
        return {"lo": float("nan"), "hi": float("nan"), "n_events": 0}
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = hits[rng.integers(0, hits.size, size=(n_boot, hits.size))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"lo": float(lo), "hi": float(hi), "n_events": int(hits.size),
            "point": float(hits.mean())}


def f1_of(y: np.ndarray, p: np.ndarray) -> float:
    tp = float(np.sum((y == 1) & (p == 1)))
    fp = float(np.sum((y == 0) & (p == 1)))
    fn = float(np.sum((y == 1) & (p == 0)))
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-fit", type=int, default=250000)
    ap.add_argument("--max-calib", type=int, default=250000)
    args = ap.parse_args()
    ensure_dirs()
    root = DATA_REAL / "hai"
    missing = [f for f in FIT_FILES + (CALIB_FILE,) + TEST_FILES
               if not (root / f).exists()]
    if missing:
        print(f"Missing HAI files in {root}: {missing}")
        print("See README.md for dataset setup. Nothing written.")
        return

    t_start = time.perf_counter()
    print("E11 — confirmatory validation on HAI (protocol frozen "
          "prior to reading test files)\n")

    # ── FIT ─────────────────────────────────────────────────────────────────
    fit_parts = [load(root / f)[0] for f in FIT_FILES]
    fit = pd.concat(fit_parts, ignore_index=True)
    if args.max_fit and len(fit) > args.max_fit:
        fit = fit.iloc[-args.max_fit:]
    channels = choose_channels(fit)
    print(f"  fit ({' + '.join(FIT_FILES)}): {len(fit)} rows, "
          f"{len(channels)} of {fit.shape[1]} channels kept "
          f"({fit.shape[1] - len(channels)} degenerate dropped)")
    scorer = FrozenScorer(channels).fit(fit)

    # ── CALIBRATION (normal only, no attack labels used) ────────────────────
    calib_df, calib_y = load(root / CALIB_FILE)
    if calib_y is not None and calib_y.sum() > 0:
        raise SystemExit(f"{CALIB_FILE} must contain normal data only")
    if args.max_calib and len(calib_df) > args.max_calib:
        calib_df = calib_df.iloc[-args.max_calib:]
    calib_scores = scorer.score(calib_df)
    print(f"  calibration ({CALIB_FILE}): {len(calib_df)} rows, "
          "no attacks OK")

    # DSPOT q calibrated on the calibration stream to hit γ — labels not used
    q, rate = GAMMA, None
    for _ in range(5):
        tau = make_rule("dspot", gamma=q, level=SPOT_LEVEL, depth=DSPOT_DEPTH,
                        refit_every=SPOT_REFIT_EVERY).fit(calib_scores).apply(calib_scores)
        rate = float((calib_scores > tau).mean())
        if rate <= 0 or abs(rate - GAMMA) < 0.05 * GAMMA:
            break
        q = float(np.clip(q * (GAMMA / rate), GAMMA / 100, GAMMA * 5))
    print(f"  DSPOT q calibrated on calibration stream: "
          f"q = {q:.5f} → alarm rate {rate:.4f} (target {GAMMA:g}); "
          "no attack labels used")

    rules = {
        "fixed": ("fixed", {"gamma": GAMMA}),
        "rolling_quantile": ("adaptive", {"gamma": GAMMA,
                                          "window": WINDOW_ADAPTIVE}),
        "dspot": ("dspot", {"gamma": q, "level": SPOT_LEVEL,
                            "depth": DSPOT_DEPTH,
                            "refit_every": SPOT_REFIT_EVERY}),
        "oracle_fixed": ("oracle_fixed", {"gamma": GAMMA}),
    }

    res = {"meta": environment_meta(), "protocol": {
        "fit_files": list(FIT_FILES), "calibration_file": CALIB_FILE,
        "test_files": list(TEST_FILES), "development_file": DEV_FILE,
        "scorer": "analytical_redundancy_only (frozen)",
        "channels_kept": len(channels), "channels_total": int(fit.shape[1]),
        "rq_window": WINDOW_ADAPTIVE, "gamma": GAMMA, "dspot_q": q,
        "dspot_calibration_alarm_rate": rate,
        "note": "test1 is development/exploratory and is NOT reported here",
    }, "per_stream": {}, "pooled": {}, "distribution_shift": {}}

    # ── EVALUATION on untouched test streams ────────────────────────────────
    print(f"\n  Evaluating on {len(TEST_FILES)} untouched test streams\n")
    pooled = {k: {"y": [], "pred": [], "events": [], "offset": 0}
              for k in rules}
    calib_q99 = float(np.quantile(calib_scores, 0.99))

    for fname in TEST_FILES:
        df_t, y = load(root / fname)
        s = scorer.score(df_t)
        events = events_from_labels(y)
        normal = s[y == 0]
        shift = {
            "q99_ratio": float(np.quantile(normal, 0.99) / calib_q99),
            "wasserstein": float(wasserstein_distance(
                normal[::10], calib_scores[::10])),
            "n_rows": int(len(y)), "n_events": len(events),
            "contamination": float(y.mean()),
        }
        res["distribution_shift"][fname] = shift
        print(f"  ── {fname}: {len(y)} rows, {len(events)} attacks, "
              f"contamination {y.mean():.4f}, Q99/calib = "
              f"{shift['q99_ratio']:.2f}×")
        print(f"     {'rule':18} {'alarms':>9} {'FPR':>8} {'recall':>9} "
              f"{'F1':>8} {'event':>9} {'delay':>9}")
        res["per_stream"][fname] = {}
        for name, (rule, kw) in rules.items():
            tau = make_rule(rule, **kw).fit(calib_scores).apply(s)
            pred = (s > tau).astype(np.int8)
            m = evaluate(y, s, pred, events, offset=0)
            m.pop("per_type", None)
            ev_ci = event_bootstrap_ci(events, pred)
            f1_ci = block_bootstrap_ci(y, pred, f1_of)
            m["recall_event_ci"] = ev_ci
            m["f1_block_ci"] = f1_ci
            res["per_stream"][fname][name] = m
            print(f"     {name:18} {m['alarm_rate']:9.4f} {m['fpr']:8.4f} "
                  f"{m['recall']:9.3f} {m['f1']:8.3f} "
                  f"{m['recall_event']:9.3f} {m['mean_delay']:9.1f}")
            off = pooled[name]["offset"]
            pooled[name]["y"].append(y)
            pooled[name]["pred"].append(pred)
            pooled[name]["events"] += [
                {**e, "t0": e["t0"] + off, "t_end": e["t_end"] + off}
                for e in events]
            pooled[name]["offset"] = off + len(y)
        print()

    # ── POOLED ──────────────────────────────────────────────────────────────
    print(f"  Pooled across all {len(TEST_FILES)} streams")
    print(f"     {'rule':18} {'alarms':>9} {'FPR':>8} {'recall':>9} "
          f"{'F1':>8} {'event':>9} {'event CI':>18}")
    for name in rules:
        y = np.concatenate(pooled[name]["y"])
        pred = np.concatenate(pooled[name]["pred"])
        events = pooled[name]["events"]
        m = evaluate(y, np.zeros_like(y, dtype=float), pred, events, offset=0)
        m.pop("per_type", None)
        m.pop("pr_auc", None)
        m.pop("roc_auc", None)
        m["recall_event_ci"] = event_bootstrap_ci(events, pred)
        m["f1_block_ci"] = block_bootstrap_ci(y, pred, f1_of)
        res["pooled"][name] = m
        ci = m["recall_event_ci"]
        print(f"     {name:18} {m['alarm_rate']:9.4f} {m['fpr']:8.4f} "
              f"{m['recall']:9.3f} {m['f1']:8.3f} {m['recall_event']:9.3f} "
              f"[{ci['lo']:.3f}; {ci['hi']:.3f}]")

    # Budget compliance must be read off FPR, not the alarm rate. On a
    # contaminated stream the alarm rate also contains genuine detections: at
    # ~2.4 % contamination and ~0.5 recall, true positives alone add ~0.012 to
    # it, which is more than the whole budget. Judging "who overspent" by alarm
    # rate would penalise whichever rule detects more.
    print(f"\n  Budget compliance (target γ = {GAMMA:g}) — "
          "by FPR, not overall alarm rate")
    print(f"     {'rule':18} {'alarms':>9} {'alarms/γ':>10} "
          f"{'FPR':>8} {'FPR/γ':>8}")
    res["budget_compliance"] = {}
    for name in rules:
        m = res["pooled"][name]
        row = {"alarm_rate": m["alarm_rate"], "alarm_over_gamma": m["alarm_rate"] / GAMMA,
               "fpr": m["fpr"], "fpr_over_gamma": m["fpr"] / GAMMA}
        res["budget_compliance"][name] = row
        print(f"     {name:18} {row['alarm_rate']:9.4f} "
              f"{row['alarm_over_gamma']:10.2f} {row['fpr']:8.4f} "
              f"{row['fpr_over_gamma']:8.2f}")
    print("     (oracle_fixed targets overall alarm rate = γ on the stream,\n"
          "      so its FPR is naturally lower — a property of the\n"
          "      definition, not an advantage)")

    total_events = res["pooled"]["fixed"]["n_events"]
    res["total_attacks"] = int(total_events)
    print(f"\n  Total attacks evaluated: {total_events} "
          f"(vs 5 in exploratory {DEV_FILE})")

    rq = res["pooled"]["rolling_quantile"]
    ds = res["pooled"]["dspot"]
    res["verdict"] = {
        "rq_event_recall": rq["recall_event"], "dspot_event_recall": ds["recall_event"],
        "rq_f1": rq["f1"], "dspot_f1": ds["f1"],
        "rq_beats_dspot_event": bool(rq["recall_event"] > ds["recall_event"]),
        "ci_overlap": bool(rq["recall_event_ci"]["lo"] <= ds["recall_event_ci"]["hi"]
                           and ds["recall_event_ci"]["lo"] <= rq["recall_event_ci"]["hi"]),
    }
    print("\n" + "=" * 66)
    print(f"SUMMARY (event-wise recall, {total_events} attacks): "
          f"rolling quantile {rq['recall_event']:.3f} "
          f"[{rq['recall_event_ci']['lo']:.3f}, {rq['recall_event_ci']['hi']:.3f}]  "
          f"vs DSPOT {ds['recall_event']:.3f} "
          f"[{ds['recall_event_ci']['lo']:.3f}, {ds['recall_event_ci']['hi']:.3f}]")
    # Marginal CIs are reported as a description of each arm. They are NOT a
    # test of the difference between the arms — both rules are evaluated on the
    # same 45 attacks, so the difference is paired. That verdict belongs to E13.
    print(f"  (marginal CIs of each rule {'overlap' if res['verdict']['ci_overlap'] else 'do not overlap'} — "
          "descriptive only, NOT a test of difference)")
    print("  Paired verdict is computed by E13: exact McNemar test and block bootstrap.")
    print("  Distribution shift is descriptive only, not a confirmatory criterion.")
    print("=" * 66)

    res["wall_seconds"] = round(time.perf_counter() - t_start, 1)
    out = write_json(OUTPUTS / "31_hai_confirmatory.json", res)
    print(f"\nwritten: {out}")
if __name__ == "__main__":
    main()
