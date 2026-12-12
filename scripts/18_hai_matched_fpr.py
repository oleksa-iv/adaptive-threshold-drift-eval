# -*- coding: utf-8 -*-
"""E14 — the E12 protocol on real data: compare at equal REALISED FPR on HAI.

Why this block exists
---------------------
The HAI evaluation (E11/E13) compared the rules at the same NOMINAL level: the
rolling quantile simply got γ = 0.01 and DSPOT got a `q` calibrated to an alarm
RATE. Measured, the rolling quantile runs at 0.76× of γ — outside the [0.9; 1.1]
band this project declared to be the criterion for a matched comparison in E12.
DSPOT, with the current SPOT, runs at 0.99×. So the E11/E13 comparison is
unmatched on the rolling quantile's side: it spends a quarter less budget, and
part of its deficit may be exactly that.

(An earlier version of this docstring said DSPOT ran at 0.85×, i.e. that BOTH
rules were out of band. That figure came from the SPOT version with the
peak-buffer error withdrawn on 23.09; E11/E13 were not re-run after the fix, so
this block's motivation rested on a stale artefact. This block itself was run
with the corrected SPOT and is unaffected.)

This block removes it, using the same protocol as E12:

  calibrate   on `train3` — attack-free, so its alarm rate IS its FPR, and no
              label is needed to calibrate against a target FPR
  freeze      the internal parameter of each rule
  evaluate    on `test2…test5` — untouched, 45 attacks
  match       a target counts as matched when realised/target FPR ∈ [0.9; 1.1]

Three targets, as in E12: FPR ∈ {0.005, 0.01, 0.02}.

Arms
----
  oracle             constant threshold at EXACTLY the target FPR, taken from
                     the normal points of the evaluation streams. Uses labels,
                     so it is not deployable — it is the strongest possible
                     constant-threshold control, identical in role to E12's
                     `oracle` arm (NOT `oracle_fixed`, which does not read
                     labels and targets an alarm rate instead).
  rolling_quantile   its quantile level calibrated on `train3`, then frozen.
  dspot              its `q` calibrated on `train3`, then frozen.

Nothing about the frozen split changes: the scorer, the channel filter and the
fit data all come from `iotcps.hai`, shared with E11 and E13.

Writes outputs/33_hai_matched_fpr.json and figures/fig16_hai_matched_fpr.png.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import stats

from iotcps.config import (
    DSPOT_DEPTH, SPOT_LEVEL, SPOT_REFIT_EVERY, WINDOW_ADAPTIVE,
)
from iotcps.detectors import make_rule
from iotcps.experiment import environment_meta
from iotcps.hai import TEST_FILES, events_from_labels, load, prepare
from iotcps.paths import OUTPUTS, console_utf8, ensure_dirs, write_json

console_utf8()

TARGETS = (0.005, 0.01, 0.02)
TOL_LO, TOL_HI = 0.9, 1.1
RULES = ("oracle", "rolling_quantile", "rq_forced", "dspot")

# `rq_forced` is a DIAGNOSTIC arm, not a method. The rolling quantile calibrated
# on clean data lands at ~0.73x of its target on the contaminated test streams,
# so comparing it against arms running at 1.00x conflates "worse detector" with
# "spends less budget". This arm rescales its quantile level until the realised
# FPR ON THE EVALUATION STREAMS hits the target. That uses the evaluation data,
# so it is NOT deployable - exactly like `oracle`, and reported as such. Its
# only job is to answer: is the rolling quantile behind because it is worse, or
# because it is quieter?
DIAGNOSTIC_ARMS = ("oracle", "rq_forced")
BLOCK_LEN = 600          # 10 min at 1 Hz — longer than any HAI attack


def _rule(name, param):
    if name == "rolling_quantile":
        return make_rule("adaptive", gamma=param, window=WINDOW_ADAPTIVE)
    return make_rule("dspot", gamma=param, level=SPOT_LEVEL, depth=DSPOT_DEPTH,
                     refit_every=SPOT_REFIT_EVERY)


def calibrate(name, calib_scores, target, steps=6):
    """Find the internal parameter that hits `target` FPR on the calib stream.

    `train3` contains no attacks, so every alarm there is a false alarm and the
    alarm rate IS the FPR. No label is used, and no test file is touched.
    """
    param, hist = float(target), []
    for _ in range(steps + 1):
        tau = _rule(name, param).fit(calib_scores).apply(calib_scores)
        got = float((calib_scores > tau).mean())
        hist.append({"param": param, "fpr": got})
        if not np.isfinite(got) or got <= 0:
            break
        if abs(got - target) < 0.03 * target:
            break
        param = float(np.clip(param * (target / got), target / 200.0,
                              target * 20.0))
    best = min(hist, key=lambda r: abs(r["fpr"] - target))
    return best["param"], best["fpr"], hist


def eventwise(y, pred, offset=0):
    """Fraction of labelled attacks with at least one alarm inside them."""
    ev = events_from_labels(y, offset)
    hit = [int(pred[e["t0"] - offset:e["t_end"] - offset].any()) for e in ev]
    return ev, hit


def point_metrics(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    return {"fpr": fp / (fp + tn) if fp + tn else 0.0,
            "alarm_rate": (tp + fp) / len(y),
            "recall": rec, "precision": prec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def block_bootstrap_paired(y, pa, pb, fn, n_boot=500, block=BLOCK_LEN, seed=17):
    """CI for fn(a) − fn(b) with both rules scored on the SAME resample.

    Blocks, not individual samples: neighbouring seconds of a 1 Hz plant are
    nowhere near independent, and an iid bootstrap would give intervals several
    times too narrow.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    n_blocks = max(1, n // block)
    starts = np.arange(0, max(1, n - block + 1))
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, min(s + block, n))
                              for s in rng.choice(starts, n_blocks)])
        diffs.append(fn(y[idx], pa[idx]) - fn(y[idx], pb[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(np.mean(diffs)), "lo": float(lo), "hi": float(hi),
            "n_boot": n_boot, "block": block,
            "significant": bool(lo > 0 or hi < 0)}


def mcnemar_exact(d):
    b = int(sum(1 for v in d if v > 0))
    c = int(sum(1 for v in d if v < 0))
    n = b + c
    p = 1.0 if n == 0 else float(stats.binomtest(b, n, 0.5).pvalue)
    return {"only_a": b, "only_b": c, "n_discordant": n, "p_value": p,
            "significant": bool(p < 0.05)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real/hai")
    ap.add_argument("--max-fit", type=int, default=250000)
    ap.add_argument("--max-calib", type=int, default=250000)
    args = ap.parse_args()
    ensure_dirs()
    root = Path(args.root)
    if not root.exists():
        raise SystemExit(f"Missing {root} — see README.md for dataset setup")

    t0 = time.perf_counter()
    print("E14 — matched-FPR protocol on real data (HAI 21.03)\n")
    prep = prepare(root, args.max_fit, args.max_calib)
    calib = prep["calib_scores"]
    print(f"  fit {prep['n_fit']} rows, {len(prep['channels'])} of "
          f"{prep['n_channels_total']} channels; calibration {len(calib)} rows "
          "(train3, normal only)")

    print("\n1. Calibrating both rules on train3 to target FPR")
    params, calib_log = {}, {}
    for target in TARGETS:
        params[target] = {}
        for name in ("rolling_quantile", "dspot"):
            p, got, hist = calibrate(name, calib, target)
            params[target][name] = p
            calib_log[f"{name}|{target}"] = {"param": p, "calib_fpr": got,
                                             "history": hist}
            print(f"   target {target:<6g} {name:17} param = {p:.5f} "
                  f"(calib FPR {got:.5f}, {got / target:.2f}×)")

    print("\n2. Evaluating on test2..test5 (45 attacks, held-out)")
    streams = []
    for f in TEST_FILES:
        df, y = load(root / f)
        streams.append({"file": f, "scores": prep["scorer"].score(df),
                        "y": y.astype(int)})
        print(f"   {f}: {len(y)} samples, {int(y.sum())} anomalous")

    y_all = np.concatenate([s["y"] for s in streams])

    print("\n2b. Diagnostic arm `rq_forced`: rolling quantile matched to "
          "target ON TEST")
    print("    (uses test streams — non-deployable, like oracle)")
    forced, forced_log = {}, {}

    def _rq_test_fpr(param):
        num = den = 0
        for s in streams:
            sc, y = s["scores"], s["y"]
            tau = _rule("rolling_quantile", param).fit(calib).apply(sc)
            num += int((sc[y == 0] > tau[y == 0]).sum())
            den += int((y == 0).sum())
        return num / den if den else 0.0

    for target in TARGETS:
        param, hist = params[target]["rolling_quantile"], []
        for _ in range(5):
            got = _rq_test_fpr(param)
            hist.append({"param": float(param), "fpr": got})
            if not np.isfinite(got) or got <= 0 or abs(got - target) < 0.03 * target:
                break
            param = float(np.clip(param * (target / got), target / 200.0,
                                  target * 20.0))
        best = min(hist, key=lambda r: abs(r["fpr"] - target))
        forced[target] = best["param"]
        forced_log[str(target)] = {"param": best["param"],
                                   "test_fpr": best["fpr"], "history": hist}
        print(f"   target {target:<6g} param = {best['param']:.5f} "
              f"(test FPR {best['fpr']:.5f}, {best['fpr'] / target:.2f}×)")

    res = {"meta": environment_meta(), "targets": list(TARGETS),
           "tolerance": [TOL_LO, TOL_HI], "calibration": calib_log,
           "forced_calibration": forced_log,
           "diagnostic_arms": list(DIAGNOSTIC_ARMS),
           "protocol": {"fit_files": list(prep.get("fit_files", [])) or None,
                        "calibration_file": "train3.csv.gz",
                        "test_files": list(TEST_FILES),
                        "n_channels": len(prep["channels"]),
                        "window": WINDOW_ADAPTIVE},
           "by_target": {}, "paired": {}}

    for target in TARGETS:
        print(f"\n--- target FPR {target:g} ---")
        preds, per_attack = {}, {}
        for name in RULES:
            pred_parts, hits = [], []
            for s in streams:
                sc, y = s["scores"], s["y"]
                if name == "oracle":
                    # label-using control: exact target FPR on the normal points
                    tau = np.full(sc.shape[0],
                                  float(np.quantile(sc[y == 0], 1.0 - target)))
                elif name == "rq_forced":
                    tau = (_rule("rolling_quantile", forced[target])
                           .fit(calib).apply(sc))
                else:
                    tau = _rule(name, params[target][name]).fit(calib).apply(sc)
                pred = (sc > tau).astype(np.int8)
                pred_parts.append(pred)
                _, hit = eventwise(y, pred)
                hits.extend(hit)
            preds[name] = np.concatenate(pred_parts)
            per_attack[name] = hits

        for name in RULES:
            m = point_metrics(y_all, preds[name])
            m["recall_event"] = float(np.mean(per_attack[name]))
            m["n_attacks"] = len(per_attack[name])
            m["fpr_ratio"] = m["fpr"] / target
            m["matched"] = bool(TOL_LO <= m["fpr_ratio"] <= TOL_HI)
            res["by_target"].setdefault(str(target), {})[name] = m
            print(f"   {name:17} FPR {m['fpr']:.5f} ({m['fpr_ratio']:.2f}×) "
                  f"{'matched' if m['matched'] else 'UNMATCHED':13} "
                  f"pointwise {m['recall']:.3f}  F1 {m['f1']:.3f}  "
                  f"event {m['recall_event']:.3f}")

        pair = {}
        for a, b in (("rolling_quantile", "oracle"),
                     ("rolling_quantile", "dspot"),
                     ("rq_forced", "dspot"),
                     ("rq_forced", "oracle")):
            d = [x - y for x, y in zip(per_attack[a], per_attack[b])]
            ev = mcnemar_exact(d)
            ev["delta"] = float(np.mean(per_attack[a]) - np.mean(per_attack[b]))
            pw = {}
            for metric, fn in (
                ("recall", lambda yy, pp: point_metrics(yy, pp)["recall"]),
                ("f1", lambda yy, pp: point_metrics(yy, pp)["f1"]),
            ):
                pw[metric] = block_bootstrap_paired(
                    y_all, preds[a], preds[b], fn)
            both = (res["by_target"][str(target)][a]["matched"]
                    and res["by_target"][str(target)][b]["matched"])
            pair[f"{a}_vs_{b}"] = {"event": ev, "pointwise": pw,
                                   "both_matched": bool(both)}
            print(f"   {a} vs {b}: event Δ = {ev['delta']:+.3f} "
                  f"(p = {ev['p_value']:.3f}, discordant {ev['n_discordant']}), "
                  f"pointwise Δ = {pw['recall']['diff']:+.3f} "
                  f"[{pw['recall']['lo']:+.3f}, {pw['recall']['hi']:+.3f}]"
                  + ("" if both else "   WARNING: cell UNMATCHED"))
        res["paired"][str(target)] = pair

    # ── verdict ─────────────────────────────────────────────────────────────
    matched = [(t, n) for t in TARGETS for n in RULES
               if res["by_target"][str(t)][n]["matched"]]
    full = [t for t in TARGETS
            if all(res["by_target"][str(t)][n]["matched"] for n in RULES)]
    res["summary"] = {
        "matched_arms": len(matched), "total_arms": len(TARGETS) * len(RULES),
        "fully_matched_targets": [float(t) for t in full],
    }
    print("\n" + "=" * 66)
    print(f"Matched {len(matched)} of {len(TARGETS) * len(RULES)} arms; "
          f"fully matched targets: {len(full)} of {len(TARGETS)}")
    if full:
        t = full[0]
        rq = res["by_target"][str(t)]["rolling_quantile"]
        orc = res["by_target"][str(t)]["oracle"]
        ds = res["by_target"][str(t)]["dspot"]
        print(f"At target {t:g}: event-wise recall — oracle {orc['recall_event']:.3f}, "
              f"RQ {rq['recall_event']:.3f}, DSPOT {ds['recall_event']:.3f}")
    else:
        print("NO target is fully matched — comparison on HAI remains "
              "unmatched and must be reported accordingly.")
    print("=" * 66)

    res["wall_seconds"] = round(time.perf_counter() - t0, 1)
    out = OUTPUTS / "33_hai_matched_fpr.json"
    write_json(out, res)
    print(f"\nwritten: {out}")
if __name__ == "__main__":
    main()
