# -*- coding: utf-8 -*-
"""E16 — HAI: is the rolling quantile's deficit a property of ADAPTATION, or of
what this implementation lets into its window?

Why this block exists
---------------------
E14 found that on HAI the rolling quantile stays behind DSPOT even when forced
to the same realised FPR, and concluded that the remainder of the gap is real.
An independent design review asked what exactly is real. HAI attacks are
long (median 172 s at 1 Hz; almost every attack sample lies in an attack longer
than γ·W ≈ 28), and the plain rolling quantile pushes EVERY score into its
window — including the ones that have just raised an alarm. A long attack
therefore fills the window with high scores and drags τ up after itself.

The arms below differ ONLY in what enters the window. Scorer, streams, window
length and floor are shared:

  plain          every score enters          — the rule as studied (E14)
  clean_window   only NORMAL scores enter    — DIAGNOSTIC: reads the labels, so
                                               it is not deployable; it answers
                                               "what if attacks never got in?"
  skip_alarms    only non-alarm scores enter — the naive deployable fix
  guarded(c)     min(v, τ + c·(τ − median))  — the deployable guard of E15;
                 c = 0 is winsorising at τ

Status of the guarded arms: EXPLORATORY. E15's c grid was narrowed after the
HAI test files had been looked at with a range of c, so HAI cannot confirm any
choice of c. The whole range that was looked at is reported here, not only the
value E15 went on to select; c* = 0.25 was chosen on synthetic selection seeds.

Protocol (E14's, target FPR 0.01 — the project's main budget; E14 matched three
arms of four there, as it also did at 0.005): each deployable arm is calibrated on `train3` — attack-free, so its
alarm rate IS its FPR and no label is used — then frozen and evaluated on
`test2…test5`. `plain` and `clean_window` coincide on `train3` (it has no
attacks), so both use E14's calibrated level. DSPOT and the oracle are E14's
frozen arms, re-applied, not re-calibrated.

Reproduction check first: `plain`, DSPOT and the oracle must reproduce E14's
FPR, point-wise and event recall exactly; otherwise nothing is written.

Writes outputs/36_hai_window_guard.json.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from iotcps.config import WINDOW_ADAPTIVE
from iotcps.detectors import SlidingQuantile, make_rule
from iotcps.experiment import environment_meta
from iotcps.hai import TEST_FILES, events_from_labels, load, prepare
from iotcps.paths import OUTPUTS, console_utf8, ensure_dirs, write_json

_spec = importlib.util.spec_from_file_location(
    "e14", Path(__file__).resolve().parent / "18_hai_matched_fpr.py")
e14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e14)

console_utf8()
TARGET = 0.01
C_EXPLORED = (0.0, 0.05, 0.1, 0.25, 1.0, 2.0, 4.0)
C_STAR_E15 = 0.25
DIAGNOSTIC_ARMS = ("oracle", "clean_window")


def windowed(scores, warm, gamma, mode, y=None):
    """Rolling quantile whose window admits only some of the stream.

    Same seeding and floor as `AdaptiveThreshold`; `mode` decides what enters:
    "plain" everything, "clean" normal points only (labels), "skip" points that
    did not raise an alarm.
    """
    rule = make_rule("adaptive", gamma=gamma, window=WINDOW_ADAPTIVE).fit(warm)
    sq = SlidingQuantile(WINDOW_ADAPTIVE, 1.0 - gamma)
    for v in rule._seed:
        sq.push(float(v))
    floor = rule.tau_floor_
    out = np.empty(scores.shape[0])
    for t in range(scores.shape[0]):
        thr = max(sq.quantile(), floor)
        out[t] = thr
        v = float(scores[t])
        if mode == "clean" and y[t] != 0:
            continue
        if mode == "skip" and v > thr:
            continue
        sq.push(v)
    return out


def tau_for(arm, param, sc, calib, y=None):
    if arm == "plain":
        return make_rule("adaptive", gamma=param, window=WINDOW_ADAPTIVE).fit(calib).apply(sc)
    if arm == "clean_window":
        return windowed(sc, calib, param, "clean", y)
    if arm == "skip_alarms":
        return windowed(sc, calib, param, "skip")
    if arm.startswith("guarded|"):
        c = float(arm.split("|")[1])
        return make_rule("adaptive_guarded", gamma=param, window=WINDOW_ADAPTIVE,
                         c=c).fit(calib).apply(sc)
    if arm == "dspot":
        return e14._rule("dspot", param).fit(calib).apply(sc)
    raise ValueError(arm)


def calibrate(arm, calib, steps=6):
    """E14's proportional search, on train3 only (alarm rate = FPR there)."""
    p, hist = TARGET, []
    for _ in range(steps + 1):
        got = float((calib > tau_for(arm, p, calib, calib)).mean())
        hist.append({"param": p, "fpr": got})
        if not np.isfinite(got) or got <= 0 or abs(got - TARGET) < 0.03 * TARGET:
            break
        p = float(np.clip(p * TARGET / got, TARGET / 200.0, TARGET * 20.0))
    best = min(hist, key=lambda h: abs(h["fpr"] - TARGET))
    return best["param"], best["fpr"], hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/real/hai")
    ap.add_argument("--max-fit", type=int, default=250000)
    ap.add_argument("--max-calib", type=int, default=250000)
    args = ap.parse_args()
    ensure_dirs()
    root = Path(args.root)
    if not root.exists():
        raise SystemExit(f"Missing {root} — see README.md for dataset setup")
    ref = json.loads((OUTPUTS / "33_hai_matched_fpr.json").read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    print("E16 — HAI: isolating what enters the rolling-quantile window\n")
    prep = prepare(root, args.max_fit, args.max_calib)
    calib = prep["calib_scores"]

    # sanity: the masked loop in "plain" mode must BE the studied rule
    _g = ref["calibration"][f"rolling_quantile|{TARGET}"]["param"]
    _a = make_rule("adaptive", gamma=_g, window=WINDOW_ADAPTIVE).fit(calib).apply(calib[:20000])
    _b = windowed(calib[:20000], calib, _g, "plain")
    if not np.array_equal(_a, _b):
        raise SystemExit("windowed(plain) != AdaptiveThreshold — invalid diagnostic")

    print("1. Parameters: E14 for plain / clean_window / DSPOT; others calibrated on train3")
    params = {"plain": _g, "clean_window": _g,
              "dspot": ref["calibration"][f"dspot|{TARGET}"]["param"]}
    calib_log = {k: {"param": v, "source": "E14"} for k, v in params.items()}
    for arm in ["skip_alarms"] + [f"guarded|{c:g}" for c in C_EXPLORED]:
        p, got, hist = calibrate(arm, calib)
        params[arm] = p
        calib_log[arm] = {"param": p, "calib_fpr": got, "history": hist, "source": "train3"}
        print(f"   {arm:14} γ = {p:.5f}  (train3 FPR {got / TARGET:.2f}×)")

    streams = []
    for f in TEST_FILES:
        df, y = load(root / f)
        streams.append({"scores": prep["scorer"].score(df), "y": y.astype(int)})
    y_all = np.concatenate([s["y"] for s in streams])
    lens = np.array([e["length"] for s in streams for e in events_from_labels(s["y"])])

    arms = ["oracle", "plain", "clean_window", "skip_alarms"] + \
           [f"guarded|{c:g}" for c in C_EXPLORED] + ["dspot"]
    preds, hits, by_arm = {}, {}, {}
    print(f"\n2. test2..test5: {len(lens)} attacks, median length {np.median(lens):.0f} s")
    for arm in arms:
        parts, h = [], []
        for s in streams:
            sc, y = s["scores"], s["y"]
            if arm == "oracle":
                tau = np.full(sc.shape[0], float(np.quantile(sc[y == 0], 1.0 - TARGET)))
            else:
                tau = tau_for(arm, params[arm], sc, calib, y)
            pred = (sc > tau).astype(np.int8)
            parts.append(pred)
            h.extend(e14.eventwise(y, pred)[1])
        preds[arm], hits[arm] = np.concatenate(parts), h
        m = e14.point_metrics(y_all, preds[arm])
        m["recall_event"] = float(np.mean(h))
        m["fpr_ratio"] = m["fpr"] / TARGET
        m["matched"] = bool(e14.TOL_LO <= m["fpr_ratio"] <= e14.TOL_HI)
        by_arm[arm] = m
        print(f"   {arm:14} FPR {m['fpr_ratio']:5.2f}×  pointwise {m['recall']:.3f}  "
              f"F1 {m['f1']:.3f}  event {m['recall_event']:.3f}")

    # ── reproduction check against E14 ───────────────────────────────────────
    bad = []
    for arm, old in (("plain", "rolling_quantile"), ("dspot", "dspot"), ("oracle", "oracle")):
        for k in ("fpr", "recall", "recall_event", "f1"):
            a, b = by_arm[arm][k], ref["by_target"][str(TARGET)][old][k]
            if abs(a - b) > 1e-12:
                bad.append(f"{arm}.{k}: E14 {b} → got {a}")
    if bad:
        print("\nFAILED TO REPRODUCE E14:\n   " + "\n   ".join(bad))
        sys.exit(1)
    print("\n   reproduction: plain, DSPOT, and oracle match E14 within 1e-12")

    print("\n3. Each arm vs DSPOT (paired block bootstrap; exact attack test)")
    paired = {}
    for arm in arms:
        if arm == "dspot":
            continue
        d = [a - b for a, b in zip(hits[arm], hits["dspot"])]
        ev = e14.mcnemar_exact(d)
        ev["delta"] = float(np.mean(hits[arm]) - np.mean(hits["dspot"]))
        pw = e14.block_bootstrap_paired(
            y_all, preds[arm], preds["dspot"],
            lambda yy, pp: e14.point_metrics(yy, pp)["recall"])
        paired[arm] = {"event": ev, "pointwise_recall": pw,
                       "both_matched": bool(by_arm[arm]["matched"] and by_arm["dspot"]["matched"])}
        print(f"   {arm:14} pointwise Δ = {pw['diff']:+.3f} [{pw['lo']:+.3f}, {pw['hi']:+.3f}]"
              f"{' *' if pw['significant'] else '  '}  event Δ = {ev['delta']:+.3f} "
              f"(p = {ev['p_value']:.3f})" + ("" if paired[arm]["both_matched"]
                                              else "   WARNING: unmatched"))

    res = {"meta": environment_meta(), "target_fpr": TARGET,
           "tolerance": [e14.TOL_LO, e14.TOL_HI],
           "c_explored": list(C_EXPLORED), "c_star_e15": C_STAR_E15,
           "diagnostic_arms": list(DIAGNOSTIC_ARMS),
           "exploratory_arms": [f"guarded|{c:g}" for c in C_EXPLORED],
           "attack_lengths": {"n": int(len(lens)), "median": float(np.median(lens)),
                              "min": int(lens.min()), "max": int(lens.max())},
           "calibration": calib_log, "by_arm": by_arm, "vs_dspot": paired,
           "reproduces_e14": True, "wall_seconds": round(time.perf_counter() - t0, 1)}
    write_json(OUTPUTS / "36_hai_window_guard.json", res)
    print(f"\nwritten: {OUTPUTS / '36_hai_window_guard.json'}")


if __name__ == "__main__":
    main()
