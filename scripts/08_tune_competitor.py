# -*- coding: utf-8 -*-
"""Fix DSPOT's hyperparameters on TUNING seeds — fair treatment for the competitor.

Runs on TUNING_SEEDS (9000+) only. Its numbers never appear in the paper; the
outcome is two constants written into src/iotcps/config.py.

Two things are being settled, and both matter for the comparison to be honest:

1. `depth` — the moving-average window of DSPOT's drift model. Chosen to
   maximise event recall on tuning seeds, i.e. the competitor gets its best
   configuration rather than a default that happens to flatter us.

2. `q` — SPOT's target exceedance probability. Out of the box, q = γ does NOT
   produce a realised alarm rate of γ: EVT extrapolation overshoots, measured
   here at roughly 1.7× on stationary Gaussian noise. Since the whole study
   compares methods AT A MATCHED ALARM BUDGET, leaving that uncorrected would
   hand DSPOT extra recall bought with extra false alarms. `q` is therefore
   calibrated on tuning seeds so the realised rate lands on γ.

Run from the project root.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from iotcps.config import GAMMA, SPOT_LEVEL, Scenario, TUNING_SEEDS
from iotcps.detectors import make_scorer
from iotcps.experiment import build_stream
from iotcps.features import extract
from iotcps.metrics import eventwise, pointwise
from iotcps.paths import OUTPUTS, console_utf8, ensure_dirs, write_json
from iotcps.spot import SPOT

console_utf8()

SEEDS = TUNING_SEEDS[:4]
DRIFTS = (0.0, 1.5, 4.0)
DEPTHS = (100, 450, 1440, 2880)
SCORER = "hybrid"


def score_streams():
    """Anomaly scores + labels for every (drift, seed) — computed once."""
    cache = {}
    for g in DRIFTS:
        sc = Scenario(drift_magnitude=g, contamination=0.02)
        for seed in SEEDS:
            d = build_stream(sc, seed)
            f = extract(d["x"][:sc.n_warm], d["x"][sc.n_warm:])
            s = make_scorer(SCORER, seed=seed).fit(f["phi_warm"], f["resid_warm"])
            cache[(g, seed)] = {
                "warm": s.warm_scores_,
                "stream": s.score(f["phi_stream"], f["resid_stream"]),
                "y": d["y"][sc.n_warm:], "events": d["events"],
                "n_warm": sc.n_warm,
            }
        print(f"  scored g={g:g} ({len(SEEDS)} seeds)", flush=True)
    return cache


def run_dspot(cache, depth, q):
    """Mean realised alarm rate, FPR and event recall over the tuning seeds."""
    rates, fprs, recalls = [], [], []
    for (g, seed), c in cache.items():
        tau = SPOT(q=q, level=SPOT_LEVEL, depth=depth).fit(c["warm"]).run(c["stream"])
        pred = (c["stream"] > tau).astype(np.int8)
        m = pointwise(c["y"], pred)
        e = eventwise(c["events"], pred, offset=c["n_warm"])
        rates.append(m["alarm_rate"])
        fprs.append(m["fpr"])
        recalls.append(e["recall_event"])
    return (float(np.mean(rates)), float(np.mean(fprs)),
            float(np.nanmean(recalls)))


def calibrate_q(cache, depth, target=GAMMA, steps=3):
    """Pick q so the mean realised alarm rate lands on `target`.

    Proportional correction rather than bisection: the realised rate is close
    to monotone and roughly proportional in q, so q ← q·(target/rate) converges
    in two or three evaluations. Bisecting to the same tolerance cost ~12
    evaluations per depth, which is 40 minutes of DSPOT for no extra accuracy.
    """
    q = target
    rate, _, _ = run_dspot(cache, depth, q)
    for _ in range(steps):
        if rate <= 0 or abs(rate - target) < 0.05 * target:
            break
        q = float(np.clip(q * (target / rate), target / 50.0, target * 5.0))
        rate, _, _ = run_dspot(cache, depth, q)
    return float(q), float(rate)


def main() -> None:
    ensure_dirs()
    print("DSPOT tuning on TUNING seeds (excluded from reported evaluation)\n")
    print(f"seeds {SEEDS[0]}..{SEEDS[-1]}, drift {DRIFTS}, scorer {SCORER}\n")
    cache = score_streams()

    print(f"\n1. Realized alarm rate at nominal q = γ = {GAMMA:g} "
          "(uncalibrated)")
    out = {"seeds": list(SEEDS), "drifts": list(DRIFTS), "scorer": SCORER,
           "gamma": GAMMA, "uncalibrated": {}, "calibrated": {}}
    for depth in DEPTHS:
        rate, fpr, rec = run_dspot(cache, depth, GAMMA)
        out["uncalibrated"][str(depth)] = {
            "alarm_rate": rate, "fpr": fpr, "recall_event": rec,
            "overshoot": rate / GAMMA}
        print(f"   depth {depth:5d}: rate {rate:.4f} "
              f"({rate / GAMMA:.2f}× target)  FPR {fpr:.4f}  "
              f"recall {rec:.3f}")

    print("\n2. Calibrating q to budget γ, then selecting depth by recall")
    best = None
    for depth in DEPTHS:
        q, _ = calibrate_q(cache, depth)
        rate, fpr, rec = run_dspot(cache, depth, q)
        out["calibrated"][str(depth)] = {
            "q": q, "alarm_rate": rate, "fpr": fpr, "recall_event": rec}
        print(f"   depth {depth:5d}: q = {q:.5f} → rate {rate:.4f}  "
              f"FPR {fpr:.4f}  recall {rec:.3f}")
        if best is None or rec > best[2]:
            best = (depth, q, rec)

    out["chosen"] = {"depth": best[0], "q": best[1], "recall_event": best[2]}
    print(f"\nSelected: DSPOT_DEPTH = {best[0]}, DSPOT_Q = {best[1]:.5f} "
          f"(tuning recall {best[2]:.3f})")
    print("Freeze these values in src/iotcps/config.py without further changes.")
    write_json(OUTPUTS / "21_competitor_tuning.json", out)
    print(f"written: {OUTPUTS / '21_competitor_tuning.json'}")


if __name__ == "__main__":
    main()
