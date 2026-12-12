# -*- coding: utf-8 -*-
"""E13 — proper paired tests for HAI. No new dataset, no new protocol.

E11 reported event recall for each rule with its own bootstrap interval and
observed that the intervals overlap. **Overlapping confidence intervals are not
a test of a difference.** Two methods evaluated on the SAME 45 attacks are
paired, and the paired difference can be far better determined than either
marginal interval suggests — or far worse.

So the comparison is redone properly, on exactly the protocol E11 froze:

  event recall  per attack i, d_i = 1{RQ detects} − 1{DSPOT detects}
                → McNemar / exact binomial on the discordant attacks
                → paired bootstrap CI for ΔRecall_event, resampling ATTACKS

  point-wise    paired BLOCK bootstrap over contiguous time blocks, evaluating
                both rules on the identical resampled index. An iid bootstrap
                over individual seconds of a 1 Hz control system treats ~600
                correlated samples as independent and reports intervals several
                times too narrow.

Writes outputs/32_hai_paired.json and figures/fig15_hai_paired.png.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import stats

from iotcps.config import (
    DSPOT_DEPTH, GAMMA, SPOT_LEVEL, SPOT_REFIT_EVERY, WINDOW_ADAPTIVE,
)
from iotcps.detectors import make_rule
from iotcps.experiment import environment_meta
from iotcps.hai import (
    CALIB_FILE, DEV_FILE, FIT_FILES, TEST_FILES, events_from_labels, load,
    prepare,
)
from iotcps.paths import DATA_REAL, OUTPUTS, console_utf8, ensure_dirs, write_json

console_utf8()

N_BOOT = 10000
BLOCK_LEN = 600          # 10 min at 1 Hz — longer than any HAI attack
RULES = ("rolling_quantile", "dspot")


def mcnemar_exact(d: np.ndarray) -> dict:
    """Exact paired test on the discordant attacks.

    b = attacks only RQ caught, c = attacks only DSPOT caught. Under the null
    each discordant attack is a fair coin, so b ~ Binom(b + c, 1/2) exactly —
    which is what to use here, because b + c is small.
    """
    b = int(np.sum(d > 0))
    c = int(np.sum(d < 0))
    n_disc = b + c
    if n_disc == 0:
        return {"b_only_rq": 0, "c_only_dspot": 0, "n_discordant": 0,
                "p_value": 1.0, "test": "exact binomial",
                "note": "no discordant attacks — both methods agreed completely"}
    p = float(stats.binomtest(b, n_disc, 0.5).pvalue)
    return {"b_only_rq": b, "c_only_dspot": c, "n_discordant": n_disc,
            "p_value": p, "test": "exact binomial (McNemar)",
            "significant": bool(p < 0.05)}


def paired_bootstrap_events(d: np.ndarray, n_boot: int = N_BOOT,
                            seed: int = 31) -> dict:
    """CI for ΔRecall_event, resampling attacks — the unit of analysis."""
    if d.size == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.Generator(np.random.PCG64(seed))
    boot = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "n_events": int(d.size)}


def paired_block_bootstrap(y: np.ndarray, pa: np.ndarray, pb: np.ndarray,
                           fn, n_boot: int = 500, block: int = BLOCK_LEN,
                           seed: int = 37) -> dict:
    """CI for the paired difference of a point-wise metric.

    Both rules are evaluated on the SAME resampled indices, so the pairing is
    preserved; blocks are contiguous, so the serial dependence of 1 Hz process
    data is not destroyed.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(y)
    n_blocks = max(1, n // block)
    starts = np.arange(0, max(1, n - block + 1))
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, min(s + block, n))
                              for s in rng.choice(starts, n_blocks)])
        v = fn(y[idx], pa[idx]) - fn(y[idx], pb[idx])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan")}
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"diff": float(fn(y, pa) - fn(y, pb)), "lo": float(lo),
            "hi": float(hi), "n_boot": len(vals), "block": block}


def f1_of(y, p):
    tp = float(np.sum((y == 1) & (p == 1)))
    fp = float(np.sum((y == 0) & (p == 1)))
    fn_ = float(np.sum((y == 1) & (p == 0)))
    return 2 * tp / (2 * tp + fp + fn_) if (2 * tp + fp + fn_) > 0 else 0.0


def recall_of(y, p):
    pos = float(np.sum(y == 1))
    return float(np.sum((y == 1) & (p == 1))) / pos if pos else float("nan")


def fpr_of(y, p):
    neg = float(np.sum(y == 0))
    return float(np.sum((y == 0) & (p == 1))) / neg if neg else float("nan")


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
        return

    print("E13 — paired tests on HAI (same frozen protocol, "
          "no new data tuning)\n")
    prep = prepare(root, args.max_fit, args.max_calib)
    scorer, calib = prep["scorer"], prep["calib_scores"]
    print(f"  fit {prep['n_fit']} rows, {len(prep['channels'])} of "
          f"{prep['n_channels_total']} channels; calibration {len(calib)} rows")

    # DSPOT q calibrated on the calibration stream, no attack labels
    q, rate = GAMMA, None
    for _ in range(5):
        tau = make_rule("dspot", gamma=q, level=SPOT_LEVEL, depth=DSPOT_DEPTH,
                        refit_every=SPOT_REFIT_EVERY).fit(calib).apply(calib)
        rate = float((calib > tau).mean())
        if rate <= 0 or abs(rate - GAMMA) < 0.05 * GAMMA:
            break
        q = float(np.clip(q * (GAMMA / rate), GAMMA / 100, GAMMA * 5))
    print(f"  DSPOT q = {q:.5f} (calibration alarm rate {rate:.4f})")

    specs = {
        "rolling_quantile": ("adaptive", {"gamma": GAMMA,
                                          "window": WINDOW_ADAPTIVE}),
        "dspot": ("dspot", {"gamma": q, "level": SPOT_LEVEL,
                            "depth": DSPOT_DEPTH,
                            "refit_every": SPOT_REFIT_EVERY}),
    }

    ys, preds = [], {k: [] for k in RULES}
    per_attack = {k: [] for k in RULES}
    per_stream = {}
    for fname in TEST_FILES:
        df_t, y = load(root / fname)
        s = scorer.score(df_t)
        events = events_from_labels(y)
        ys.append(y)
        hits = {}
        for name, (rule, kw) in specs.items():
            tau = make_rule(rule, **kw).fit(calib).apply(s)
            pred = (s > tau).astype(np.int8)
            preds[name].append(pred)
            h = np.array([1.0 if pred[e["t0"]:e["t_end"]].any() else 0.0
                          for e in events])
            per_attack[name].append(h)
            hits[name] = h
        per_stream[fname] = {
            "n_events": len(events),
            **{f"{k}_event_recall": float(hits[k].mean()) for k in RULES}}
        print(f"  {fname:16} attacks {len(events):3d}  "
              + "  ".join(f"{k} {hits[k].mean():.3f}" for k in RULES))

    y = np.concatenate(ys)
    pa = np.concatenate(preds["rolling_quantile"])
    pb = np.concatenate(preds["dspot"])
    ha = np.concatenate(per_attack["rolling_quantile"])
    hb = np.concatenate(per_attack["dspot"])
    d = ha - hb

    res = {"meta": environment_meta(), "protocol": {
        "fit_files": list(FIT_FILES), "calibration_file": CALIB_FILE,
        "test_files": list(TEST_FILES), "development_file": DEV_FILE,
        "gamma": GAMMA, "dspot_q": q, "rq_window": WINDOW_ADAPTIVE},
        "per_stream": per_stream, "n_attacks": int(d.size)}

    # ── event recall: exact paired test ────────────────────────────────────
    print(f"\n  Event-wise recall across {d.size} attacks "
          f"(RQ {ha.mean():.3f} vs DSPOT {hb.mean():.3f})")
    mc = mcnemar_exact(d)
    bt = paired_bootstrap_events(d)
    res["event_recall"] = {"rq": float(ha.mean()), "dspot": float(hb.mean()),
                           "mcnemar": mc, "paired_bootstrap": bt}
    print(f"    discordant attacks: {mc['n_discordant']} "
          f"(RQ only {mc['b_only_rq']}, DSPOT only {mc['c_only_dspot']})")
    print(f"    exact paired test: p = {mc['p_value']:.4f} → "
          f"{'significant' if mc.get('significant') else 'NOT significant'}")
    print(f"    paired attack bootstrap: Δ = {bt['diff']:+.3f} "
          f"[{bt['lo']:+.3f}, {bt['hi']:+.3f}]")

    # ── pointwise: paired block bootstrap ──────────────────────────────────
    print("\n  Pointwise metrics — paired BLOCK bootstrap "
          f"(block {BLOCK_LEN} s)")
    res["pointwise"] = {}
    for label, fn in (("recall", recall_of), ("f1", f1_of), ("fpr", fpr_of)):
        r = paired_block_bootstrap(y, pa, pb, fn)
        res["pointwise"][label] = {
            "rq": float(fn(y, pa)), "dspot": float(fn(y, pb)), **r,
            "significant": bool(np.isfinite(r["lo"]) and (r["lo"] > 0 or r["hi"] < 0))}
        e = res["pointwise"][label]
        print(f"    {label:8} RQ {e['rq']:.4f}  DSPOT {e['dspot']:.4f}  "
              f"Δ = {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] → "
              f"{'significant' if e['significant'] else 'NOT significant'}")

    # ── verdict ────────────────────────────────────────────────────────────
    ev_sig = bool(mc.get("significant"))
    pt_sig = res["pointwise"]["recall"]["significant"]
    res["verdict"] = {
        "event_recall_differs": ev_sig,
        "point_recall_differs": pt_sig,
        "point_recall_favours": ("dspot"
                                 if res["pointwise"]["recall"]["diff"] < 0
                                 else "rolling_quantile"),
    }
    print("\n" + "=" * 66)
    print(f"Event-wise recall: difference is {'SIGNIFICANT' if ev_sig else 'not significant'} "
          f"(exact test, {mc['n_discordant']} discordant attacks)")
    print(f"Pointwise recall: difference is "
          f"{'SIGNIFICANT' if pt_sig else 'not significant'}"
          + (f", favoring {res['verdict']['point_recall_favours']}"
             if pt_sig else ""))
    print("Marginal CI overlap is NOT used as a test of difference.")
    print("=" * 66)

    out = write_json(OUTPUTS / "32_hai_paired.json", res)
    print(f"\nwritten: {out}")
if __name__ == "__main__":
    main()
