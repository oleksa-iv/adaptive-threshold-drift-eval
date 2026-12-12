# -*- coding: utf-8 -*-
"""E15/E15b — the POINT-WISE view, with the parameters E15 already froze.

E15 reports event recall, where one alarm anywhere inside an event is enough.
That metric favours a rule which fires early and then goes quiet, and the gap
between the two views is large: in E12 at g = 6 the event-recall benefit of the
rolling quantile over the oracle is +0.133, the point-wise one only +0.050.
With long anomalies the distinction matters more, not less — a long event
offers many samples to miss after the first detection.

No re-calibration: the calibrated parameter of every rule is read back from the
E15 / E15b artefact and applied unchanged, so this block cannot quietly retune
anything. It only re-scores the same reporting seeds under a second metric.

Reproduction check first: the event-recall differences recomputed here must
equal the ones E15 saved (same streams, same frozen parameters, same seeded
bootstrap). If they do not, the frozen parameters do not describe what E15 ran,
and the script stops before writing anything.

Families for BH-FDR are the same as in E15: one family per artefact and metric
(3 rules × 6 cells = 18 comparisons), so the event-recall flags reproduce too.

Direct contrasts. "Rule A beats the oracle and rule B does not" is two marginal
statements, not a comparison of A with B — the same trap as reading overlapping
CIs, which E13 retired. So the two comparisons the interpretation needs are
tested directly, paired over seeds, each as its own BH family (6 cells) per
artefact and metric:
  rq_guarded − rq   does protecting the window change anything?
  dspot − rq        is the competitor better where the plain rule loses?
A contrast is reported as matched only when BOTH of its arms are in band.

Per-seed values are saved, so later questions need no re-run.

Reads  outputs/34_long_anomalies.json, outputs/34_long_anomalies_strong.json
Writes outputs/35_long_anomalies_pointwise.json, figures/fig18_long_anomalies_pointwise.png
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import importlib.util

import numpy as np
from scipy import stats

from iotcps.config import BOOTSTRAP_REPLICATES, REPORT_SEEDS, Scenario
from iotcps.experiment import score_once
from iotcps.metrics import bh_fdr, evaluate, paired_bootstrap
from iotcps.paths import OUTPUTS, console_utf8, write_json

_spec = importlib.util.spec_from_file_location(
    "e15", Path(__file__).resolve().parent / "20_long_anomalies.py")
e15 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e15)

console_utf8()
SOURCES = ("34_long_anomalies.json", "34_long_anomalies_strong.json")
RULES = ("rq", "rq_guarded", "dspot")
METRICS = ("recall_event", "recall")
CONTRASTS = (("rq_guarded", "rq"), ("dspot", "rq"))


def _in_band(ratio):
    return bool(e15.TOL_LO <= ratio <= e15.TOL_HI)


def eval_cell(args):
    src, ls, amp, g, params, c_star, n = args
    scen = Scenario(drift_magnitude=g, contamination=0.02, length_scale=ls, amp_scale=amp)
    arms = {"oracle": ("oracle", None, None),
            "rq": ("rq", params["rq"]["param"], None),
            "rq_guarded": ("rq_guarded", params[f"rq_guarded|{c_star}"]["param"], c_star),
            "dspot": ("dspot", params["dspot"]["param"], None)}
    per = {k: {m: [] for m in METRICS + ("fpr",)} for k in arms}
    lengths, n_events = [], []
    for seed in REPORT_SEEDS[:n]:
        sc = score_once(scen, seed, [e15.SCORER])
        s = sc["scores"][e15.SCORER]
        # what the regime actually is: the design is stated in multiples of γ·W
        lengths.extend(int(e["length"]) for e in sc["events"])
        n_events.append(len(sc["events"]))
        for key, (name, p, c) in arms.items():
            tau = e15._tau(sc, name, p, c)
            m = evaluate(sc["y"], s, (s > tau).astype(np.int8), sc["events"],
                         offset=sc["n_warm"])
            for k in METRICS:
                per[key][k].append(m[k])
            per[key]["fpr"].append(e15._fpr(sc, tau))
    ln = np.array(lengths, dtype=float)
    events = {"mean_length": float(ln.mean()), "median_length": float(np.median(ln)),
              "mean_length_over_gammaW": float(ln.mean() / (e15.TARGET * e15.WINDOW_ADAPTIVE)),
              "events_per_stream": float(np.mean(n_events))}
    return {"source": src, "length_scale": ls, "amp_scale": amp, "drift": g, "per": per,
            "events": events}


def contrast(cell, a_rule, b_rule, metric):
    """Paired a − b over seeds, both arms deployable."""
    a = np.array(cell["per"][a_rule][metric])
    b = np.array(cell["per"][b_rule][metric])
    bs = paired_bootstrap(a, b, n_boot=BOOTSTRAP_REPLICATES)
    d = a - b
    sd = d.std(ddof=1)
    t = abs(d.mean()) / (sd / np.sqrt(len(d))) if sd > 0 else 0.0
    ra = float(np.mean(cell["per"][a_rule]["fpr"])) / e15.TARGET
    rb = float(np.mean(cell["per"][b_rule]["fpr"])) / e15.TARGET
    return {"source": cell["source"], "length_scale": cell["length_scale"],
            "amp_scale": cell["amp_scale"], "drift": cell["drift"],
            "contrast": f"{a_rule}-{b_rule}", "metric": metric,
            "diff": bs["diff"], "lo": bs["lo"], "hi": bs["hi"],
            "p_paired_t": float(2 * stats.t.sf(t, df=len(d) - 1)),
            "fpr_ratio_a": ra, "fpr_ratio_b": rb,
            "both_matched": _in_band(ra) and _in_band(rb)}


def compare(cell, rule, metric):
    a = np.array(cell["per"][rule][metric])
    b = np.array(cell["per"]["oracle"][metric])
    bs = paired_bootstrap(a, b, n_boot=BOOTSTRAP_REPLICATES)
    d = a - b
    sd = d.std(ddof=1)
    t = abs(d.mean()) / (sd / np.sqrt(len(d))) if sd > 0 else 0.0
    f = np.array(cell["per"][rule]["fpr"])
    return {"source": cell["source"], "length_scale": cell["length_scale"],
            "amp_scale": cell["amp_scale"], "drift": cell["drift"], "rule": rule,
            "metric": metric, "value": float(a.mean()), "oracle": float(b.mean()),
            "diff": bs["diff"], "lo": bs["lo"], "hi": bs["hi"],
            "p_paired_t": float(2 * stats.t.sf(t, df=len(d) - 1)),
            "fpr_ratio": float(f.mean()) / e15.TARGET,
            "matched": _in_band(float(f.mean()) / e15.TARGET),
            # between-seed spread of the realised FPR: how well a calibration
            # made on six seeds can transfer to others at all
            "fpr_cv": float(f.std(ddof=1) / f.mean()) if f.mean() > 0 else float("nan")}


def main():
    saved, jobs = {}, []
    for src in SOURCES:
        path = OUTPUTS / src
        if not path.exists():
            print(f"   missing {src} — skipped")
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        saved[src] = d
        # E15 itself predates the amplitude option, so its artefact has no field:
        # it ran at the default ×1. The reproduction check below would catch a
        # wrong assumption here — the event-recall numbers would not come back.
        amp = float(d["design"].get("amp_scale", 1.0))
        n = len(d["design"]["report_seeds"])
        for key, params in d["params"].items():
            ls, g = (float(x) for x in key.split("|"))
            jobs.append((src, ls, amp, g, params, d["c_star"], n))
    workers = min(len(jobs), max(1, (os.cpu_count() or 2) - 1))
    print(f"E15 pointwise: {len(jobs)} cells, {workers} workers\n")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cells = list(pool.map(eval_cell, jobs))
    cells.sort(key=lambda c: (SOURCES.index(c["source"]), c["length_scale"], c["drift"]))

    rows = [compare(c, rule, m) for c in cells for rule in RULES for m in METRICS]
    for src in saved:
        for m in METRICS:
            fam = [r for r in rows if r["source"] == src and r["metric"] == m]
            for r, flag in zip(fam, bh_fdr([r["p_paired_t"] for r in fam])):
                r["significant_fdr"] = bool(flag)

    # ── reproduction check against what E15 saved ────────────────────────────
    bad = 0
    for src, d in saved.items():
        for old in d["rows"]:
            new = next(r for r in rows if r["source"] == src and r["metric"] == "recall_event"
                       and r["length_scale"] == old["length_scale"]
                       and r["drift"] == old["drift"] and r["rule"] == old["rule"])
            for k in ("diff", "lo", "hi", "fpr_ratio", "p_paired_t"):
                if abs(new[k] - old[k]) > 1e-12:
                    bad += 1
                    print(f"   NOT REPRODUCED {src} ls={old['length_scale']:g} "
                          f"g={old['drift']:g} {old['rule']} {k}: {old[k]} → {new[k]}")
            if new["significant_fdr"] != old["significant_fdr"]:
                bad += 1
                print(f"   NOT REPRODUCED FDR flag {src} {old['rule']}")
    if bad:
        print(f"\n{bad} discrepancies vs saved E15 — frozen parameters do not match "
              "that run; nothing written.")
        sys.exit(1)
    print(f"   reproduction: event Δ, CI, FPR, p, and FDR flags match E15 "
          f"across all {sum(len(d['rows']) for d in saved.values())} rows\n")

    for src in saved:
        amp = saved[src]["design"].get("amp_scale", 1.0)
        print(f"   {src}  (amplitude ×{amp:g})")
        print(f"   {'len':>5} {'g':>3} {'rule':11} {'FPR/t':>6} {'CV':>5} "
              f"{'Δ event':>24} {'Δ pointwise':>24} {'pw oracle':>11}")
        for c in (c for c in cells if c["source"] == src):
            for rule in RULES:
                ev, pw = (next(r for r in rows if r["source"] == src
                               and r["length_scale"] == c["length_scale"]
                               and r["drift"] == c["drift"] and r["rule"] == rule
                               and r["metric"] == m) for m in METRICS)
                mk = lambda r: "*" if r["significant_fdr"] else " "
                print(f"   {c['length_scale']:5g} {c['drift']:3g} {rule:11} "
                      f"{ev['fpr_ratio']:6.2f} {ev['fpr_cv']:5.2f} "
                      f"{ev['diff']:+.3f}{mk(ev)} [{ev['lo']:+.3f}, {ev['hi']:+.3f}] "
                      f"{pw['diff']:+.3f}{mk(pw)} [{pw['lo']:+.3f}, {pw['hi']:+.3f}] "
                      f"{pw['oracle']:11.3f}")
        print()
    print("   * — significant after BH-FDR (family = protocol × metric, 18 comparisons)")

    # ── direct contrasts between deployable rules ────────────────────────────
    con = [contrast(c, a, b, m) for c in cells for a, b in CONTRASTS for m in METRICS]
    for src in saved:
        for a, b in CONTRASTS:
            for m in METRICS:
                fam = [r for r in con if r["source"] == src and r["metric"] == m
                       and r["contrast"] == f"{a}-{b}"]
                for r, flag in zip(fam, bh_fdr([r["p_paired_t"] for r in fam])):
                    r["significant_fdr"] = bool(flag)
    print("\n   Direct contrasts (paired across seeds; BH-FDR per 6-cell family)")
    print(f"   {'source':9} {'len':>5} {'g':>3} {'contrast':16} "
          f"{'Δ event':>24} {'Δ pointwise':>24}")
    for c in cells:
        tag = "×1" if c["amp_scale"] == 1.0 else f"×{c['amp_scale']:g}"
        for a, b in CONTRASTS:
            ev, pw = (next(r for r in con if r["source"] == c["source"]
                           and r["length_scale"] == c["length_scale"]
                           and r["drift"] == c["drift"] and r["contrast"] == f"{a}-{b}"
                           and r["metric"] == m) for m in METRICS)
            mk = lambda r: "*" if r["significant_fdr"] else " "
            print(f"   amp.{tag:5} {c['length_scale']:5g} {c['drift']:3g} {a + '−' + b:16} "
                  f"{ev['diff']:+.3f}{mk(ev)} [{ev['lo']:+.3f}, {ev['hi']:+.3f}] "
                  f"{pw['diff']:+.3f}{mk(pw)} [{pw['lo']:+.3f}, {pw['hi']:+.3f}]"
                  + ("" if ev["both_matched"] else "   WARNING: unmatched"))

    print("\n   Regimes (evaluation seeds): event length and count per stream")
    for c in cells:
        if c["drift"] == 0.0:
            ev = c["events"]
            print(f"   amp ×{c['amp_scale']:g} len ×{c['length_scale']:g}: mean "
                  f"{ev['mean_length']:.1f} samples = {ev['mean_length_over_gammaW']:.2f}·γW, "
                  f"median {ev['median_length']:.0f}, events/stream "
                  f"{ev['events_per_stream']:.1f}")
    per_seed = [{"source": c["source"], "length_scale": c["length_scale"],
                 "amp_scale": c["amp_scale"], "drift": c["drift"], "per": c["per"],
                 "events": c["events"]}
                for c in cells]
    write_json(OUTPUTS / "35_long_anomalies_pointwise.json",
               {"sources": list(saved),
                "families": {"vs_oracle": "artefact × metric, 18 each",
                             "contrasts": "artefact × metric × contrast, 6 each"},
                "rows": rows, "contrasts": con, "per_seed": per_seed})
    print(f"\nwritten: {OUTPUTS / '35_long_anomalies_pointwise.json'}")
if __name__ == "__main__":
    main()
