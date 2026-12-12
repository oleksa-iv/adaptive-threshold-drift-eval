# -*- coding: utf-8 -*-
"""Aggregate the experiment grid and test H1–H2.

Reads outputs/raw/e3_*.parquet, writes:
    outputs/10_summary_<block>.csv      mean ± sd per (scenario, method)
    outputs/11_hypotheses.json          H1/H2 tests with paired bootstrap CIs
    outputs/12_per_type.csv             event recall / delay by anomaly type

Every comparison is PAIRED over seeds: all methods saw the same streams, so
the resampling unit is the seed (see metrics.paired_bootstrap).

Three contrasts are reported, and the distinction between them is the point:

  fixed        vs adaptive   — deployable rule vs deployable rule. The FPR side
                               of this is close to tautological (a sliding
                               quantile pins the alarm rate at γ by
                               construction), so it is reported as the SIZE of
                               static-threshold inflation, not as a discovery.
  oracle_fixed vs adaptive   — the honest test. Both spend the same alarm
                               budget; the only difference is that one
                               threshold may vary in time. Any gain here is
                               attributable to adaptation, not calibration.
  scorer       ablation      — same rule, different scorer.

Run from the project root.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from iotcps.config import BOOTSTRAP_REPLICATES, DELTA_RECALL, GAMMA
from iotcps.metrics import bh_fdr, equivalence, paired_bootstrap
from iotcps.paths import OUTPUTS, RAW, console_utf8, ensure_dirs, write_json

console_utf8()

METRICS = ["fpr", "alarm_rate", "precision", "recall", "f1", "pr_auc",
           "recall_event", "mean_delay", "miss_rate_event"]
SCENARIO_KEYS = ["drift_magnitude", "noise_level", "contamination",
                 "drift_components"]
PROPOSED = "hybrid"


def load(block: str) -> pd.DataFrame | None:
    path = RAW / f"e3_{block}.parquet"
    if not path.exists():
        print(f"  (skipped: {path.name} not found)")
        return None
    df = pd.read_parquet(path)
    if "drift_components" not in df.columns:      # artefacts from older runs
        df["drift_components"] = "all"
    return df


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    keys = [k for k in SCENARIO_KEYS if k in df.columns] + ["scorer", "rule", "method"]
    agg = df.groupby(keys, dropna=False)[METRICS].agg(["mean", "std", "count"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    return agg.reset_index()


def contrast(df: pd.DataFrame, scorer: str, rule_a: str, rule_b: str,
             metric: str, scenario_filter: dict) -> dict:
    """Paired difference (rule_a − rule_b) for one scorer within one scenario."""
    sub = df[(df["scorer"] == scorer)]
    for k, v in scenario_filter.items():
        sub = sub[sub[k] == v]
    a = sub[sub["rule"] == rule_a].sort_values("seed")
    b = sub[sub["rule"] == rule_b].sort_values("seed")
    common = sorted(set(a["seed"]) & set(b["seed"]))
    a = a[a["seed"].isin(common)].sort_values("seed")
    b = b[b["seed"].isin(common)].sort_values("seed")
    res = paired_bootstrap(a[metric].values, b[metric].values,
                           n_boot=BOOTSTRAP_REPLICATES)
    res.update({"scorer": scorer, "metric": metric,
                "rule_a": rule_a, "rule_b": rule_b,
                "mean_a": float(np.nanmean(a[metric].values)),
                "mean_b": float(np.nanmean(b[metric].values)),
                **{k: (float(v) if isinstance(v, (int, float)) else v)
                   for k, v in scenario_filter.items()}})
    return res


def main() -> None:
    ensure_dirs()
    print("Aggregating experiment grid\n")

    frames = {}
    for block in ("sweep", "factorial", "components", "compete"):
        print(f"[{block}]")
        df = load(block)
        if df is None:
            continue
        frames[block] = df
        summary = summarise(df)
        out = OUTPUTS / f"10_summary_{block}.csv"
        summary.to_csv(out, index=False, encoding="utf-8")
        print(f"  {len(df)} rows → {len(summary)} summary rows → {out.name}")

    if "sweep" not in frames:
        print("\nNo sweep block: cannot test hypotheses. Run 02_run_experiments.py first.")
        return

    sweep = frames["sweep"]
    seeds = sorted(sweep["seed"].unique())
    drifts = sorted(sweep["drift_magnitude"].unique())
    print(f"\nHypothesis tests on the drift sweep "
          f"({len(seeds)} seeds, drift levels {drifts})")

    results = {"n_seeds": len(seeds), "gamma_nominal": GAMMA,
               "delta_recall": DELTA_RECALL, "drift_levels": drifts,
               "H1": [], "H2": [], "H1_vs_oracle": [], "H2_vs_oracle": []}

    # ── H1: false alarms under drift ─────────────────────────────────────────
    # deployable contrast (expected large, partly by construction)
    for g in drifts:
        r = contrast(sweep, PROPOSED, "adaptive", "fixed", "fpr",
                     {"drift_magnitude": g})
        r["supports_h1"] = bool(r["hi"] < 0)
        results["H1"].append(r)

    # honest contrast at matched alarm budget
    for g in drifts:
        r = contrast(sweep, PROPOSED, "adaptive", "oracle_fixed", "fpr",
                     {"drift_magnitude": g})
        results["H1_vs_oracle"].append(r)

    # ── H1b: does letting the threshold VARY IN TIME buy anything? ───────────
    # Same alarm budget for both arms, so any gain is adaptation, not calibration.
    results["H1b"] = []
    for g in drifts:
        for metric in ("recall_event", "recall", "f1"):
            r = contrast(sweep, PROPOSED, "adaptive", "oracle_fixed", metric,
                         {"drift_magnitude": g})
            r["supports_h1b"] = bool(r["lo"] > 0)
            results["H1b"].append(r)

    # ── H1b across EVERY scorer: is the claim about the rule, or about us? ───
    # The hybrid score is one point on a line: α = 0 IS zscore_ewma and α = 1 IS
    # iforest, so sweeping the scorer also brackets the mixing weight. If the
    # adaptive rule only helped the scorer we happened to propose, that would be
    # a result about our scorer, not about adaptation.
    results["H1b_by_scorer"] = []
    for scorer in sorted(sweep["scorer"].unique()):
        for g in drifts:
            r = contrast(sweep, scorer, "adaptive", "oracle_fixed",
                         "recall_event", {"drift_magnitude": g})
            r["supports_h1b"] = bool(r["lo"] > 0)
            results["H1b_by_scorer"].append(r)

    # ── H2: recall must not collapse ─────────────────────────────────────────
    for g in drifts:
        for metric in ("recall", "recall_event"):
            r = equivalence(
                sweep[(sweep.scorer == PROPOSED) & (sweep.rule == "adaptive")
                      & (sweep.drift_magnitude == g)].sort_values("seed")[metric].values,
                sweep[(sweep.scorer == PROPOSED) & (sweep.rule == "oracle_fixed")
                      & (sweep.drift_magnitude == g)].sort_values("seed")[metric].values,
                delta=DELTA_RECALL, n_boot=BOOTSTRAP_REPLICATES)
            r.update({"drift_magnitude": float(g), "metric": metric,
                      "rule_a": "adaptive", "rule_b": "oracle_fixed"})
            results["H2_vs_oracle"].append(r)

            r2 = equivalence(
                sweep[(sweep.scorer == PROPOSED) & (sweep.rule == "adaptive")
                      & (sweep.drift_magnitude == g)].sort_values("seed")[metric].values,
                sweep[(sweep.scorer == PROPOSED) & (sweep.rule == "fixed")
                      & (sweep.drift_magnitude == g)].sort_values("seed")[metric].values,
                delta=DELTA_RECALL, n_boot=BOOTSTRAP_REPLICATES)
            r2.update({"drift_magnitude": float(g), "metric": metric,
                       "rule_a": "adaptive", "rule_b": "fixed"})
            results["H2"].append(r2)

    # BH-FDR over the family of H1 contrasts (bootstrap CI → two-sided p proxy)
    # BH-FDR within each protocol x metric family. The p-value is a
    # two-sided paired t on the seed-level differences — NOT a normal
    # approximation: with n = 30 the normal is anticonservative, and at least
    # one E12 cell sits close enough to the BH boundary for the choice to flip
    # its verdict. A degenerate cell (sd = 0 or n ≤ 1) yields p = 1, not p = 0:
    # no variation is no evidence, and the old `inf → p = 0` branch made such a
    # cell automatically significant.
    from scipy.stats import t as _t
    for family in ("H1", "H1_vs_oracle", "H1b", "H1b_by_scorer", "H2",
                   "H2_vs_oracle"):
        rows = results.get(family)
        if not rows:
            continue
        pvals = []
        for r in rows:
            ok = r.get("sd") and r.get("n", 0) > 1 and r["sd"] > 0
            if not ok:
                pvals.append(1.0)
                continue
            tstat = abs(r["diff"]) / (r["sd"] / np.sqrt(r["n"]))
            pvals.append(float(2 * _t.sf(tstat, df=r["n"] - 1)))
        mask = bh_fdr(pvals)
        for r, p, m in zip(rows, pvals, mask):
            r["p_paired_t"] = p
            r["significant_fdr"] = bool(m)

    # ── printed report ───────────────────────────────────────────────────────
    print(f"\nH1 — false-alarm rate, {PROPOSED} scorer")
    print(f"  {'drift':>6} {'FPR fixed':>10} {'FPR adapt':>10} {'Δ':>9} "
          f"{'95% CI':>22} {'FDR':>5}")
    for r in results["H1"]:
        print(f"  {r['drift_magnitude']:6.1f} {r['mean_b']:10.4f} {r['mean_a']:10.4f} "
              f"{r['diff']:9.4f} [{r['lo']:8.4f}; {r['hi']:8.4f}] "
              f"{'yes' if r['significant_fdr'] else 'no':>5}")

    print(f"\nH1 (matched budget) — adaptive vs oracle-fixed, FPR")
    print(f"  {'drift':>6} {'oracle':>10} {'adaptive':>10} {'Δ':>9} {'95% CI':>22}")
    for r in results["H1_vs_oracle"]:
        print(f"  {r['drift_magnitude']:6.1f} {r['mean_b']:10.4f} {r['mean_a']:10.4f} "
              f"{r['diff']:9.4f} [{r['lo']:8.4f}; {r['hi']:8.4f}]")

    print("\nH1b — adaptive vs oracle-fixed at MATCHED alarm budget "
          "(the substantive test)")
    print(f"  {'drift':>6} {'metric':>13} {'oracle':>8} {'adaptive':>9} {'Δ':>8} "
          f"{'95% CI':>20} {'gain':>5}")
    for r in results["H1b"]:
        print(f"  {r['drift_magnitude']:6.1f} {r['metric']:>13} "
              f"{r['mean_b']:8.3f} {r['mean_a']:9.3f} {r['diff']:8.3f} "
              f"[{r['lo']:7.3f}; {r['hi']:7.3f}] "
              f"{'yes' if r['supports_h1b'] else 'no':>5}")

    print("\nH1b across scorers — event recall, adaptive − oracle_fixed "
          "(α = 0 is zscore_ewma, α = 1 is iforest)")
    g_hi = max(drifts)
    print(f"  {'scorer':14} {'g=0: Δ':>9} {'95% CI':>18}   "
          f"{'g=' + format(g_hi, 'g') + ': Δ':>9} {'95% CI':>18}  "
          f"{'PR-AUC g=0':>10}")
    for scorer in sorted(sweep["scorer"].unique()):
        lo_g = next(r for r in results["H1b_by_scorer"]
                    if r["scorer"] == scorer and r["drift_magnitude"] == min(drifts))
        hi_g = next(r for r in results["H1b_by_scorer"]
                    if r["scorer"] == scorer and r["drift_magnitude"] == g_hi)
        prauc = sweep[(sweep.scorer == scorer)
                      & (sweep.drift_magnitude == min(drifts))]["pr_auc"].mean()
        print(f"  {scorer:14} {lo_g['diff']:9.3f} "
              f"[{lo_g['lo']:7.3f}; {lo_g['hi']:6.3f}]   "
              f"{hi_g['diff']:9.3f} [{hi_g['lo']:7.3f}; {hi_g['hi']:6.3f}]  "
              f"{prauc:10.3f}")

    # equivalence() carries no means of its own; attach them before printing
    for r in results["H2_vs_oracle"] + results["H2"]:
        sub = sweep[(sweep.scorer == PROPOSED)
                    & (sweep.drift_magnitude == r["drift_magnitude"])]
        r["mean_a"] = float(sub[sub.rule == r["rule_a"]][r["metric"]].mean())
        r["mean_b"] = float(sub[sub.rule == r["rule_b"]][r["metric"]].mean())

    print(f"\nH2 — recall, adaptive vs oracle-fixed (δ = {DELTA_RECALL}). "
          "H2 asks whether recall COLLAPSES, so a CI above +δ passes its\n"
          "     purpose while failing the letter of the equivalence test.")
    print(f"  {'drift':>6} {'metric':>13} {'oracle':>8} {'adaptive':>9} {'Δ':>8} "
          f"{'95% CI':>20}  {'verdict':<22} {'no collapse':>11}")
    for r in results["H2_vs_oracle"]:
        print(f"  {r['drift_magnitude']:6.1f} {r['metric']:>13} "
              f"{r['mean_b']:8.3f} {r['mean_a']:9.3f} "
              f"{r['diff']:8.3f} [{r['lo']:7.3f}; {r['hi']:7.3f}]  "
              f"{r['verdict']:<22} {'yes' if r['no_collapse'] else 'NO':>11}")

    write_json(OUTPUTS / "11_hypotheses.json", results)
    print(f"\nwritten: {OUTPUTS / '11_hypotheses.json'}")

    # ── per-anomaly-type breakdown ───────────────────────────────────────────
    rows = []
    for _, row in sweep.iterrows():
        per_type = json.loads(row["per_type_json"])
        for kind, m in per_type.items():
            rows.append({
                "drift_magnitude": row["drift_magnitude"],
                "method": row["method"], "scorer": row["scorer"],
                "rule": row["rule"], "seed": row["seed"], "anomaly_type": kind,
                "recall_event": m["recall_event"], "mean_delay": m["mean_delay"],
                "n_events": m["n_events"],
            })
    pt = pd.DataFrame(rows)
    agg = (pt.groupby(["drift_magnitude", "method", "anomaly_type"])
             [["recall_event", "mean_delay", "n_events"]]
             .agg(["mean", "std"]))
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    out = OUTPUTS / "12_per_type.csv"
    agg.reset_index().to_csv(out, index=False, encoding="utf-8")
    print(f"written: {out}")

    print("\nEvent recall by anomaly type "
          f"({PROPOSED}+adaptive vs {PROPOSED}+oracle_fixed)")
    piv = (pt[pt.scorer == PROPOSED]
           .pivot_table(index=["anomaly_type", "drift_magnitude"],
                        columns="rule", values="recall_event", aggfunc="mean"))
    with pd.option_context("display.width", 120):
        print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
