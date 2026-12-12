# -*- coding: utf-8 -*-
"""Runner for one cell of the factorial design.

The paired design is enforced here: for a given (scenario, seed) the telemetry
and the injected anomalies are generated ONCE and every (scorer × rule)
combination is evaluated on exactly that stream. Comparisons across methods are
therefore paired by construction, which is what the bootstrap in metrics.py
assumes.
"""
from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from . import __version__
from .anomalies import inject, realised_contamination
from .config import DRIFT_COMPONENTS, Scenario
from .detectors import make_rule, make_scorer
from .features import extract
from .metrics import evaluate
from .simulator import make_rng, simulate_normal

DEFAULT_COMBOS: Tuple[Tuple[str, str], ...] = (
    ("zscore_ewma", "fixed"),
    ("iforest", "fixed"),
    ("ocsvm", "fixed"),
    ("hybrid", "fixed"),
    ("hybrid", "adaptive"),      # proposed
    # ablation arms: same scorer, only the threshold rule changes
    ("zscore_ewma", "adaptive"),
    ("iforest", "adaptive"),
    ("ocsvm", "adaptive"),
    # matched-alarm-budget controls (non-deployable upper bound per scorer)
    ("zscore_ewma", "oracle_fixed"),
    ("iforest", "oracle_fixed"),
    ("ocsvm", "oracle_fixed"),
    ("hybrid", "oracle_fixed"),
)

# Focused head-to-head for the competitor block: for each scorer the four
# threshold strategies that matter — the deployable static baseline, the best
# possible CONSTANT threshold (non-deployable control), our sliding quantile,
# and the canonical prior method. SPOT is kept alongside DSPOT to show why the
# drift-aware variant is the competitor of record.
COMPETE_COMBOS: Tuple[Tuple[str, str], ...] = tuple(
    (scorer, rule)
    for scorer in ("zscore_ewma", "hybrid", "ocsvm", "iforest")
    for rule in ("fixed", "oracle_fixed", "adaptive", "spot", "dspot")
)


def _components_label(scenario: Scenario) -> str:
    """Compact label for the enabled drift components (E3c groups on this)."""
    comps = set(scenario.drift_components)
    if not comps or scenario.drift_magnitude == 0.0:
        return "none"
    if comps == set(DRIFT_COMPONENTS):
        return "all"
    return "+".join(c for c in DRIFT_COMPONENTS if c in comps)


@dataclass
class RunArtifacts:
    """Everything a single (scenario, seed) stream produced — for plotting."""
    x: np.ndarray
    y: np.ndarray
    events: List[dict]
    scores: Dict[str, np.ndarray]
    thresholds: Dict[str, np.ndarray]
    scenario: Scenario
    seed: int


def build_stream(scenario: Scenario, seed: int) -> dict:
    """Generate telemetry + anomalies for one (scenario, seed)."""
    sim = simulate_normal(scenario, make_rng(seed, 0))
    inj = inject(sim["x"], scenario, sim["sigma_ref"], make_rng(seed, 1))
    return {
        "x": inj["x"], "y": inj["y"], "events": inj["events"],
        "x_clean": sim["x"], "drift": sim["drift"], "z": sim["z"],
        "sigma_ref": sim["sigma_ref"],
        "realised_contamination": realised_contamination(inj["y"], scenario),
    }


def run_cell(scenario: Scenario, seed: int,
             combos: Sequence[Tuple[str, str]] = DEFAULT_COMBOS,
             keep_artifacts: bool = False) -> dict:
    """Evaluate every (scorer, rule) combo on one shared stream."""
    data = build_stream(scenario, seed)
    n_warm = scenario.n_warm
    x, y, events = data["x"], data["y"], data["events"]

    feats = extract(x[:n_warm], x[n_warm:])
    y_stream = y[n_warm:]

    # scorers are fitted once and reused across the rules that share them
    needed = sorted({s for s, _ in combos})
    fitted = {}
    for key in needed:
        sc = make_scorer(key, seed=seed)
        sc.fit(feats["phi_warm"], feats["resid_warm"])
        fitted[key] = sc

    cached_scores = {
        key: sc.score(feats["phi_stream"], feats["resid_stream"])
        for key, sc in fitted.items()
    }

    rows: List[dict] = []
    artifacts_scores: Dict[str, np.ndarray] = {}
    artifacts_tau: Dict[str, np.ndarray] = {}

    for scorer_key, rule_key in combos:
        s_stream = cached_scores[scorer_key]
        rule = make_rule(rule_key).fit(fitted[scorer_key].warm_scores_)
        tau = rule.apply(s_stream)
        y_pred = (s_stream > tau).astype(np.int8)

        m = evaluate(y_stream, s_stream, y_pred, events, offset=n_warm)
        per_type = m.pop("per_type")
        rows.append({
            "method": f"{scorer_key}+{rule_key}",
            "scorer": scorer_key, "rule": rule_key,
            "seed": seed,
            "drift_magnitude": scenario.drift_magnitude,
            "noise_level": scenario.noise_level,
            "contamination": scenario.contamination,
            "anomaly_types": "+".join(scenario.anomaly_types),
            "drift_components": _components_label(scenario),
            "realised_contamination": data["realised_contamination"],
            **m,
            "per_type_json": json.dumps(per_type),
        })
        if keep_artifacts:
            name = f"{scorer_key}+{rule_key}"
            artifacts_scores[name] = s_stream
            artifacts_tau[name] = tau

    out = {"rows": rows}
    if keep_artifacts:
        out["artifacts"] = RunArtifacts(
            x=x, y=y, events=events, scores=artifacts_scores,
            thresholds=artifacts_tau, scenario=scenario, seed=seed)
    return out


def run_one(args) -> List[dict]:
    """Picklable entry point for ProcessPoolExecutor."""
    scenario, seed, combos = args
    return run_cell(scenario, seed, combos)["rows"]


def environment_meta() -> dict:
    """Provenance block stored next to every result artifact."""
    import sklearn
    import scipy
    return {
        "iotcps_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }


# ── threshold-layer sweeps (E8 / E9 / E10) ──────────────────────────────────
def score_once(scenario: Scenario, seed: int,
               scorer_keys: Sequence[str]) -> dict:
    """Build one stream and score it with each scorer — the expensive half.

    Separated out because the budget and window studies vary ONLY the threshold
    layer. Refitting the detectors for every (γ, W) would multiply the cost by
    the size of those grids and, worse, would let detector randomness leak into
    a comparison that is supposed to isolate the threshold rule.
    """
    data = build_stream(scenario, seed)
    n_warm = scenario.n_warm
    x = data["x"]
    feats = extract(x[:n_warm], x[n_warm:])
    out = {"y": data["y"][n_warm:], "events": data["events"], "n_warm": n_warm,
           "scores": {}, "warm_scores": {}}
    for key in scorer_keys:
        sc = make_scorer(key, seed=seed)
        sc.fit(feats["phi_warm"], feats["resid_warm"])
        out["warm_scores"][key] = sc.warm_scores_
        out["scores"][key] = sc.score(feats["phi_stream"], feats["resid_stream"])
    return out


def apply_threshold_configs(scored: dict, configs: Sequence[dict],
                            extra: dict | None = None) -> List[dict]:
    """Evaluate a list of {name, scorer, rule, kwargs} against cached scores."""
    rows: List[dict] = []
    y, events, n_warm = scored["y"], scored["events"], scored["n_warm"]
    for cfg in configs:
        scorer_key = cfg["scorer"]
        s = scored["scores"][scorer_key]
        rule = make_rule(cfg["rule"], **cfg.get("kwargs", {}))
        tau = rule.fit(scored["warm_scores"][scorer_key]).apply(s)
        y_pred = (s > tau).astype(np.int8)
        m = evaluate(y, s, y_pred, events, offset=n_warm)
        m.pop("per_type", None)
        rows.append({"config": cfg["name"], "scorer": scorer_key,
                     "rule": cfg["rule"], **cfg.get("meta", {}),
                     **(extra or {}), **m})
    return rows


def run_threshold_cell(args) -> List[dict]:
    """Picklable worker: (scenario, seed, scorer_keys, configs, extra)."""
    scenario, seed, scorer_keys, configs, extra = args
    scored = score_once(scenario, seed, scorer_keys)
    meta = {"seed": seed, "drift_magnitude": scenario.drift_magnitude,
            "noise_level": scenario.noise_level,
            "contamination": scenario.contamination, **(extra or {})}
    return apply_threshold_configs(scored, configs, extra=meta)


def realised_alarm_rate(scored: dict, scorer_key: str, rule: str,
                        **kwargs) -> float:
    """Alarm rate of one rule on cached scores — used to calibrate a competitor."""
    s = scored["scores"][scorer_key]
    tau = make_rule(rule, **kwargs).fit(scored["warm_scores"][scorer_key]).apply(s)
    return float((s > tau).mean())


def realised_fpr(scored: dict, scorer_key: str, rule: str, **kwargs) -> float:
    """False-positive rate of one rule on cached scores.

    FPR, not alarm rate: on a contaminated stream the alarm rate also contains
    genuine detections, so calibrating "to the same alarm rate" still leaves the
    methods at different false-alarm loads. Everything that claims a matched
    budget has to be matched on this.
    """
    s = scored["scores"][scorer_key]
    tau = make_rule(rule, **kwargs).fit(scored["warm_scores"][scorer_key]).apply(s)
    normal = scored["y"] == 0
    if not normal.any():
        return float("nan")
    return float((s[normal] > tau[normal]).mean())


def oracle_fpr_threshold(scored: dict, scorer_key: str, target_fpr: float) -> np.ndarray:
    """Constant threshold hitting `target_fpr` EXACTLY on this stream.

    Uses the labels, so it is not deployable — that is the point. It is the
    best a constant threshold can possibly do at this false-alarm load, and
    therefore the right control for "does letting the threshold move in time
    buy anything at equal FPR".
    """
    s = scored["scores"][scorer_key]
    normal = s[scored["y"] == 0]
    tau = float(np.quantile(normal, 1.0 - target_fpr))
    return np.full(s.shape[0], tau)
