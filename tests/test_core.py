# -*- coding: utf-8 -*-
"""Correctness checks for the parts where a silent bug would invalidate results.

Run:  python -m pytest tests -q      (from the project root)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from iotcps.anomalies import inject
from iotcps.config import EVENT_BUFFER, GAMMA, P_DAY, Scenario
from iotcps.detectors import (
    AdaptiveThreshold, FixedThreshold, SlidingQuantile, make_scorer,
)
from iotcps.experiment import build_stream
from iotcps.features import extract, make_streaming
from iotcps.metrics import equivalence, eventwise, paired_bootstrap, pointwise
from iotcps.simulator import make_rng, simulate_normal

SMALL = Scenario(n_warm=2 * P_DAY, n_stream=3 * P_DAY, contamination=0.02)


# ── reproducibility ──────────────────────────────────────────────────────────
def test_same_seed_same_stream():
    a = build_stream(SMALL, 7)
    b = build_stream(SMALL, 7)
    assert np.array_equal(a["x"], b["x"])
    assert np.array_equal(a["y"], b["y"])


def test_different_seed_different_stream():
    a = build_stream(SMALL, 7)
    b = build_stream(SMALL, 8)
    assert not np.array_equal(a["x"], b["x"])


def test_no_global_rng_dependence():
    """Results must not depend on numpy's global random state."""
    np.random.seed(1)
    a = build_stream(SMALL, 5)["x"]
    np.random.seed(999)
    b = build_stream(SMALL, 5)["x"]
    assert np.array_equal(a, b)


# ── simulator ────────────────────────────────────────────────────────────────
def test_drift_does_not_touch_labels():
    a = build_stream(Scenario(n_warm=SMALL.n_warm, n_stream=SMALL.n_stream,
                              drift_magnitude=0.0), 2)
    b = build_stream(Scenario(n_warm=SMALL.n_warm, n_stream=SMALL.n_stream,
                              drift_magnitude=4.0), 2)
    assert np.array_equal(a["y"], b["y"])


def test_zero_drift_is_flat():
    sim = simulate_normal(Scenario(n_warm=SMALL.n_warm, n_stream=SMALL.n_stream,
                                   drift_magnitude=0.0), make_rng(0))
    assert np.allclose(sim["drift"], 0.0)
    for key in ("noise", "gain", "season"):
        assert np.allclose(sim["drift_profiles"][key], 1.0)


def test_drift_components_are_separable():
    base = Scenario(n_warm=SMALL.n_warm, n_stream=SMALL.n_stream,
                    drift_magnitude=4.0)
    only_noise = simulate_normal(
        Scenario(n_warm=base.n_warm, n_stream=base.n_stream,
                 drift_magnitude=4.0, drift_components=("noise",)), make_rng(0))
    assert np.allclose(only_noise["drift"], 0.0)          # no level offset
    assert only_noise["drift_profiles"]["noise"].max() > 1.0
    assert np.allclose(only_noise["drift_profiles"]["gain"], 1.0)


# ── anomaly generator ────────────────────────────────────────────────────────
def test_warm_up_is_clean():
    d = build_stream(SMALL, 3)
    assert d["y"][:SMALL.n_warm].sum() == 0


def test_events_disjoint_and_buffered():
    d = build_stream(SMALL, 4)
    evs = sorted(d["events"], key=lambda e: e["t0"])
    for a, b in zip(evs, evs[1:]):
        assert b["t0"] >= a["t_end"] + EVENT_BUFFER


def test_labels_match_events():
    d = build_stream(SMALL, 4)
    y = np.zeros_like(d["y"])
    for e in d["events"]:
        y[e["t0"]:e["t_end"]] = 1
    assert np.array_equal(y, d["y"])


def test_anomalies_only_touch_their_own_channel():
    sc = Scenario(n_warm=SMALL.n_warm, n_stream=SMALL.n_stream,
                  contamination=0.02)
    sim = simulate_normal(sc, make_rng(11, 0))
    out = inject(sim["x"], sc, sim["sigma_ref"], make_rng(11, 1))
    diff = np.abs(out["x"] - sim["x"]) > 1e-12
    for e in out["events"]:
        touched = np.flatnonzero(diff[e["t0"]:e["t_end"]].any(axis=0))
        assert set(touched.tolist()) <= {e["channel_idx"]}


def test_contamination_close_to_target():
    for target in (0.005, 0.02, 0.05):
        sc = Scenario(n_warm=SMALL.n_warm, n_stream=10 * P_DAY,
                      contamination=target)
        realised = np.mean([build_stream(sc, s)["realised_contamination"]
                            for s in range(4)])
        assert abs(realised - target) / target < 0.25


# ── features ─────────────────────────────────────────────────────────────────
def test_streaming_matches_vectorised():
    """The latency measurement is only meaningful if both paths agree."""
    d = build_stream(SMALL, 6)
    x = d["x"]
    feats = extract(x[:SMALL.n_warm], x[SMALL.n_warm:])
    sf = make_streaming(x[:SMALL.n_warm], feats["scaler"], feats["cross"])
    for k in range(200):
        got = sf.update(x[SMALL.n_warm + k])
        want = feats["phi_stream"][k]
        assert np.allclose(got, want, atol=1e-8), f"mismatch at stream index {k}"


def test_features_are_causal():
    """Changing a future sample must not change the present feature vector."""
    d = build_stream(SMALL, 6)
    x = d["x"]
    n_warm = SMALL.n_warm
    base = extract(x[:n_warm], x[n_warm:])["phi_stream"]
    x2 = x.copy()
    x2[n_warm + 500:] += 50.0
    pert = extract(x2[:n_warm], x2[n_warm:])["phi_stream"]
    assert np.allclose(base[:500], pert[:500], atol=1e-8)


def test_scaler_is_frozen_on_warm_up():
    """A shifted stream must move the features, not be normalised away."""
    d = build_stream(SMALL, 6)
    x = d["x"]
    n_warm = SMALL.n_warm
    base = extract(x[:n_warm], x[n_warm:])["phi_stream"]
    x2 = x.copy()
    x2[n_warm:, 0] += 5.0
    pert = extract(x2[:n_warm], x2[n_warm:])["phi_stream"]
    assert np.abs(pert - base).max() > 1.0


# ── threshold rules ──────────────────────────────────────────────────────────
def test_sliding_quantile_matches_numpy():
    rng = np.random.Generator(np.random.PCG64(0))
    values = rng.standard_normal(500)
    window = 50
    sq = SlidingQuantile(window, 0.9)
    for i, v in enumerate(values):
        sq.push(float(v))
        if i >= window:
            want = np.quantile(values[i - window + 1:i + 1], 0.9)
            assert abs(sq.quantile() - want) < 1e-9


def test_adaptive_threshold_is_causal():
    """τ_t must not depend on S_t or anything after it."""
    rng = np.random.Generator(np.random.PCG64(1))
    warm = rng.standard_normal(3000)
    stream = rng.standard_normal(2000)
    rule = AdaptiveThreshold().fit(warm)
    tau_a = rule.apply(stream)
    stream2 = stream.copy()
    stream2[1000:] += 100.0
    tau_b = AdaptiveThreshold().fit(warm).apply(stream2)
    assert np.allclose(tau_a[:1001], tau_b[:1001])


def test_fixed_threshold_is_constant():
    rng = np.random.Generator(np.random.PCG64(2))
    warm = rng.standard_normal(3000)
    tau = FixedThreshold().fit(warm).apply(rng.standard_normal(500))
    assert np.allclose(tau, tau[0])


def test_adaptive_holds_nominal_alarm_rate_without_drift():
    """On stationary noise the sliding quantile should sit near γ."""
    rng = np.random.Generator(np.random.PCG64(3))
    warm = rng.standard_normal(10000)
    stream = rng.standard_normal(20000)
    tau = AdaptiveThreshold().fit(warm).apply(stream)
    rate = float((stream > tau).mean())
    assert 0.2 * GAMMA < rate < 3.0 * GAMMA


# ── metrics ──────────────────────────────────────────────────────────────────
def test_pointwise_counts():
    y = np.array([0, 1, 1, 0, 0])
    p = np.array([0, 1, 0, 1, 0])
    m = pointwise(y, p)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["fpr"] == pytest.approx(1 / 3)


def test_eventwise_delay():
    events = [{"t0": 10, "t_end": 20, "anomaly_type": "bias"},
              {"t0": 50, "t_end": 60, "anomaly_type": "bias"}]
    pred = np.zeros(100, dtype=int)
    pred[13] = 1                      # first event detected after 3 samples
    m = eventwise(events, pred, offset=0)
    assert m["n_events"] == 2
    assert m["events_detected"] == 1
    assert m["recall_event"] == pytest.approx(0.5)
    assert m["mean_delay"] == pytest.approx(3.0)


def test_eventwise_ignores_alarms_outside_events():
    events = [{"t0": 10, "t_end": 20, "anomaly_type": "bias"}]
    pred = np.zeros(100, dtype=int)
    pred[40] = 1
    assert eventwise(events, pred, offset=0)["events_detected"] == 0


def test_paired_bootstrap_sign():
    a = np.array([0.1, 0.2, 0.15, 0.12, 0.18])
    b = a + 0.1
    res = paired_bootstrap(a, b, n_boot=2000)
    assert res["diff"] < 0 and res["hi"] < 0


def test_equivalence_detects_equivalence():
    rng = np.random.Generator(np.random.PCG64(4))
    a = rng.normal(0.5, 0.01, 40)
    b = rng.normal(0.5, 0.01, 40)
    assert equivalence(a, b, delta=0.05, n_boot=2000)["equivalent"]


# ── detector plumbing ────────────────────────────────────────────────────────
@pytest.mark.parametrize("key", ["zscore_ewma", "iforest", "ocsvm", "hybrid"])
def test_scorers_run_and_are_finite(key):
    d = build_stream(SMALL, 0)
    x = d["x"]
    feats = extract(x[:SMALL.n_warm], x[SMALL.n_warm:])
    sc = make_scorer(key, seed=0).fit(feats["phi_warm"], feats["resid_warm"])
    s = sc.score(feats["phi_stream"], feats["resid_stream"])
    assert s.shape == (SMALL.n_stream,)
    assert np.isfinite(s).all()


def test_scorer_ranks_anomalies_above_normal():
    d = build_stream(SMALL, 0)
    x, y = d["x"], d["y"][SMALL.n_warm:]
    feats = extract(x[:SMALL.n_warm], x[SMALL.n_warm:])
    sc = make_scorer("hybrid", seed=0).fit(feats["phi_warm"], feats["resid_warm"])
    s = sc.score(feats["phi_stream"], feats["resid_stream"])
    assert s[y == 1].mean() > s[y == 0].mean()


# ── streaming scoring path (the one the latency numbers are measured on) ─────
@pytest.mark.parametrize("key", ["zscore_ewma", "iforest", "hybrid"])
def test_streaming_scores_match_vectorised(key):
    """The cost measurement scores one sample at a time; it must agree.

    Guards the φ-slicing in 04_measure_cost.py: the residual score consumes
    max(|r̃|, |q̃|), which lives in blocks 2 and 4 of φ, not block 1.
    """
    d = build_stream(SMALL, 2)
    x = d["x"]
    n_warm = SMALL.n_warm
    feats = extract(x[:n_warm], x[n_warm:])
    scorer = make_scorer(key, seed=0).fit(feats["phi_warm"], feats["resid_warm"])
    want = scorer.score(feats["phi_stream"], feats["resid_stream"])

    sf = make_streaming(x[:n_warm], feats["scaler"], feats["cross"])
    dim = x.shape[1]
    for k in range(100):
        phi = sf.update(x[n_warm + k])
        resid = np.maximum(phi[dim:2 * dim], phi[3 * dim:4 * dim])[None, :]
        got = scorer.score(phi[None, :], resid)[0]
        assert abs(got - want[k]) < 1e-8, f"{key} mismatch at stream index {k}"


# ── SPOT / DSPOT competitor ──────────────────────────────────────────────────
def test_gpd_fit_recovers_known_parameters():
    """A biased GPD fit would quietly mis-set the competitor's threshold.

    The classical Grimshaw bracket degenerates when the smallest excess is near
    zero, which collapsed every positive-shape fit onto the exponential case;
    this pins the behaviour that replaced it.
    """
    from scipy import stats
    from iotcps.spot import fit_gpd
    for g_true, s_true in ((0.0, 1.0), (0.2, 1.5), (-0.15, 2.0), (0.4, 0.8)):
        fits = [fit_gpd(stats.genpareto.rvs(g_true, scale=s_true, size=3000,
                                            random_state=np.random.default_rng(r)))
                for r in range(5)]
        g = float(np.mean([f[0] for f in fits]))
        s = float(np.mean([f[1] for f in fits]))
        assert abs(g - g_true) < 0.07, f"shape: got {g:.3f}, want {g_true}"
        assert abs(s - s_true) / s_true < 0.15, f"scale: got {s:.3f}, want {s_true}"


def test_spot_is_causal():
    from iotcps.spot import SPOT
    rng = np.random.Generator(np.random.PCG64(5))
    cal = rng.standard_normal(5000)
    stream = rng.standard_normal(3000)
    tau_a = SPOT(q=0.01, depth=200).fit(cal).run(stream)
    pert = stream.copy()
    pert[1500:] += 50.0
    tau_b = SPOT(q=0.01, depth=200).fit(cal).run(pert)
    assert np.allclose(tau_a[:1501], tau_b[:1501])


def test_dspot_tracks_drift_and_spot_does_not():
    """The reason DSPOT, not plain SPOT, is the competitor of record."""
    from iotcps.spot import SPOT
    rng = np.random.Generator(np.random.PCG64(6))
    cal = rng.standard_normal(8000)
    n = 15000
    stream = rng.standard_normal(n) + np.linspace(0.0, 2.5, n)
    tau_spot = SPOT(q=0.01, depth=0).fit(cal).run(stream)
    tau_dspot = SPOT(q=0.01, depth=450).fit(cal).run(stream)
    assert abs(tau_spot[-1] - tau_spot[0]) < 0.5        # flat: ignores drift
    assert tau_dspot[-1] - tau_dspot[0] > 1.0           # follows the drift
    assert (stream > tau_dspot).mean() < (stream > tau_spot).mean()


def test_dspot_running_sum_matches_explicit_mean():
    """The O(1) window sum must equal recomputing the mean each step."""
    from iotcps.spot import SPOT
    rng = np.random.Generator(np.random.PCG64(7))
    cal = rng.standard_normal(4000)
    stream = rng.standard_normal(2000) + np.linspace(0, 1.5, 2000)
    sp = SPOT(q=0.01, depth=300).fit(cal)
    fast = sp.run(stream)

    # Reference walk: recompute the window mean explicitly every step. A
    # flagged value updates NOTHING — neither the peaks nor the drift window —
    # because DSPOT's local model is built from values it considers normal.
    from iotcps.spot import fit_gpd, gpd_quantile
    ref = SPOT(q=0.01, depth=300).fit(cal)
    slow = np.empty_like(fast)
    for i, raw in enumerate(stream):
        drift = float(np.mean(ref._window)) if ref._window else 0.0
        slow[i] = ref.z_ + drift
        x = raw - drift
        if x > ref.z_:
            continue
        if x > ref.t_:
            ref.peaks_.append(x - ref.t_)
            ref.n_ += 1
            ref.gamma_, ref.sigma_ = fit_gpd(np.asarray(ref.peaks_))
            ref.z_ = gpd_quantile(ref.q, ref.gamma_, ref.sigma_, ref.t_,
                                  ref.n_, len(ref.peaks_))
        else:
            ref.n_ += 1
        ref._window.append(raw)
        if len(ref._window) > ref.depth:
            ref._window.pop(0)
    assert np.allclose(fast, slow, atol=1e-9)


@pytest.mark.parametrize("rule", ["spot", "dspot"])
def test_competitor_rules_plug_into_the_same_interface(rule):
    from iotcps.detectors import make_rule
    d = build_stream(SMALL, 1)
    x = d["x"]
    feats = extract(x[:SMALL.n_warm], x[SMALL.n_warm:])
    sc = make_scorer("zscore_ewma").fit(feats["phi_warm"], feats["resid_warm"])
    s = sc.score(feats["phi_stream"], feats["resid_stream"])
    tau = make_rule(rule).fit(sc.warm_scores_).apply(s)
    assert tau.shape == s.shape and np.isfinite(tau).all()


# ── guarded rolling quantile (E15) ──────────────────────────────────────────
def test_guarded_rule_without_guard_is_the_plain_rule():
    """c = None must reproduce AdaptiveThreshold bit-for-bit — otherwise any
    difference E15 reports could come from a re-implementation, not the guard."""
    from iotcps.detectors import make_rule
    rng = np.random.default_rng(3)
    warm, s = rng.normal(size=4000), rng.normal(size=6000)
    plain = make_rule("adaptive", gamma=0.01, window=500).fit(warm).apply(s)
    guard = make_rule("adaptive_guarded", gamma=0.01, window=500, c=None).fit(warm).apply(s)
    assert np.array_equal(plain, guard)


def test_guarded_rule_is_causal():
    """The threshold at t may not depend on the score at t or later."""
    from iotcps.detectors import make_rule
    rng = np.random.default_rng(4)
    warm, s = rng.normal(size=3000), rng.normal(size=4000)
    a = make_rule("adaptive_guarded", gamma=0.01, window=400, c=0.1).fit(warm).apply(s)
    s2 = s.copy()
    s2[2500:] += 50.0                          # change only the future
    b = make_rule("adaptive_guarded", gamma=0.01, window=400, c=0.1).fit(warm).apply(s2)
    assert np.array_equal(a[:2501], b[:2501])  # up to and including t = 2500


def test_guard_resists_a_long_anomaly_that_drags_the_plain_rule_up():
    """A long high block inflates the plain window; the guard must not follow it."""
    from iotcps.detectors import make_rule
    rng = np.random.default_rng(5)
    warm = rng.normal(size=4000)
    s = rng.normal(size=6000)
    s[3000:3600] += 8.0                        # a sustained 600-sample anomaly
    plain = make_rule("adaptive", gamma=0.01, window=500).fit(warm).apply(s)
    guard = make_rule("adaptive_guarded", gamma=0.01, window=500, c=0.1).fit(warm).apply(s)
    # just after the anomaly ends, the plain threshold is inflated, the guard is not
    assert guard[3650] < plain[3650]


def test_zero_margin_guard_freezes_under_upward_drift():
    """c = 0 (winsorising at τ) can never rise above max(seed, floor).

    That bound is why the guard needs a positive margin: under drift the scores
    leave it behind and nearly everything becomes an alarm. The plain rule and
    a guard with c > 0 must still be able to follow the drift upwards.
    """
    from iotcps.detectors import make_rule
    rng = np.random.default_rng(6)
    warm = rng.normal(size=4000)
    s = rng.normal(size=8000) + np.linspace(0.0, 12.0, 8000)   # strong upward drift
    frozen = make_rule("adaptive_guarded", gamma=0.01, window=500, c=0.0).fit(warm)
    tau0 = frozen.apply(s)
    bound = max(float(np.max(frozen._seed)), frozen.tau_floor_)
    assert tau0.max() <= bound + 1e-12
    assert (s[-1000:] > tau0[-1000:]).mean() > 0.9          # almost all alarms
    plain = make_rule("adaptive", gamma=0.01, window=500).fit(warm).apply(s)
    guard = make_rule("adaptive_guarded", gamma=0.01, window=500, c=0.25).fit(warm).apply(s)
    assert plain[-1] > bound + 5.0 and guard[-1] > bound + 5.0
