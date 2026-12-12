# -*- coding: utf-8 -*-
"""Unit tests for the frozen E18 real-drift protocol, SPOT guards, and metrics."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import stats

from iotcps.metrics import bh_fdr
from iotcps.real_drift import FrozenRQTScorer
from iotcps.spot import fit_gpd, gpd_quantile


def test_frozen_rqt_scorer_is_causal():
    """Changing future eval samples must not alter earlier eval scores."""
    rng = np.random.default_rng(42)
    fit_df = pd.DataFrame(rng.normal(size=(400, 4)), columns=list("ABCD"))
    cal_df = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("ABCD"))
    ev1 = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("ABCD"))
    ev2 = ev1.copy()
    ev2.iloc[150:] += 50.0

    sc = FrozenRQTScorer(list("ABCD"))
    fit1, cal1, s1 = sc.fit_and_score(fit_df, cal_df, ev1)
    fit2, cal2, s2 = sc.fit_and_score(fit_df, cal_df, ev2)

    assert np.allclose(fit1, fit2, atol=1e-12)
    assert np.allclose(cal1, cal2, atol=1e-12)
    assert np.allclose(s1[:150], s2[:150], atol=1e-12)
    assert not np.allclose(s1[150:], s2[150:])


def test_prefix_block_bootstrap_matches_naive():
    """Prefix-sum block bootstrap must reproduce naive concatenation identically."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "e18", ROOT / "scripts" / "24_validate_real_drift.py")
    e18 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e18)

    rng = np.random.default_rng(7)
    n, blk, n_boot, seed = 600, 30, 80, 17
    y = (rng.random(n) < 0.08).astype(int)
    pa = (rng.random(n) < 0.12).astype(int)
    pb = (rng.random(n) < 0.10).astype(int)

    for key in ("recall", "f1"):
        fast = e18.block_bootstrap_paired(y, pa, pb, metric_key=key,
                                          n_boot=n_boot, block=blk, seed=seed)
        r2 = np.random.default_rng(seed)
        starts = r2.integers(0, n - blk + 1, size=(n_boot, n // blk))
        naive_diffs = []
        for row in starts:
            idx = np.concatenate([np.arange(s, s + blk) for s in row])
            naive_diffs.append(
                e18.point_metrics(y[idx], pa[idx])[key]
                - e18.point_metrics(y[idx], pb[idx])[key]
            )
        lo, hi = np.percentile(naive_diffs, [2.5, 97.5])
        assert abs(fast["boot_mean"] - float(np.mean(naive_diffs))) < 1e-12
        assert abs(fast["lo"] - float(lo)) < 1e-12
        assert abs(fast["hi"] - float(hi)) < 1e-12


def test_fit_gpd_scale_invariant_small_scale():
    """Grimshaw fit must not collapse to exponential for small-scale GPD excesses."""
    y = stats.genpareto.rvs(0.30, scale=1e-6, size=500, random_state=123)
    gamma, sigma = fit_gpd(y)
    g_sp, _, s_sp = stats.genpareto.fit(y, floc=0.0)
    assert abs(gamma - g_sp) < 0.05
    assert abs(sigma - s_sp) / s_sp < 0.10


def test_gpd_quantile_never_below_t():
    """When n*q/n_peaks >= 1 (q exceeds empirical tail rate), z_q must not drop below t."""
    assert gpd_quantile(q=0.02, gamma=0.2, sigma=0.5, t=1.5, n=1000, n_peaks=15) == 1.5
    assert gpd_quantile(q=0.01, gamma=0.2, sigma=0.5, t=1.5, n=1000, n_peaks=20) > 1.5


def test_bh_fdr_exact_step_up():
    """Exact Benjamini-Hochberg step-up verification."""
    assert list(bh_fdr([0.001, 0.04, 0.045, 0.5], alpha=0.05)) == [True, False, False, False]
    assert list(bh_fdr([0.001, 0.01, 0.03, 0.5], alpha=0.05)) == [True, True, True, False]
    assert list(bh_fdr([], alpha=0.05)) == []


def test_causal_calibration_on_stream():
    """Causal calibrate_on_stream must converge near target on stationary streams."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "e18", ROOT / "scripts" / "24_validate_real_drift.py")
    e18 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e18)

    rng = np.random.default_rng(11)
    fit_s = rng.exponential(scale=1.0, size=4000)
    cal_s = rng.exponential(scale=1.0, size=4000)
    res = e18.calibrate_on_stream("rolling_quantile", fit_s, cal_s, target=0.01)
    assert res["converged"] is True
    assert 0.0085 <= res["calib_fpr"] <= 0.0115
