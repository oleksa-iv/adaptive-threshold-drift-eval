# -*- coding: utf-8 -*-
"""Normal-regime telemetry generator for the simulated IoT-based CPS.

Implements the synthetic CPS telemetry generator: five coupled sensors driven by a slow latent
load mode, daily/weekly seasonality, AR(1) sensor noise, and a configurable
SLOW DRIFT OF THE NORM that is deliberately *not* an anomaly — it is the main
independent variable of the study.

All randomness goes through an explicit numpy Generator; no global seeding.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.signal import lfilter

from .config import (
    SENSORS, SENSOR_KEYS, D, P_DAY, P_WEEK, RHO_LOAD,
    ENERGY_K_TEMP, ENERGY_K_VIB, VIB_HETERO, VIB_HETERO_CAP,
    P_SLOW_FACTOR, DRIFT_WAVE_MAX, DRIFT_NOISE_MAX, DRIFT_GAIN_MAX,
    DRIFT_SEASON_MAX, Scenario,
)


def _ar1(n: int, rho: float, rng: np.random.Generator,
         burn: Optional[int] = None) -> np.ndarray:
    """Unit-variance AR(1) sequence, burn-in discarded.

    e[t] = rho·e[t-1] + sqrt(1-rho²)·u[t],  Var(e) = 1.
    """
    if burn is None:
        burn = int(min(20000, max(200, 5.0 / max(1e-9, 1.0 - rho))))
    u = rng.standard_normal(n + burn)
    c = np.sqrt(1.0 - rho * rho)
    # e = lfilter([c], [1, -rho], u); the transient is inside the burn-in
    e = lfilter([c], [1.0, -rho], u)
    return e[burn:]


def _drift_profiles(n: int, magnitude: float, components: Sequence[str],
                    rng: np.random.Generator) -> dict:
    """Four multiplicative/additive degradation profiles, each shape (n, D).

    Returns
        level  — additive offset in units of σ_ref
        noise  — multiplier on the noise scale   (≥ 1, one-sided by design)
        gain   — multiplier on the load coupling (may go either way)
        season — multiplier on seasonal amplitude (may go either way)

    A pure level offset is tracked out by the EWMA residual, so on its own it
    would leave the detector's score distribution — and therefore the whole
    static-vs-adaptive comparison — unchanged. The other three components are
    what actually move that distribution, which is why drift is modelled as
    degradation rather than as a shift.
    """
    ramp = (np.arange(n, dtype=float) / n)[:, None]
    ones = np.ones((n, D))
    out = {"level": np.zeros((n, D)), "noise": ones.copy(),
           "gain": ones.copy(), "season": ones.copy()}
    if magnitude == 0.0 or not components:
        return out

    g = magnitude
    if "level" in components:
        slope = rng.uniform(-1.0, 1.0, size=D)
        wave = rng.uniform(0.0, DRIFT_WAVE_MAX, size=D)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=D)
        t = np.arange(n, dtype=float)[:, None]
        p_slow = P_SLOW_FACTOR * n
        out["level"] = g * (slope[None, :] * ramp
                            + wave[None, :] * np.sin(2.0 * np.pi * t / p_slow
                                                     + phase[None, :]))
    if "noise" in components:
        a = rng.uniform(0.0, DRIFT_NOISE_MAX, size=D)
        out["noise"] = 1.0 + g * a[None, :] * ramp
    if "gain" in components:
        d = rng.uniform(-DRIFT_GAIN_MAX, DRIFT_GAIN_MAX, size=D)
        out["gain"] = 1.0 + g * d[None, :] * ramp
    if "season" in components:
        e = rng.uniform(-DRIFT_SEASON_MAX, DRIFT_SEASON_MAX, size=D)
        out["season"] = 1.0 + g * e[None, :] * ramp
    return out


def simulate_normal(scenario: Scenario, rng: np.random.Generator) -> dict:
    """Generate anomaly-free telemetry for the full horizon (warm-up + stream).

    Returns a dict with:
        x          (n, D) float64 — telemetry in natural units
        z          (n,)   float64 — latent load mode (diagnostics only)
        drift      (n, D) float64 — applied level offset, natural units
        sigma_ref  (D,)   float64 — reference noise scales
        drift_profiles dict — the four degradation profiles (diagnostics)
    """
    n = scenario.n_total
    noise_scale = scenario.noise_scale
    t = np.arange(n, dtype=float)

    z = _ar1(n, RHO_LOAD, rng)
    sigma_ref = np.array([s.sigma for s in SENSORS])
    prof = _drift_profiles(n, scenario.drift_magnitude,
                           scenario.drift_components, rng)
    drift = prof["level"] * sigma_ref[None, :]

    x = np.empty((n, D))
    for j, spec in enumerate(SENSORS):
        season_mult = prof["season"][:, j]
        seasonal = (
            spec.mu
            + season_mult * spec.amp_day
            * np.sin(2.0 * np.pi * t / P_DAY + spec.phase_day)
            + season_mult * spec.amp_week
            * np.sin(2.0 * np.pi * t / P_WEEK + spec.phase_day * 0.5)
        )
        eps = _ar1(n, spec.rho, rng) * spec.sigma * noise_scale * prof["noise"][:, j]
        if spec.key == "V":
            # vibration noise grows with the load mode (heteroscedastic)
            eps = eps * (1.0 + VIB_HETERO * np.minimum(z * z, VIB_HETERO_CAP))
        x[:, j] = (seasonal
                   + prof["gain"][:, j] * spec.load_gain * spec.sigma * z
                   + drift[:, j]
                   + eps)

    # energy consumption reacts to the realised temperature and vibration
    i_t, i_v, i_e = SENSOR_KEYS.index("T"), SENSOR_KEYS.index("V"), SENSOR_KEYS.index("E")
    mu_t, mu_v = SENSORS[i_t].mu, SENSORS[i_v].mu
    x[:, i_e] += (ENERGY_K_TEMP * np.maximum(x[:, i_t] - mu_t, 0.0)
                  + ENERGY_K_VIB * np.maximum(x[:, i_v] - mu_v, 0.0))

    return {"x": x, "z": z, "drift": drift, "sigma_ref": sigma_ref,
            "drift_profiles": prof}


def make_rng(seed: int, stream: int = 0) -> np.random.Generator:
    """Independent generator per (seed, stream) — reproducible and decorrelated.

    stream 0 = normal telemetry, 1 = anomaly injection, 2 = detector stochastics.
    """
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, stream])))
