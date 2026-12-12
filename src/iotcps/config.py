# -*- coding: utf-8 -*-
"""Frozen configuration for the CPS simulator, detectors and experiment grid.

Single source of truth for every constant used in the experimental protocol.
Hyperparameters here are fixed on TUNING_SEEDS and must not be changed after
looking at reported results (fixed before evaluation).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Tuple

# ── time base ────────────────────────────────────────────────────────────────
P_DAY = 1440           # samples per day (one sample per minute)
P_WEEK = 7 * P_DAY

N_WARM = 7 * P_DAY      # 10 080 — one week, anomaly-free, used for training
N_STREAM = 42 * P_DAY   # 60 480 — six weeks, online evaluation
# Six weeks rather than three: at the lowest contamination level (0.5 %) a
# shorter stream yields too few anomalous EVENTS for event-level recall to be
# estimable per seed.

# ── seeds ────────────────────────────────────────────────────────────────────
REPORT_SEEDS = tuple(range(30))        # the only seeds whose numbers are reported
TUNING_SEEDS = tuple(range(9000, 9010))  # hyperparameter selection, never reported


# ── sensors ──────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class SensorSpec:
    """One telemetry channel of the simulated CPS.

    sigma is the REFERENCE noise scale (noise_level == 'medium'). Anomaly
    amplitudes and drift magnitudes are expressed in units of this reference,
    never in units of the actually-applied noise — otherwise raising the noise
    level would raise anomaly amplitude with it and the noise factor would have
    no effect on detectability.
    """
    key: str
    unit: str
    mu: float           # baseline level
    amp_day: float      # daily seasonal amplitude
    amp_week: float     # weekly seasonal amplitude
    phase_day: float    # daily phase, radians
    sigma: float        # reference noise scale (natural units)
    rho: float          # AR(1) autocorrelation of the noise
    load_gain: float    # coupling to the latent load mode, in units of sigma


SENSORS: Tuple[SensorSpec, ...] = (
    SensorSpec("T", "°C",  22.0,  4.0,  0.8, 0.0,          0.35, 0.90,  1.5),
    SensorSpec("H", "%",   55.0,  8.0,  1.5, 3.14159265,   1.20, 0.85, -1.2),
    SensorSpec("P", "kPa", 101.3, 0.30, 0.10, 1.0,         0.08, 0.97,  0.8),
    SensorSpec("V", "mm/s", 4.50, 0.40, 0.08, 2.0,         0.25, 0.60,  2.5),
    SensorSpec("E", "W",  850.0, 60.0, 12.0, 0.4,         12.00, 0.70,  2.0),
)
SENSOR_KEYS: Tuple[str, ...] = tuple(s.key for s in SENSORS)
D = len(SENSORS)

RHO_LOAD = 0.995        # latent load mode: slow relative to the noise
ENERGY_K_TEMP = 6.0     # W per °C above baseline (cooling effort)
ENERGY_K_VIB = 20.0     # W per mm/s above baseline (drive effort)
VIB_HETERO = 0.35       # heteroscedasticity of vibration vs latent load
VIB_HETERO_CAP = 4.0    # cap on z² so the multiplier stays ≤ 1 + 0.35·4 = 2.4

# ── experiment factors ───────────────────────────────────────────────────────
NOISE_LEVELS = {"low": 0.6, "medium": 1.0, "high": 1.8}

# named drift presets; the central figure sweeps drift_magnitude continuously
DRIFT_LEVELS = {"stationary": 0.0, "weak": 1.5, "strong": 4.0}
DRIFT_SWEEP = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

CONTAMINATION_LEVELS = (0.005, 0.02, 0.05)

# ── drift of the norm: a sensor-DEGRADATION model, not just a level shift ────
# A pure level shift is absorbed by the EWMA residual and would leave the score
# distribution unchanged — the research question would then be vacuous. Real
# ageing changes more than the level, so drift is decomposed into four
# components, each switchable so that E3c can attribute the effect to them.
#
#   level  — additive offset b_j(t): linear ramp + slow wave
#   noise  — noise scale grows, σ_j(t) = σ_j·(1 + g·a_j·t/N), a_j ≥ 0
#   gain   — coupling to the latent load changes, c_j(t) = c_j·(1 + g·d_j·t/N)
#   season — seasonal amplitude changes, A_j(t) = A_j·(1 + g·e_j·t/N)
#
# `noise` is one-sided (degradation only increases noise); that asymmetry is a
# physical assumption and is reported as such — the component ablation exists
# precisely so its share of the effect is visible rather than assumed.
DRIFT_COMPONENTS: Tuple[str, ...] = ("level", "noise", "gain", "season")
P_SLOW_FACTOR = 3.0      # period of the slow drift wave = 3 × full horizon
DRIFT_WAVE_MAX = 0.5     # wave amplitude ≤ 0.5 of the linear drift magnitude
# Fixed on TUNING_SEEDS before evaluation. At g = 4 ("strong") this means, over six
# weeks: level offset up to 1.5·g σ (6σ at g = 4, which is the bound E0 checks
# against), noise +20 %, load coupling ±12 %, seasonal
# amplitude ±8 % — plausible ageing for inexpensive field sensors. Earlier,
# larger settings drove the static-threshold false-alarm rate above 0.5, which
# describes a broken deployment rather than drift and made the comparison
# uninformative.
#
# Measured on tuning seeds, the dominant driver of false-alarm inflation is
# `level`, not `noise`: the analytical-redundancy residual cannot distinguish a
# slow single-channel calibration drift from a very slow bias fault — they are
# the same signal at different time scales. That is a property of the detector
# worth reporting, and E3c attributes the effect to components explicitly.
DRIFT_NOISE_MAX = 0.05   # per unit g: σ may grow by up to 5 %
DRIFT_GAIN_MAX = 0.03    # per unit g: load coupling may change by ±3 %
DRIFT_SEASON_MAX = 0.02  # per unit g: seasonal amplitude may change by ±2 %

# ── anomalies ────────────────────────────────────────────────────────────────
ANOMALY_TYPES: Tuple[str, ...] = (
    "point_spike", "bias", "gradual_drift", "stuck_at", "noise_burst", "dropout",
)

# Event durations are in samples = minutes. They are deliberately short
# (tens of minutes — transient sensor faults): a fixed contamination budget
# spent on long events yields only a handful of them per run, and event-level
# recall then has no resolution. Mean length over a uniform type mix ≈ 33.
# Amplitudes fixed on TUNING_SEEDS so that the detectors sit at a usable
# operating point in the stationary case (PR-AUC ≈ 0.30 against a 0.02 base
# rate, event recall ≈ 0.75). With weaker anomalies every method scored near
# chance and differences between threshold rules were unmeasurable.
ANOMALY_PARAMS = {
    # amp_range: multiples of the REFERENCE sigma; len_range: samples
    "point_spike":   {"amp_range": (6.0, 12.0), "len_range": (1, 1)},
    "bias":          {"amp_range": (3.0, 6.0), "len_range": (10, 60)},
    "gradual_drift": {"amp_range": (4.0, 8.0), "len_range": (30, 120)},
    "stuck_at":      {"amp_range": (0.0, 0.0), "len_range": (10, 60)},
    "noise_burst":   {"amp_range": (4.0, 8.0), "len_range": (10, 60)},
    "dropout":       {"amp_range": (0.0, 0.0), "len_range": (5, 30)},
}
EVENT_BUFFER = 60       # minimum gap between anomalous events, samples

# ── features ─────────────────────────────────────────────────────────────────
EWMA_WINDOW = 60        # w for the residual EWMA, samples
EWMA_VAR_WINDOW = 240   # slower EWMA for local variability

# ── detectors / thresholds ───────────────────────────────────────────────────
IFOREST_ESTIMATORS = 100
IFOREST_MAX_SAMPLES = 256
OCSVM_NU = 0.05
OCSVM_GAMMA = "scale"
OCSVM_FIT_SUBSAMPLE = 3000   # OC-SVM fit is O(n²): warm-up is subsampled

ALPHA_HYBRID = 0.5      # S = α·S_IF + (1−α)·S_residual
GAMMA = 0.01            # nominal alarm rate; τ = Q_{1−γ}
WINDOW_ADAPTIVE = 2 * P_DAY   # 2880 — sliding window of the adaptive threshold
KAPPA_FLOOR = 0.5       # floor sits halfway between warm-up median and τ_fixed

# ── SPOT / DSPOT competitor (Siffer et al., KDD 2017) ───────────────────────
# q is set to GAMMA so the competitor targets the SAME alarm budget; `level` is
# the POT level (quantile of the calibration batch treated as "the tail").
# DSPOT_DEPTH is the moving-average depth of the drift model.
SPOT_LEVEL = 0.98
# The paper refits the GPD on every new peak. Under strong drift plain SPOT
# flags a third of the stream, so peaks arrive in the tens of thousands and a
# single run cost over two minutes — hours across the grid. Refitting every
# 10th peak was measured on tuning seeds to move the threshold by 0.006 sd,
# i.e. nothing, and is what makes the competitor affordable to run 30 times.
SPOT_REFIT_EVERY = 10
# Fixed on TUNING_SEEDS by scripts/08_tune_competitor.py — the competitor gets
# the same treatment our own hyperparameters got.
#   depth: 450 maximised event recall on tuning seeds (100/450/1440/2880 tried)
#   q:     0.00293, NOT γ. Out of the box q = γ makes DSPOT fire at 0.030 —
#          three times the shared alarm budget — and the extra recall it buys
#          is paid for in false alarms. Calibrating it back onto the budget
#          costs DSPOT recall (0.755 → 0.684 on tuning seeds), which is the
#          honest price of comparing at equal operator load.
DSPOT_DEPTH = 450
DSPOT_Q = 0.00293

# ── H3 budget (edge node) ────────────────────────────────────────────────────
T_MAX_US_PER_SAMPLE = 1000.0   # 1 ms per sample
MODEL_SIZE_MAX_KB = 1024.0     # 1 MB

# ── H2 equivalence margin ────────────────────────────────────────────────────
DELTA_RECALL = 0.05

BOOTSTRAP_REPLICATES = 10000


@dataclass(frozen=True)
class Scenario:
    """One cell of the factorial design (a data-generating configuration)."""
    drift_magnitude: float = 0.0
    noise_level: str = "medium"
    contamination: float = 0.02
    anomaly_types: Tuple[str, ...] = ANOMALY_TYPES
    drift_components: Tuple[str, ...] = DRIFT_COMPONENTS
    n_warm: int = N_WARM
    n_stream: int = N_STREAM
    # Multiplies every anomaly type's length range. 1.0 is the original design:
    # mean event 31.8 samples on the reporting seeds, i.e. about 1.1·γ·W with
    # γ·W = 28.8 — comparable to, not shorter than, the window quantile's reach.
    # Larger values produce events long enough to contaminate the rolling
    # quantile's window, as the HAI attacks do (median 172 s); ×5 gives 154.4
    # samples = 5.4·γ·W. Added for E15; the default reproduces every earlier
    # result bit-for-bit.
    length_scale: float = 1.0
    # Multiplies the amplitude of the ADDITIVE anomaly types (point_spike, bias,
    # gradual_drift, noise_burst). Length alone does not reproduce the HAI
    # failure: HAI attacks are long AND stronger. As the share of anomalous
    # samples above the best constant threshold (the oracle's point-wise recall
    # at g = 0): 0.54 on HAI (E14) vs 0.38–0.40 for the synthetic anomalies at
    # any length, 0.60–0.63 at ×2 (E15). stuck_at and dropout replace the value
    # rather than add to it and are unaffected. Default 1.0 is bit-for-bit.
    amp_scale: float = 1.0

    @property
    def noise_scale(self) -> float:
        return NOISE_LEVELS[self.noise_level]

    @property
    def n_total(self) -> int:
        return self.n_warm + self.n_stream

    def to_dict(self) -> dict:
        d = asdict(self)
        d["anomaly_types"] = list(self.anomaly_types)
        d["drift_components"] = list(self.drift_components)
        return d
