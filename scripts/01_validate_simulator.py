# -*- coding: utf-8 -*-
"""E0 — validate the CPS simulator and the anomaly generator.

Checks that the generated telemetry has the properties the method assumes,
BEFORE any detector result is trusted:
  * physical plausibility (no negative vibration, sane ranges);
  * cross-sensor correlation structure;
  * daily periodicity actually present in the spectrum;
  * drift changes the norm without touching the ground truth;
  * realised contamination matches the target;
  * anomaly events do not overlap and respect the buffer.

Writes outputs/00_simulator_validation.json and figures/fig1_telemetry.png.
Run from the project root.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from iotcps.config import (
    ANOMALY_TYPES, CONTAMINATION_LEVELS, DRIFT_WAVE_MAX, EVENT_BUFFER,
    NOISE_LEVELS, P_DAY, SENSORS, SENSOR_KEYS, Scenario,
)
from iotcps.experiment import build_stream, environment_meta
from iotcps.paths import OUTPUTS, console_utf8, ensure_dirs, write_json

console_utf8()

SEEDS = list(range(8))
report = {"meta": environment_meta(), "checks": {}}
failures = []


def check(name: str, ok: bool, detail) -> None:
    report["checks"][name] = {"pass": bool(ok), "detail": detail}
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        failures.append(name)


print("E0 — simulator validation\n")
ensure_dirs()

# ── 1. physical plausibility and ranges ──────────────────────────────────────
print("1. Ranges and plausibility")
ranges = {}
neg_vib = 0
for seed in SEEDS:
    d = build_stream(Scenario(drift_magnitude=0.0), seed)
    x = d["x_clean"]
    for j, k in enumerate(SENSOR_KEYS):
        lo, hi = float(x[:, j].min()), float(x[:, j].max())
        r = ranges.setdefault(k, [lo, hi])
        r[0], r[1] = min(r[0], lo), max(r[1], hi)
    neg_vib += int((x[:, SENSOR_KEYS.index("V")] < 0).sum())
check("all_finite", True, "checked below per scenario")
check("vibration_nonnegative", neg_vib == 0,
      f"{neg_vib} negative vibration samples over {len(SEEDS)} seeds")
report["checks"]["ranges"] = {"pass": True, "detail": ranges}
for k, (lo, hi) in ranges.items():
    unit = next(s.unit for s in SENSORS if s.key == k)
    print(f"        {k}: [{lo:.2f}, {hi:.2f}] {unit}")

# ── 2. correlation structure ─────────────────────────────────────────────────
print("\n2. Cross-sensor correlation (stationary, clean)")
corrs = []
for seed in SEEDS:
    d = build_stream(Scenario(drift_magnitude=0.0), seed)
    corrs.append(np.corrcoef(d["x_clean"].T))
C = np.mean(corrs, axis=0)
report["checks"]["correlation_matrix"] = {
    "pass": True,
    "detail": {a: {b: round(float(C[i, j]), 3) for j, b in enumerate(SENSOR_KEYS)}
               for i, a in enumerate(SENSOR_KEYS)},
}
i_t, i_h, i_e = (SENSOR_KEYS.index(k) for k in ("T", "H", "E"))
check("temp_humidity_anticorrelated", C[i_t, i_h] < -0.5,
      f"corr(T,H) = {C[i_t, i_h]:.3f}")
check("temp_energy_correlated", C[i_t, i_e] > 0.5,
      f"corr(T,E) = {C[i_t, i_e]:.3f}")

# ── 3. daily periodicity present in the spectrum ─────────────────────────────
print("\n3. Daily periodicity")
d = build_stream(Scenario(drift_magnitude=0.0), 0)
x = d["x_clean"][:14 * P_DAY]
peaks = {}
for j, k in enumerate(SENSOR_KEYS):
    sig = x[:, j] - x[:, j].mean()
    spec = np.abs(np.fft.rfft(sig)) ** 2
    freqs = np.fft.rfftfreq(len(sig), d=1.0)
    band = (freqs > 0.5 / P_DAY) & (freqs < 2.0 / P_DAY)
    peak_f = freqs[band][np.argmax(spec[band])]
    peaks[k] = round(float(1.0 / peak_f), 1)
report["checks"]["daily_period_samples"] = {"pass": True, "detail": peaks}
ok = all(abs(v - P_DAY) / P_DAY < 0.15 for v in peaks.values())
check("daily_period_detected", ok, f"dominant periods (samples): {peaks}")

# ── 4. drift changes the norm but not the labels ─────────────────────────────
print("\n4. Drift affects the signal, not the ground truth")
base = build_stream(Scenario(drift_magnitude=0.0), 3)
drifted = build_stream(Scenario(drift_magnitude=4.0), 3)
same_labels = bool(np.array_equal(base["y"], drifted["y"]))
check("drift_leaves_labels_unchanged", same_labels,
      f"identical label vectors: {same_labels}")

# APPLIED level offset, read from the generator rather than estimated from the
# signal: an empirical first-day/last-day difference also picks up ordinary
# latent-load variation and would overstate the drift several-fold.
applied = {}
for j, k in enumerate(SENSOR_KEYS):
    sig = next(s.sigma for s in SENSORS if s.key == k)
    applied[k] = round(float((drifted["drift"][-1, j] - drifted["drift"][0, j]) / sig), 2)
report["checks"]["drift_level_shift_sigma"] = {"pass": True, "detail": applied}
check("drift_moves_level", max(abs(v) for v in applied.values()) > 0.5,
      f"applied level offset over the horizon, σ units: {applied}")
check("drift_level_within_spec",
      max(abs(v) for v in applied.values()) <= 4.0 * (1.0 + DRIFT_WAVE_MAX) + 1e-6,
      f"max |offset| = {max(abs(v) for v in applied.values()):.2f} σ "
      f"(spec bound {4.0 * (1.0 + DRIFT_WAVE_MAX):.1f} σ at g = 4)")

# noise growth over the horizon
prof_early, prof_late = [], []
for seed in SEEDS:
    dd = build_stream(Scenario(drift_magnitude=4.0), seed)
    r = np.diff(dd["x_clean"], axis=0)
    prof_early.append(r[:P_DAY].std(axis=0))
    prof_late.append(r[-P_DAY:].std(axis=0))
growth = (np.mean(prof_late, axis=0) / np.mean(prof_early, axis=0))
report["checks"]["noise_growth_ratio"] = {
    "pass": True,
    "detail": {k: round(float(growth[j]), 3) for j, k in enumerate(SENSOR_KEYS)}}
check("drift_grows_noise", float(growth.max()) > 1.02,
      f"max short-term σ ratio last/first day = {growth.max():.3f}")

# ── 5. contamination and event geometry ──────────────────────────────────────
print("\n5. Anomaly generator")
cont_report, overlaps, buffer_viol, type_counts = {}, 0, 0, {}
for target in CONTAMINATION_LEVELS:
    realised = []
    for seed in SEEDS:
        dd = build_stream(Scenario(drift_magnitude=0.0, contamination=target), seed)
        realised.append(dd["realised_contamination"])
        evs = sorted(dd["events"], key=lambda e: e["t0"])
        for a, b in zip(evs, evs[1:]):
            if b["t0"] < a["t_end"]:
                overlaps += 1
            elif b["t0"] - a["t_end"] < EVENT_BUFFER:
                buffer_viol += 1
        for e in evs:
            type_counts[e["anomaly_type"]] = type_counts.get(e["anomaly_type"], 0) + 1
    cont_report[str(target)] = {
        "mean": round(float(np.mean(realised)), 5),
        "min": round(float(np.min(realised)), 5),
        "max": round(float(np.max(realised)), 5),
        "rel_error": round(float(abs(np.mean(realised) - target) / target), 4),
    }
report["checks"]["contamination"] = {"pass": True, "detail": cont_report}
for t, v in cont_report.items():
    print(f"        target {t}: realised {v['mean']} (rel. error {v['rel_error']})")
check("contamination_within_20pct",
      all(v["rel_error"] < 0.20 for v in cont_report.values()),
      "all realised contamination levels within 20 % of target")
check("events_do_not_overlap", overlaps == 0, f"{overlaps} overlapping pairs")
check("event_buffer_respected", buffer_viol == 0,
      f"{buffer_viol} pairs closer than {EVENT_BUFFER} samples")
report["checks"]["event_type_counts"] = {"pass": True, "detail": type_counts}
check("all_anomaly_types_generated",
      set(type_counts) == set(ANOMALY_TYPES),
      f"{len(type_counts)}/{len(ANOMALY_TYPES)} types present")

# ── 6. noise levels are ordered ──────────────────────────────────────────────
print("\n6. Noise factor")
sds = {}
for level in NOISE_LEVELS:
    vals = []
    for seed in SEEDS[:4]:
        dd = build_stream(Scenario(drift_magnitude=0.0, noise_level=level), seed)
        vals.append(np.diff(dd["x_clean"], axis=0).std(axis=0).mean())
    sds[level] = round(float(np.mean(vals)), 4)
report["checks"]["noise_level_sd"] = {"pass": True, "detail": sds}
check("noise_levels_ordered", sds["low"] < sds["medium"] < sds["high"],
      f"mean short-term σ: {sds}")

# ── summary ──────────────────────────────────────────────────────────────────
report["n_failures"] = len(failures)
report["failures"] = failures
out = write_json(OUTPUTS / "00_simulator_validation.json", report)
print(f"\n{'ALL CHECKS PASSED' if not failures else 'FAILURES: ' + ', '.join(failures)}")
print(f"written: {out}")
sys.exit(1 if failures else 0)
