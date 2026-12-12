# -*- coding: utf-8 -*-
"""Anomaly injection with exact ground truth (Section 3.3 of the paper).

Anomalies are injected ONLY into the stream segment — the warm-up stays clean,
which is the standard semi-supervised assumption for CPS monitoring.

Each event touches exactly one sensor. That is the harder and more informative
setting: a jump in one channel that is not matched by the others contradicts
the latent load mode, so cross-sensor structure carries real signal.

Placement is exact rather than rejection-sampled: event lengths are drawn
first, the leftover space is partitioned into gaps by stars-and-bars, so
events never overlap and are separated by at least EVENT_BUFFER samples.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .config import (
    ANOMALY_PARAMS, EVENT_BUFFER, SENSOR_KEYS, D, Scenario,
)


def _draw_event_lengths(rng: np.random.Generator, types: Sequence[str],
                        target_points: int, max_events: int,
                        length_scale: float = 1.0) -> List[Tuple[str, int]]:
    """Draw (type, length) pairs until the target anomalous-point budget is met.

    The final event is trimmed to the remaining budget where its type allows it.
    Without that, drawing whole events overshoots the target by roughly half an
    event length — negligible on a six-week stream, but a fifth of the budget at
    the lowest contamination level on a short one.
    """
    events: List[Tuple[str, int]] = []
    total = 0
    while total < target_points and len(events) < max_events:
        kind = str(rng.choice(types))
        lo, hi = ANOMALY_PARAMS[kind]["len_range"]
        if length_scale != 1.0:
            # scale only when asked: the default path must consume the RNG and
            # produce lengths exactly as before, so earlier runs reproduce
            lo = max(1, int(round(lo * length_scale)))
            hi = max(lo, int(round(hi * length_scale)))
        length = int(rng.integers(lo, hi + 1))
        remaining = target_points - total
        if length > remaining:
            length = int(np.clip(remaining, lo, hi))
        events.append((kind, length))
        total += length
    return events


def _place(rng: np.random.Generator, lengths: Sequence[int],
           span: int, buffer: int) -> np.ndarray:
    """Non-overlapping start offsets inside [0, span) with a minimum gap.

    Stars-and-bars: the free space left after reserving every event and every
    mandatory buffer is split uniformly at random into K+1 gaps.
    """
    k = len(lengths)
    if k == 0:
        return np.zeros(0, dtype=int)
    occupied = int(np.sum(lengths)) + k * buffer
    free = span - occupied
    if free < 0:
        raise ValueError(
            f"cannot place {k} events ({occupied} samples) inside span {span}; "
            "lower contamination or lengthen the stream")
    # K+1 non-negative integers summing to `free`
    cuts = np.sort(rng.integers(0, free + 1, size=k))
    gaps = np.diff(np.concatenate(([0], cuts, [free])))
    starts = np.empty(k, dtype=int)
    cursor = 0
    for i in range(k):
        cursor += int(gaps[i])
        starts[i] = cursor
        cursor += int(lengths[i]) + buffer
    return starts


def _apply(x: np.ndarray, kind: str, t0: int, length: int, ch: int,
           sigma_ref: np.ndarray, mu: float, rng: np.random.Generator,
           amp_scale: float = 1.0) -> None:
    """Mutate x[t0:t0+length, ch] in place according to the anomaly type.

    `amp_scale` multiplies the amplitude AFTER it is drawn, so the random stream
    is consumed exactly as before and amp_scale = 1.0 is bit-for-bit identical.
    """
    lo, hi = ANOMALY_PARAMS[kind]["amp_range"]
    sign = 1.0 if rng.random() < 0.5 else -1.0
    sl = slice(t0, t0 + length)

    if kind == "point_spike":
        amp = rng.uniform(lo, hi) * amp_scale
        x[sl, ch] += sign * amp * sigma_ref[ch]
    elif kind == "bias":
        amp = rng.uniform(lo, hi) * amp_scale
        x[sl, ch] += sign * amp * sigma_ref[ch]
    elif kind == "gradual_drift":
        amp = rng.uniform(lo, hi) * amp_scale
        ramp = np.arange(1, length + 1, dtype=float) / length
        x[sl, ch] += sign * amp * sigma_ref[ch] * ramp
    elif kind == "stuck_at":
        x[sl, ch] = x[t0 - 1, ch] if t0 > 0 else x[t0, ch]
    elif kind == "noise_burst":
        mult = rng.uniform(lo, hi)
        x[sl, ch] += (mult - 1.0) * amp_scale * sigma_ref[ch] * rng.standard_normal(length)
    elif kind == "dropout":
        x[sl, ch] = mu
    else:  # pragma: no cover - guarded by config
        raise ValueError(f"unknown anomaly type: {kind}")


def inject(x: np.ndarray, scenario: Scenario, sigma_ref: np.ndarray,
           rng: np.random.Generator) -> dict:
    """Inject anomalies into the stream segment of x (modifies a copy).

    Returns dict with:
        x        (n, D)      telemetry with anomalies
        y        (n,)  int8  point-wise ground truth over the FULL horizon
        events   list[dict]  one record per injected event
    """
    from .config import SENSORS

    x = np.array(x, copy=True)
    n_warm, n_stream = scenario.n_warm, scenario.n_stream
    y = np.zeros(x.shape[0], dtype=np.int8)

    types = tuple(scenario.anomaly_types)
    target = int(round(scenario.contamination * n_stream))
    # keep total reserved space (events + buffers) safely inside the stream
    max_events = max(1, n_stream // (EVENT_BUFFER + 2))
    draws = _draw_event_lengths(rng, types, target, max_events,
                                getattr(scenario, "length_scale", 1.0))
    if not draws:
        return {"x": x, "y": y, "events": []}

    kinds = [k for k, _ in draws]
    lengths = [ln for _, ln in draws]
    starts = _place(rng, lengths, n_stream, EVENT_BUFFER)

    events = []
    for eid, (kind, length, s) in enumerate(zip(kinds, lengths, starts)):
        ch = int(rng.integers(0, D))
        t0 = n_warm + int(s)
        _apply(x, kind, t0, length, ch, sigma_ref, SENSORS[ch].mu, rng,
               getattr(scenario, "amp_scale", 1.0))
        y[t0:t0 + length] = 1
        events.append({
            "event_id": eid, "anomaly_type": kind, "channel": SENSOR_KEYS[ch],
            "channel_idx": ch, "t0": t0, "length": length, "t_end": t0 + length,
        })

    return {"x": x, "y": y, "events": events}


def realised_contamination(y: np.ndarray, scenario: Scenario) -> float:
    """Share of anomalous samples actually realised in the stream segment."""
    return float(y[scenario.n_warm:].mean())
