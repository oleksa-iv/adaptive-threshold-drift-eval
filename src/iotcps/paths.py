# -*- coding: utf-8 -*-
"""Project paths and small IO helpers. Scripts are run from the project root."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DATA_REAL = Path(os.environ.get("IOTCPS_DATA_REAL", DATA / "real"))
OUTPUTS = ROOT / "outputs"
RAW = OUTPUTS / "raw"


_CONSOLE_WRAPPED = False


def console_utf8() -> None:
    """Force UTF-8 on stdout/stderr — the Windows console defaults to cp1251.

    Idempotent. A second call used to wrap the same buffer again; the first
    wrapper was then garbage-collected and CLOSED the shared buffer, so every
    later print failed — including the traceback of whatever had gone wrong.
    That happens as soon as one script imports another (scripts 21 and 22 do).
    """
    global _CONSOLE_WRAPPED
    if _CONSOLE_WRAPPED:
        return
    import io as _io
    import sys
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if hasattr(stream, "buffer"):
            setattr(sys, name, _io.TextIOWrapper(
                stream.buffer, encoding="utf-8", errors="replace", line_buffering=True))
    _CONSOLE_WRAPPED = True


def ensure_dirs() -> None:
    for p in (OUTPUTS, RAW):
        p.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               default=_default), encoding="utf-8")
    return path


def _default(obj: Any):
    import numpy as np
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)}")
