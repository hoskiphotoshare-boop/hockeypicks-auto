"""Structured model calibration metadata.

Borrowed from the NFL-ML ``models/calibration.json`` pattern. Each model entry
records whether Platt/temperature calibration is enabled for inference, plus the
out-of-fold RMSE before and after calibration and the CV RMSE used to decide.

The pipeline rewrites this file on each training run. ``enabled`` is derived from
whether calibration measurably reduces RMSE; models calibrated by construction
(temperature scaling) can be forced enabled via ``force_enabled=True``.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
        if f != f:  # NaN
            return default
        return f
    except (TypeError, ValueError):
        return default


def build_calibration_entry(
    *,
    model: str,
    rmse_before: float,
    rmse_after: float,
    cv_rmse: float | None = None,
    a: float = 1.0,
    b: float = 0.0,
    n: int = 0,
    min_improvement: float = 1e-4,
    force_enabled: bool = False,
) -> dict[str, Any]:
    """Build one calibration record with an auto-derived ``enabled`` flag.

    ``enabled`` is true when ``rmse_after`` improves on ``rmse_before`` by at
    least ``min_improvement`` (absolute), or unconditionally when
    ``force_enabled`` is set (for models calibrated by construction, e.g.
    temperature scaling on the pairwise ensemble). This mirrors the NFL gate
    where calibration that did not beat the uncalibrated CV RMSE was left
    disabled.
    """
    rb = _safe_float(rmse_before)
    ra = _safe_float(rmse_after)
    improved = (rb - ra) >= float(min_improvement)
    return {
        "model": model,
        "a": round(_safe_float(a, 1.0), 6),
        "b": round(_safe_float(b), 6),
        "n": int(n),
        "enabled": bool(improved or force_enabled),
        "rmse_before": round(rb, 6),
        "rmse_after": round(ra, 6),
        "rmse_cv": round(_safe_float(cv_rmse, rb), 6),
        "improvement": round(rb - ra, 6),
    }


def build_calibration_manifest(
    entries: list[dict[str, Any]],
    *,
    trained_utc: str | None = None,
    source: str = "pipeline",
) -> dict[str, Any]:
    """Assemble the full manifest with a top-level timestamp."""
    return {
        "trained_utc": trained_utc or datetime.now(timezone.utc).isoformat(),
        "source": source,
        "entries": entries,
    }


def save_calibration_manifest(manifest: dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def load_calibration_manifest(path: str) -> dict[str, Any]:
    if not os.path.exists(path):
        return {"trained_utc": None, "source": None, "entries": []}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def enabled_models(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return only the entries with ``enabled: true`` keyed by model name."""
    return {
        str(e.get("model")): e
        for e in (manifest.get("entries") or [])
        if e.get("enabled")
    }