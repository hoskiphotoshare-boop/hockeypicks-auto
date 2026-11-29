#!/usr/bin/env python3
"""Rebuild ``models/calibration.json`` from the saved model artifacts.

The training pipeline writes the manifest itself, but this script lets CI or a
local run regenerate it without retraining (and gives a deterministic file for
tests/audits):

    python scripts/build_calibration_manifest.py
    python scripts/build_calibration_manifest.py --models-dir models
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model_calibration import (  # noqa: E402
    build_calibration_entry,
    build_calibration_manifest,
    save_calibration_manifest,
)


def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_bundle(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        import joblib

        return joblib.load(path)
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"Warning: could not load {path}: {exc}")
        return {}


def build_entries(models_dir: str) -> list[dict]:
    meta = _load_json(os.path.join(models_dir, "inference_meta.json"))
    line_metrics = meta.get("line_metrics") or {}
    pairwise = _load_bundle(os.path.join(models_dir, "pairwise_game_bundle.joblib"))
    pm = (pairwise or {}).get("metrics") or {}

    entries: list[dict] = []
    n_games = int(pm.get("games_trained", 0) or 0)

    if pm:
        raw_ll = float(pm.get("oof_log_loss_raw", 0.0) or 0.0)
        cal_ll = float(pm.get("oof_log_loss_calibrated", raw_ll) or raw_ll)
        entries.append(
            build_calibration_entry(
                model="pairwise_temperature",
                rmse_before=raw_ll,
                rmse_after=cal_ll,
                cv_rmse=cal_ll,
                a=1.0,
                b=float((pairwise or {}).get("optimal_T", 1.0) or 1.0),
                n=n_games,
                force_enabled=True,
            )
        )

    spread = line_metrics.get("spread") or {}
    if spread:
        entries.append(
            build_calibration_entry(
                model="spread",
                rmse_before=float(spread.get("base_brier", 0.0) or 0.0),
                rmse_after=float(spread.get("brier", 0.0) or 0.0),
                cv_rmse=float(spread.get("brier", 0.0) or 0.0),
                n=n_games,
            )
        )

    total = line_metrics.get("total") or {}
    if total:
        base_rates = total.get("base_rates") or {}
        brier_by_thr = total.get("brier") or {}
        p_base = float(base_rates.get("6", 0.5) or 0.5)
        base_b = p_base * (1.0 - p_base)
        after_b = float(brier_by_thr.get("6", base_b) or base_b)
        entries.append(
            build_calibration_entry(
                model="total_over_5_5",
                rmse_before=base_b,
                rmse_after=after_b,
                cv_rmse=after_b,
                n=n_games,
            )
        )
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", default="models")
    args = parser.parse_args()

    entries = build_entries(args.models_dir)
    if not entries:
        print("No model metrics found; calibration manifest not written.")
        return 1
    manifest = build_calibration_manifest(entries, source="rebuild_from_artifacts")
    out = os.path.join(args.models_dir, "calibration.json")
    save_calibration_manifest(manifest, out)
    enabled = [e["model"] for e in entries if e["enabled"]]
    print(f"Wrote {out} with {len(entries)} entries; enabled: {enabled or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())