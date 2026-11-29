"""Tests for the model calibration manifest helpers."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from src.model_calibration import (
    build_calibration_entry,
    build_calibration_manifest,
    enabled_models,
    load_calibration_manifest,
    save_calibration_manifest,
)


class TestCalibrationEntry(unittest.TestCase):
    def test_enabled_when_improves(self) -> None:
        e = build_calibration_entry(
            model="spread", rmse_before=0.30, rmse_after=0.28, cv_rmse=0.29, a=1.1, b=0.02, n=7000
        )
        self.assertTrue(e["enabled"])
        self.assertAlmostEqual(e["improvement"], 0.02, places=6)

    def test_disabled_when_no_improvement(self) -> None:
        e = build_calibration_entry(model="total", rmse_before=0.31, rmse_after=0.31)
        self.assertFalse(e["enabled"])

    def test_disabled_when_worse(self) -> None:
        e = build_calibration_entry(model="ml", rmse_before=0.28, rmse_after=0.30)
        self.assertFalse(e["enabled"])
        self.assertLess(e["improvement"], 0)

    def test_min_improvement_threshold(self) -> None:
        e = build_calibration_entry(
            model="ml", rmse_before=0.3000, rmse_after=0.29995, min_improvement=1e-3
        )
        self.assertFalse(e["enabled"])


class TestManifest(unittest.TestCase):
    def test_roundtrip(self) -> None:
        entries = [
            build_calibration_entry(model="spread", rmse_before=0.3, rmse_after=0.28),
            build_calibration_entry(model="total", rmse_before=0.31, rmse_after=0.31),
        ]
        manifest = build_calibration_manifest(entries)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "calibration.json")
            save_calibration_manifest(manifest, path)
            loaded = load_calibration_manifest(path)
        self.assertEqual(len(loaded["entries"]), 2)
        self.assertIn("trained_utc", loaded)

    def test_enabled_models_filters(self) -> None:
        entries = [
            build_calibration_entry(model="spread", rmse_before=0.3, rmse_after=0.28),
            build_calibration_entry(model="total", rmse_before=0.31, rmse_after=0.31),
        ]
        manifest = build_calibration_manifest(entries)
        en = enabled_models(manifest)
        self.assertIn("spread", en)
        self.assertNotIn("total", en)

    def test_load_missing_returns_empty(self) -> None:
        m = load_calibration_manifest("/nonexistent/calibration.json")
        self.assertEqual(m["entries"], [])


if __name__ == "__main__":
    unittest.main()