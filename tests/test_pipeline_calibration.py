"""Tests for the structured model calibration manifest generation in main_pipeline.

These tests exercise the pure helper logic without running the full training
pipeline: they verify that the manifest is built with the expected entries and
that the ``enabled`` gate flips only when calibration improves RMSE.
"""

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


class TestPipelineCalibrationManifest(unittest.TestCase):
    def _build_like_pipeline(self) -> dict:
        entries = [
            build_calibration_entry(
                model="pairwise_temperature",
                rmse_before=0.6316,
                rmse_after=0.6153,
                cv_rmse=0.6153,
                a=1.0,
                b=1.05,
                n=7381,
            ),
            build_calibration_entry(
                model="spread",
                rmse_before=0.2199,
                rmse_after=0.2128,
                cv_rmse=0.2128,
                n=7381,
            ),
            build_calibration_entry(
                model="total_over_5_5",
                rmse_before=0.2447,
                rmse_after=0.2449,
                cv_rmse=0.2449,
                n=7381,
            ),
        ]
        return build_calibration_manifest(entries, source="pipeline")

    def test_manifest_has_three_entries(self) -> None:
        m = self._build_like_pipeline()
        self.assertEqual(len(m["entries"]), 3)

    def test_spread_and_pairwise_enabled_total_disabled(self) -> None:
        m = self._build_like_pipeline()
        en = enabled_models(m)
        self.assertIn("pairwise_temperature", en)
        self.assertIn("spread", en)
        self.assertNotIn("total_over_5_5", en)

    def test_pairwise_forced_enabled_when_no_improvement(self) -> None:
        e = build_calibration_entry(
            model="pairwise_temperature", rmse_before=0.63, rmse_after=0.63, force_enabled=True
        )
        self.assertTrue(e["enabled"])

    def test_roundtrip_written_file(self) -> None:
        m = self._build_like_pipeline()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "calibration.json")
            save_calibration_manifest(m, path)
            loaded = load_calibration_manifest(path)
        self.assertEqual(loaded["source"], "pipeline")
        self.assertEqual(len(loaded["entries"]), 3)
        # JSON must be serializable without NaN
        json.dumps(loaded, allow_nan=False)


class TestRepoCalibrationArtifact(unittest.TestCase):
    """The committed models/calibration.json must be valid and complete."""

    def test_repo_manifest_exists_and_parses(self) -> None:
        path = os.path.join(os.path.dirname(__file__), "..", "models", "calibration.json")
        if not os.path.exists(path):
            self.skipTest("models/calibration.json not generated yet")
        manifest = load_calibration_manifest(path)
        models = {e["model"] for e in manifest["entries"]}
        self.assertIn("spread", models)
        self.assertIn("total_over_5_5", models)
        for entry in manifest["entries"]:
            self.assertIn("enabled", entry)
            self.assertIsInstance(entry["enabled"], bool)
            json.dumps(entry, allow_nan=False)

    def test_repo_total_disabled_spread_enabled(self) -> None:
        path = os.path.join(os.path.dirname(__file__), "..", "models", "calibration.json")
        if not os.path.exists(path):
            self.skipTest("models/calibration.json not generated yet")
        en = enabled_models(load_calibration_manifest(path))
        self.assertIn("spread", en)
        self.assertNotIn("total_over_5_5", en)


if __name__ == "__main__":
    unittest.main()