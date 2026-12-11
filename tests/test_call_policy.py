"""Tests for the admin call-policy shadow evaluator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.call_policy import (
    blend_prob,
    evaluate_call,
    evaluate_gate,
    implied_prob,
    summarize_candidates,
    summarize_policies,
)


def make_call(**kw):
    base = {
        "price": 2.0,
        "model_prob": 0.55,
        "closing_price": 1.9,
        "result": "win",
        "profit": 1.0,
    }
    base.update(kw)
    return base


class TestPolicyMath(unittest.TestCase):
    def test_implied_prob(self):
        self.assertAlmostEqual(implied_prob(2.0), 0.5)
        self.assertAlmostEqual(implied_prob(2.82), 1 / 2.82)
        self.assertIsNone(implied_prob(1.0))
        self.assertIsNone(implied_prob(None))
        self.assertIsNone(implied_prob("nope"))

    def test_blend_prob(self):
        implied = 1 / 2.82
        expected = 0.5 * 0.42 + 0.5 * implied
        self.assertAlmostEqual(blend_prob(0.42, 2.82, 0.5), expected)
        self.assertAlmostEqual(blend_prob(0.60, 1.80, 1.0), 0.60)
        self.assertAlmostEqual(blend_prob(0.60, 1.80, 0.0), 1 / 1.80)
        self.assertIsNone(blend_prob(None, 2.0))
        self.assertIsNone(blend_prob(0.5, 1.0))

    def test_evaluate_edges(self):
        m = evaluate_call(make_call(price=2.82, model_prob=0.42))
        self.assertAlmostEqual(m["model_edge_pct"], (0.42 * 2.82 - 1) * 100)
        self.assertAlmostEqual(m["implied_prob"], 1 / 2.82)
        self.assertAlmostEqual(
            m["blend_edge_pct"],
            (blend_prob(0.42, 2.82, 0.5) * 2.82 - 1) * 100,
        )


class TestPolicyFlags(unittest.TestCase):
    def test_dog_is_not_a_favorite(self):
        m = evaluate_call(make_call(price=2.82, model_prob=0.42))
        self.assertFalse(m["bet_favorite"])
        self.assertTrue(m["bet_blend_50"])

    def test_favorite_included(self):
        m = evaluate_call(make_call(price=1.80, model_prob=0.60))
        self.assertTrue(m["bet_favorite"])
        self.assertTrue(m["bet_blend_50"])
        self.assertTrue(m["bet_favorite_blend_50"])

    def test_boundary_is_favorite(self):
        self.assertTrue(evaluate_call(make_call(model_prob=0.50))["bet_favorite"])

    def test_blend_threshold(self):
        m = evaluate_call(make_call(price=2.10, model_prob=0.50), min_edge_pct=3.0)
        self.assertGreater(m["blend_edge_pct"], 2.0)
        self.assertFalse(m["bet_blend_50"])
        self.assertTrue(evaluate_call(make_call(price=2.10, model_prob=0.50), min_edge_pct=2.0)["bet_blend_50"])

    def test_invalid_price_never_bets(self):
        m = evaluate_call(make_call(price=None))
        self.assertFalse(m["bet_current"])
        self.assertFalse(m["bet_favorite"])
        self.assertFalse(m["bet_blend_50"])


class TestPolicySummary(unittest.TestCase):
    def test_mixed_ledger(self):
        calls = [
            make_call(price=1.80, model_prob=0.60, closing_price=1.70, result="win", profit=0.8),
            make_call(price=2.80, model_prob=0.42, closing_price=2.90, result="loss", profit=-1.0),
        ]
        report = summarize_policies(calls)
        policies = report["policies"]
        self.assertEqual(policies["current"]["n"], 2)
        self.assertEqual(policies["current"]["wins"], 1)
        self.assertAlmostEqual(policies["current"]["profit"], -0.2)
        self.assertAlmostEqual(policies["current"]["roi"], -0.1)
        self.assertEqual(policies["favorite_only"]["n"], 1)
        self.assertAlmostEqual(policies["favorite_only"]["roi"], 0.8)
        self.assertAlmostEqual(policies["favorite_blend_50"]["n"], 1)
        # CLV: favorite +5.88%, dog -3.45%
        self.assertAlmostEqual(policies["current"]["clv_beat_pct"], 50.0)
        self.assertAlmostEqual(policies["current"]["clv_mean_pct"], ((0.1 / 1.7) - (0.1 / 2.9)) * 100 / 2, places=3)

    def test_dog_only_has_no_favorites(self):
        report = summarize_policies([make_call(price=3.0, model_prob=0.30)])
        self.assertEqual(report["policies"]["current"]["n"], 1)
        self.assertEqual(report["policies"]["favorite_only"]["n"], 0)
        self.assertEqual(report["policies"]["favorite_only"]["profit"], 0.0)

    def test_empty_ledger(self):
        report = summarize_policies([])
        for stats in report["policies"].values():
            self.assertEqual(stats["n"], 0)
            self.assertEqual(stats["roi"], 0.0)
            self.assertEqual(stats["clv_mean_pct"], 0.0)

    def test_calibration_buckets(self):
        report = summarize_policies([
            make_call(price=2.8, model_prob=0.42, result="loss"),
            make_call(price=1.6, model_prob=0.65, result="win"),
        ])
        cal = {c["bucket"]: c for c in report["calibration"]}
        self.assertEqual(cal["<45%"]["n"], 1)
        self.assertAlmostEqual(cal["<45%"]["actual_pct"], 0.0)
        self.assertEqual(cal["60%+"]["n"], 1)
        self.assertAlmostEqual(cal["60%+"]["actual_pct"], 100.0)

    def test_candidate_policy_replay(self):
        candidates = [
            {"id": 1, "side": "home", "team": "MTL", "price": 1.8, "model_prob": 0.60, "closing_price": 1.7},
            {"id": 1, "side": "away", "team": "BOS", "price": 2.2, "model_prob": 0.40, "closing_price": 2.3},
            {"id": 2, "side": "home", "team": "CGY", "price": 3.0, "model_prob": 0.42, "closing_price": 3.1},
            {"id": 2, "side": "away", "team": "VAN", "price": 1.5, "model_prob": 0.58, "closing_price": 1.45},
        ]
        calls = [
            {"id": 1, "result": "win", "final_score": "2-3"},  # home wins
            {"id": 2, "result": "win", "final_score": "1-0"},  # away wins
        ]
        report = summarize_candidates(candidates, calls)
        p = report["policies"]
        self.assertEqual(report["candidates"], 4)
        self.assertEqual(p["favorite_only"]["n"], 2)
        self.assertEqual(p["favorite_only"]["wins"], 2)
        self.assertAlmostEqual(p["favorite_only"]["profit"], 1.3)
        self.assertEqual(p["max_edge"]["n"], 2)
        self.assertEqual(p["max_edge"]["wins"], 1)
        self.assertEqual(p["max_edge"]["losses"], 1)

    def test_late_price_policies(self):
        candidates = [
            {"id": 1, "side": "home", "price": 1.8, "model_prob": 0.6, "closing_price": 1.7, "late_price": 2.0},
            {"id": 1, "side": "away", "price": 2.2, "model_prob": 0.4, "closing_price": 2.3, "late_price": 2.0},
        ]
        report = summarize_candidates(candidates, [{"id": 1, "result": "win", "final_score": "2-3"}])
        p = report["policies"]
        self.assertEqual(p["max_edge_late"]["n"], 1)
        self.assertAlmostEqual(p["max_edge_late"]["profit"], 1.0)
        self.assertEqual(p["favorite_late"]["n"], 1)
        self.assertAlmostEqual(p["favorite_late"]["profit"], 1.0)

    def test_candidates_with_results_without_ledger(self):
        candidates = [
            {"id": 5, "side": "home", "price": 1.8, "model_prob": 0.6, "final_score": "2-3"},
            {"id": 5, "side": "away", "price": 2.2, "model_prob": 0.4, "final_score": "2-3"},
        ]
        report = summarize_candidates(candidates, [])
        self.assertEqual(report["candidates"], 2)
        self.assertEqual(report["policies"]["favorite_only"]["n"], 1)
        self.assertEqual(report["policies"]["favorite_only"]["wins"], 1)

    def test_file_round_trip(self):
        calls = [make_call(price=1.8, model_prob=0.6)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ledger.json"
            path.write_text(json.dumps(calls), encoding="utf-8")
            loaded = json.loads(path.read_text(encoding="utf-8"))
        report = summarize_policies(loaded)
        self.assertEqual(report["policies"]["current"]["n"], 1)
        self.assertEqual(report["params"]["blend_weight"], 0.5)


if __name__ == "__main__":
    unittest.main()


class GatePolicyTest(unittest.TestCase):
    def _summary(self, games, fav_roi, clv, me_roi):
        return {
            "games": games,
            "policies": {
                "favorite_only": {"n": max(1, games), "roi": fav_roi, "clv_n": max(1, games), "clv_mean_pct": clv},
                "max_edge": {"n": max(1, games), "roi": me_roi},
            },
        }

    def test_gate_collecting_below_sample(self):
        out = evaluate_gate(self._summary(12, 0.2, 1.0, -0.05))
        self.assertEqual(out["status"], "collecting")
        self.assertEqual(out["remaining_games"], 138)

    def test_gate_passes_only_when_all_clauses_hold(self):
        out = evaluate_gate(self._summary(150, 0.08, -0.2, 0.01))
        self.assertEqual(out["status"], "pass")

    def test_gate_fails_when_roi_gap_too_small(self):
        out = evaluate_gate(self._summary(200, 0.02, 0.5, 0.01))
        self.assertEqual(out["status"], "fail")

    def test_gate_fails_on_negative_clv(self):
        out = evaluate_gate(self._summary(200, 0.10, -1.5, 0.01))
        self.assertEqual(out["status"], "fail")
