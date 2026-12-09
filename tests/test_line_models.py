"""Tests for line (puck-line + total) models."""

from __future__ import annotations

import tempfile
import unittest
from unittest.mock import MagicMock
from pathlib import Path

import numpy as np
import pandas as pd

from src.line_models import (
    predict_spread,
    predict_total,
    evaluate_line_edge,
    build_line_training_frame,
)
from src.report_builder import PUBLIC_DROP_GAME_KEYS, sanitize_public_payload
from src.team_game_model import merge_cached_line_markets


class LineModelMathTests(unittest.TestCase):
    def _dummy_bundle(self):
        # Build a minimal bundle-like object using a real trained tiny model? Instead test predict with monkeypatch.
        return None

    def test_spread_push_zero_for_half_point(self):
        # Construct a tiny bundle manually
        from src.line_models import _ConstantProb

        bundle = {
            "feature_names": [],
            "spread": {"model": _ConstantProb(0.4), "features": [], "metrics": {}, "validated": True},
            "margin": {"model": None, "residuals": [0.0, 1.0, -1.0, 2.0, -2.0], "metrics": {}, "features": []},
        }
        # margin model needs predict; use a dummy
        class M:
            def predict(self, X):
                return np.array([0.0])

        bundle["margin"]["model"] = M()
        feats = {}
        res = predict_spread(bundle, feats, -1.5)
        self.assertAlmostEqual(res["home_cover_prob"] + res["away_cover_prob"] + res["push_prob"], 1.0, places=6)
        self.assertEqual(res["push_prob"], 0.0)

    def test_spread_integer_has_push(self):
        from src.line_models import _ConstantProb

        class M:
            def predict(self, X):
                return np.array([0.0])

        bundle = {
            "feature_names": [],
            "spread": {"model": _ConstantProb(0.4), "features": [], "metrics": {}, "validated": True},
            "margin": {"model": M(), "residuals": [-2.0, -1.0, 0.0, 1.0, 2.0, -0.5, 0.5], "metrics": {}, "features": []},
        }
        feats = {}
        res = predict_spread(bundle, feats, -1.0)
        self.assertAlmostEqual(res["home_cover_prob"] + res["away_cover_prob"] + res["push_prob"], 1.0, places=6)
        self.assertGreaterEqual(res["push_prob"], 0.0)

    def test_total_half_point_push_zero(self):
        from src.line_models import _ConstantProb

        bundle = {
            "feature_names": [],
            "total": {
                "classifiers": {
                    5: {"model": _ConstantProb(0.7), "T": 1.0},
                    6: {"model": _ConstantProb(0.5), "T": 1.0},
                    7: {"model": _ConstantProb(0.3), "T": 1.0},
                    8: {"model": _ConstantProb(0.1), "T": 1.0},
                },
                "regressor": {"model": None, "residuals": []},
                "base_rates": {},
                "brier": {},
                "log_loss": {},
                "metrics": {},
                "validated": False,
                "experimental": True,
                "stake_enabled": False,
            },
        }

        class M:
            def predict(self, X):
                return np.array([6.0])

        bundle["total"]["regressor"] = {"model": M(), "residuals": []}

        class Feats(dict):
            pass

        feats = {}
        res = predict_total(bundle, feats, 5.5)
        self.assertEqual(res["push"], 0.0)
        self.assertAlmostEqual(res["over"] + res["under"] + res["push"], 1.0, places=6)
        self.assertTrue(res["experimental"])
        self.assertFalse(res["stake_enabled"])

    def test_total_integer_push(self):
        from src.line_models import _ConstantProb

        bundle = {
            "feature_names": [],
            "total": {
                "classifiers": {
                    5: {"model": _ConstantProb(0.8), "T": 1.0},
                    6: {"model": _ConstantProb(0.6), "T": 1.0},
                    7: {"model": _ConstantProb(0.35), "T": 1.0},
                    8: {"model": _ConstantProb(0.15), "T": 1.0},
                },
                "regressor": {"model": None, "residuals": []},
                "base_rates": {},
                "brier": {},
                "log_loss": {},
                "metrics": {},
                "validated": False,
                "experimental": True,
                "stake_enabled": False,
            },
        }

        class M:
            def predict(self, X):
                return np.array([6.0])

        bundle["total"]["regressor"] = {"model": M(), "residuals": []}

        feats = {}
        res = predict_total(bundle, feats, 6.0)
        self.assertAlmostEqual(res["over"] + res["under"] + res["push"], 1.0, places=6)
        self.assertGreaterEqual(res["push"], 0.0)

    def test_evaluate_line_edge_totals_no_stake(self):
        edge = evaluate_line_edge(0.55, 2.0, stake_enabled=False)
        self.assertIsNotNone(edge)
        self.assertEqual(edge.get("rec_bet"), 0)
        self.assertFalse(edge.get("stake_enabled"))

    def test_experimental_flags_in_keys(self):
        self.assertIn("spread_model", PUBLIC_DROP_GAME_KEYS)
        self.assertIn("total_model", PUBLIC_DROP_GAME_KEYS)


class OddsParsingTests(unittest.TestCase):
    def test_cached_odds_preserves_spread_total(self):
        payload = {
            "meta": {"line_markets_as_of": "2026-01-01T00:00:00+00:00"},
            "games": [{
                "id": 1,
                "date": "2026-01-01",
                "away": "BOS",
                "home": "TOR",
                "home_odds": 2.0,
                "away_odds": 1.9,
                "spread_market": {"line": -1.5, "best_home": {"odds": 2.1, "book": "Pinnacle"}},
                "total_market": {"line": 5.5, "best_over": {"odds": 1.95, "book": "Pinnacle"}},
            }],
        }
        from src.team_game_model import extract_cached_odds_lookup

        cached = extract_cached_odds_lookup(payload)
        entry = cached[("2026-01-01", "BOS", "TOR")]
        self.assertIn("spread", entry)
        self.assertIn("total", entry)
        self.assertEqual(entry["spread"]["line"], -1.5)


class OddsParsingFixtureTests(unittest.TestCase):
    def test_fetch_parses_spreads_totals(self):
        from src.team_game_model import _fetch_nhl_odds_lookup

        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {"x-requests-last": "3", "x-requests-used": "10", "x-requests-remaining": "490"}
        resp.json.return_value = [{
            "home_team": "Toronto Maple Leafs",
            "away_team": "Boston Bruins",
            "bookmakers": [{
                "key": "pinnacle",
                "title": "Pinnacle",
                "markets": [
                    {"key": "h2h", "outcomes": [
                        {"name": "Toronto Maple Leafs", "price": 1.9},
                        {"name": "Boston Bruins", "price": 2.0},
                    ]},
                    {"key": "spreads", "outcomes": [
                        {"name": "Toronto Maple Leafs", "point": -1.5, "price": 2.1},
                        {"name": "Boston Bruins", "point": 1.5, "price": 1.8},
                    ]},
                    {"key": "totals", "outcomes": [
                        {"name": "Over", "point": 5.5, "price": 1.95},
                        {"name": "Under", "point": 5.5, "price": 1.9},
                    ]},
                ],
            }],
        }]
        session = MagicMock()
        session.get.return_value = resp
        meta = {}
        out = _fetch_nhl_odds_lookup("key", session, markets="h2h,spreads,totals", meta_out=meta)
        self.assertTrue(out)
        entry = list(out.values())[0]
        self.assertIn("spread", entry)
        self.assertIn("total", entry)
        self.assertEqual(entry["spread"]["line"], -1.5)
        self.assertEqual(entry["total"]["line"], 5.5)
        self.assertEqual(meta.get("markets"), "h2h,spreads,totals")

    def test_public_guard_detects_spread_total_model(self):
        # ensure keys are in drop set
        self.assertIn("spread_model", PUBLIC_DROP_GAME_KEYS)
        self.assertIn("total_model", PUBLIC_DROP_GAME_KEYS)


class OutlierPriceGuardTests(unittest.TestCase):
    """Consensus-median guard for implausible cross-book quotes."""

    def _session(self, bookmakers):
        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {"x-requests-last": "3", "x-requests-used": "10", "x-requests-remaining": "490"}
        resp.json.return_value = [{
            "home_team": "Toronto Maple Leafs",
            "away_team": "Boston Bruins",
            "bookmakers": bookmakers,
        }]
        session = MagicMock()
        session.get.return_value = resp
        return session

    def test_price_within_median(self):
        from src.team_game_model import _consensus_price, _median_price, _price_within_median

        self.assertEqual(_median_price([1.8, 1.9, 2.0]), 1.9)
        self.assertAlmostEqual(_median_price([1.9, 1.7]), 1.8)
        self.assertIsNone(_median_price([None, 0.9]))
        self.assertEqual(_consensus_price([1.8, 1.9, 2.0]), 1.9)
        self.assertEqual(_consensus_price([2.9, 34.0]), 2.9)
        self.assertTrue(_price_within_median(2.1, 1.9))
        self.assertFalse(_price_within_median(4.09, 1.75))
        self.assertFalse(_price_within_median(34.0, 2.9))

    def test_spread_best_price_ignores_outlier(self):
        from src.team_game_model import _fetch_nhl_odds_lookup

        def spread_book(key, title, home, away):
            return {"key": key, "title": title, "markets": [
                {"key": "h2h", "outcomes": [
                    {"name": "Toronto Maple Leafs", "price": 1.9},
                    {"name": "Boston Bruins", "price": 2.0},
                ]},
                {"key": "spreads", "outcomes": [
                    {"name": "Toronto Maple Leafs", "point": -1.5, "price": home},
                    {"name": "Boston Bruins", "point": 1.5, "price": away},
                ]},
            ]}

        books = [
            spread_book("pinnacle", "Pinnacle", 4.09, 1.69),
            spread_book("draftkings", "DraftKings", 1.75, 1.95),
            spread_book("fanduel", "FanDuel", 1.80, 1.92),
        ]
        out = _fetch_nhl_odds_lookup("key", self._session(books), markets="h2h,spreads")
        entry = list(out.values())[0]
        self.assertLess(entry["spread"]["best_home"]["odds"], 2.5)
        self.assertEqual(entry["spread"]["best_home"]["odds"], 1.80)
        self.assertNotEqual(entry["spread"]["pinnacle"]["home"], 4.09)

    def test_h2h_default_ignores_outlier_book(self):
        from src.team_game_model import _fetch_nhl_odds_lookup

        def h2h_book(key, title, home, away):
            return {"key": key, "title": title, "markets": [
                {"key": "h2h", "outcomes": [
                    {"name": "Toronto Maple Leafs", "price": home},
                    {"name": "Boston Bruins", "price": away},
                ]},
            ]}

        books = [
            h2h_book("pinnacle", "Pinnacle", 34.0, 1.02),
            h2h_book("draftkings", "DraftKings", 2.90, 1.40),
            h2h_book("fanduel", "FanDuel", 3.00, 1.38),
        ]
        out = _fetch_nhl_odds_lookup("key", self._session(books), markets="h2h")
        entry = list(out.values())[0]
        self.assertLess(entry["TOR"], 5.0)
        self.assertNotEqual(entry["bookie"], "Pinnacle")

    def test_two_book_outlier_is_rejected(self):
        from src.team_game_model import _fetch_nhl_odds_lookup

        def h2h_book(key, title, home, away):
            return {"key": key, "title": title, "markets": [
                {"key": "h2h", "outcomes": [
                    {"name": "Toronto Maple Leafs", "price": home},
                    {"name": "Boston Bruins", "price": away},
                ]},
            ]}

        books = [
            h2h_book("pinnacle", "Pinnacle", 34.0, 1.02),
            h2h_book("draftkings", "DraftKings", 2.90, 1.40),
        ]
        out = _fetch_nhl_odds_lookup("key", self._session(books), markets="h2h")
        entry = list(out.values())[0]
        self.assertLess(entry["TOR"], 5.0)
        self.assertNotEqual(entry["bookie"], "Pinnacle")

    def test_legit_best_price_is_kept(self):
        from src.team_game_model import _fetch_nhl_odds_lookup

        def spread_book(key, title, home, away):
            return {"key": key, "title": title, "markets": [
                {"key": "h2h", "outcomes": [
                    {"name": "Toronto Maple Leafs", "price": 1.9},
                    {"name": "Boston Bruins", "price": 2.0},
                ]},
                {"key": "spreads", "outcomes": [
                    {"name": "Toronto Maple Leafs", "point": -1.5, "price": home},
                    {"name": "Boston Bruins", "point": 1.5, "price": away},
                ]},
            ]}

        books = [
            spread_book("pinnacle", "Pinnacle", 1.75, 1.95),
            spread_book("draftkings", "DraftKings", 1.80, 1.90),
            spread_book("fanduel", "FanDuel", 1.78, 1.92),
        ]
        out = _fetch_nhl_odds_lookup("key", self._session(books), markets="h2h,spreads")
        entry = list(out.values())[0]
        self.assertEqual(entry["spread"]["best_home"]["odds"], 1.80)



class SanitizerTests(unittest.TestCase):
    def test_sanitize_drops_new_keys(self):
        payload = {"games": [{"id": 1, "spread_model": {"x": 1}, "total_model": {"y": 2}, "spread_market": {}, "total_market": {}}]}
        out = sanitize_public_payload(payload)
        for k in ("spread_model", "total_model", "spread_market", "total_market"):
            self.assertNotIn(k, out["games"][0])


class CachedLineMarketMergeTests(unittest.TestCase):
    def test_fresh_h2h_keeps_cached_spread_and_total(self):
        fresh = {"pinnacle": {"home": 1.9, "away": 2.0}, "bookie": "Pinnacle"}
        cached = {"spread": {"line": -1.5, "pinnacle": {"home": 2.1, "away": 1.8}}, "total": {"line": 6.5}}
        out = merge_cached_line_markets(fresh, cached)
        self.assertEqual(out["pinnacle"]["home"], 1.9)
        self.assertEqual(out["spread"]["line"], -1.5)
        self.assertEqual(out["total"]["line"], 6.5)

    def test_fresh_market_wins_over_cached(self):
        fresh = {"spread": {"line": -1.5, "as_of": "new"}}
        cached = {"spread": {"line": 1.5, "as_of": "old"}}
        out = merge_cached_line_markets(fresh, cached)
        self.assertEqual(out["spread"]["line"], -1.5)
        self.assertEqual(out["spread"]["as_of"], "new")

    def test_no_fresh_uses_cached(self):
        out = merge_cached_line_markets(None, {"spread": {"line": -1.5}})
        self.assertEqual(out["spread"]["line"], -1.5)

    def test_both_missing_is_empty(self):
        self.assertEqual(merge_cached_line_markets(None, None), {})

    def test_carries_line_markets_as_of(self):
        out = merge_cached_line_markets({"pinnacle": {"home": 1.9}}, {"line_markets_as_of": "t0"})
        self.assertEqual(out["line_markets_as_of"], "t0")

    def test_cached_spread_outlier_is_sanitized(self):
        cached = {"spread": {
            "line": -1.5,
            "books": {
                "pinnacle": {"title": "Pinnacle", "home": 4.09, "away": 1.69},
                "draftkings": {"title": "DraftKings", "home": 1.75, "away": 1.95},
                "fanduel": {"title": "FanDuel", "home": 1.80, "away": 1.92},
            },
            "pinnacle": {"home": 4.09, "away": 1.69},
            "best_home": {"odds": 4.09, "book": "Pinnacle"},
            "best_away": {"odds": 1.95, "book": "DraftKings"},
        }}
        out = merge_cached_line_markets({"pinnacle": {"home": 1.9, "away": 2.0}}, cached)
        self.assertEqual(out["spread"]["best_home"]["odds"], 1.80)
        self.assertLess(out["spread"]["pinnacle"]["home"], 2.5)

    def test_cached_block_without_books_is_untouched(self):
        cached = {"spread": {"line": -1.5, "best_home": {"odds": 4.09, "book": "Pinnacle"}}}
        out = merge_cached_line_markets({"pinnacle": {"home": 1.9, "away": 2.0}}, cached)
        self.assertEqual(out["spread"]["best_home"]["odds"], 4.09)


if __name__ == "__main__":
    unittest.main()
