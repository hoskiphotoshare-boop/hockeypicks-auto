"""Tests for the private candidate log."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from src.candidate_log import apply_results, collect_candidates, merge_candidates

NOW = datetime(2026, 12, 9, 15, 0, tzinfo=timezone.utc)


def game(**kw):
    base = {
        "id": 1,
        "date": "2026-12-09",
        "away": "BOS",
        "home": "MTL",
        "start_time_utc": "2026-12-09T23:00:00Z",
        "away_prob": 45.0,
        "home_prob": 55.0,
        "away_odds": 2.2,
        "home_odds": 1.7,
        "book_odds": {
            "pinnacle": {"title": "Pinnacle", "home": 1.7, "away": 2.2},
            "draftkings": {"title": "DraftKings", "home": 1.68, "away": 2.24},
        },
        "bookie": "Pinnacle",
        "game_state": "FUT",
    }
    base.update(kw)
    if "book_odds" not in kw:
        base["book_odds"] = {
            "pinnacle": {"title": "Pinnacle", "home": base["home_odds"], "away": base["away_odds"]},
        }
    return base


class TestCollectCandidates(unittest.TestCase):
    def test_both_sides(self):
        rows = collect_candidates([game()], NOW)
        self.assertEqual(len(rows), 2)
        home = next(r for r in rows if r["side"] == "home")
        self.assertAlmostEqual(home["model_prob"], 0.55)
        self.assertAlmostEqual(home["price"], 1.7)
        self.assertAlmostEqual(home["closing_price"], 1.7)

    def test_skips_started_and_missing_prices(self):
        rows = collect_candidates([
            game(id=2, start_time_utc="2026-12-09T14:00:00Z"),
            game(id=3, home_odds=None),
        ], NOW)
        self.assertEqual(rows, [])

    def test_skips_when_allowed_book_is_outlier(self):
        rows = collect_candidates([game(book_odds={
            "pinnacle": {"title": "Pinnacle", "home": 34.0, "away": 1.02},
            "draftkings": {"title": "DraftKings", "home": 2.9, "away": 1.4},
            "fanduel": {"title": "FanDuel", "home": 3.0, "away": 1.38},
        })], NOW)
        self.assertEqual(rows, [])


class TestMergeCandidates(unittest.TestCase):
    def test_first_decision_and_latest_close(self):
        first = collect_candidates([game(id=1, home_odds=1.8)], NOW)
        later = collect_candidates([game(id=1, home_odds=1.65)], datetime(2026, 12, 9, 22, 0, tzinfo=timezone.utc))
        merged = merge_candidates(first, later, now_utc=NOW)
        home = next(r for r in merged if r["side"] == "home")
        self.assertAlmostEqual(home["price"], 1.8)
        self.assertAlmostEqual(home["closing_price"], 1.65)

    def test_late_price_window(self):
        rows = collect_candidates([game(start_time_utc="2026-12-09T17:00:00Z")], NOW)
        self.assertTrue(all(r["late_price"] == r["price"] for r in rows))
        rows = collect_candidates([game(start_time_utc="2026-12-09T23:00:00Z")], NOW)
        self.assertTrue(all(r["late_price"] is None for r in rows))

    def test_merge_late_price(self):
        first = collect_candidates([game(home_odds=1.8, start_time_utc="2026-12-09T23:00:00Z")], NOW)
        late = collect_candidates([game(home_odds=1.65, start_time_utc="2026-12-09T17:00:00Z")], NOW)
        merged = merge_candidates(first, late, now_utc=NOW)
        home = next(r for r in merged if r["side"] == "home")
        self.assertAlmostEqual(home["price"], 1.8)
        self.assertAlmostEqual(home["late_price"], 1.65)

    def test_apply_results(self):
        rows = collect_candidates([game(id=1)], NOW)
        rows = apply_results(rows, [{
            "id": 1, "game_state": "FINAL", "away_score": 2, "home_score": 3,
        }])
        self.assertTrue(all(r["final_score"] == "2-3" for r in rows))

    def test_apply_results_ignores_live(self):
        rows = collect_candidates([game(id=1)], NOW)
        rows = apply_results(rows, [{
            "id": 1, "game_state": "LIVE", "away_score": 1, "home_score": 1,
        }])
        self.assertTrue(all("final_score" not in r for r in rows))

    def test_prunes_old_dates(self):
        rows = [{
            "id": 9,
            "date": "2026-01-01",
            "side": "home",
            "price": 1.8,
            "model_prob": 0.55,
            "snapshot_at": "2026-01-01T15:00:00+00:00",
            "first_snapshot_at": "2026-01-01T15:00:00+00:00",
            "last_snapshot_at": "2026-01-01T15:00:00+00:00",
            "closing_price": 1.8,
        }]
        merged = merge_candidates(rows, [], now_utc=NOW, keep_days=30)
        self.assertEqual(merged, [])


if __name__ == "__main__":
    unittest.main()
