"""Tests for Odds API market selection (line-market schedule + manual force)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from main_pipeline import load_odds_usage, save_odds_usage, select_odds_markets


class TestSelectOddsMarkets(unittest.TestCase):
    def test_scheduled_hour_fetches_line_markets(self) -> None:
        for hour in (10, 16):
            with self.subTest(hour=hour):
                self.assertEqual(
                    select_odds_markets(odds_policy="always", current_hour=hour, prev_line_fetches=0),
                    "h2h,spreads,totals",
                )

    def test_off_hour_is_h2h_only(self) -> None:
        for hour in (0, 9, 11, 15, 17, 19, 23):
            with self.subTest(hour=hour):
                self.assertEqual(
                    select_odds_markets(odds_policy="always", current_hour=hour, prev_line_fetches=0),
                    "h2h",
                )

    def test_force_flag_allows_off_hour(self) -> None:
        self.assertEqual(
            select_odds_markets(
                odds_policy="always",
                current_hour=19,
                prev_line_fetches=0,
                force_line_markets=True,
            ),
            "h2h,spreads,totals",
        )

    def test_force_bypasses_daily_cap(self) -> None:
        self.assertEqual(
            select_odds_markets(
                odds_policy="always",
                current_hour=19,
                prev_line_fetches=2,
                force_line_markets=True,
            ),
            "h2h,spreads,totals",
        )

    def test_scheduled_hour_still_capped(self) -> None:
        self.assertEqual(
            select_odds_markets(
                odds_policy="always",
                current_hour=10,
                prev_line_fetches=2,
            ),
            "h2h",
        )

    def test_non_always_policies_never_fetch_lines(self) -> None:
        for policy in ("cached", "live_loop", "disabled", ""):
            with self.subTest(policy=policy):
                self.assertEqual(
                    select_odds_markets(
                        odds_policy=policy,
                        current_hour=10,
                        prev_line_fetches=0,
                        force_line_markets=True,
                    ),
                    "h2h",
                )

    def test_none_hour_without_force_is_h2h(self) -> None:
        self.assertEqual(
            select_odds_markets(odds_policy="always", current_hour=None, prev_line_fetches=0),
            "h2h",
        )

    def test_custom_line_hours(self) -> None:
        self.assertEqual(
            select_odds_markets(
                odds_policy="always",
                current_hour=19,
                prev_line_fetches=0,
                line_hours={19},
            ),
            "h2h,spreads,totals",
        )


class TestOddsUsageSidecar(unittest.TestCase):
    def test_prefers_payload_meta(self) -> None:
        usage = load_odds_usage("/nonexistent", {"meta": {"odds_usage": {"date": "2026-11-29"}}})
        self.assertEqual(usage["date"], "2026-11-29")

    def test_falls_back_to_sidecar_when_payload_is_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "odds_usage.json"), "w", encoding="utf-8") as f:
                json.dump({"date": "2026-11-29", "live_loop_fetches": 2}, f)
            usage = load_odds_usage(d, {"meta": {}})
        self.assertEqual(usage["live_loop_fetches"], 2)

    def test_missing_sidecar_is_empty(self) -> None:
        self.assertEqual(load_odds_usage("/nonexistent", None), {})

    def test_save_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            usage = {"date": "2026-11-29", "line_markets_fetches": 1, "markets": "h2h"}
            save_odds_usage(d, usage)
            with open(os.path.join(d, "odds_usage.json"), encoding="utf-8") as f:
                loaded = json.load(f)
        self.assertEqual(loaded, usage)


if __name__ == "__main__":
    unittest.main()
