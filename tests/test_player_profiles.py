import csv
import json
import os
import tempfile
import unittest

from src.player_profiles import (
    align_goal_projection,
    build_players_payload,
    fetch_player_game_logs,
    parse_game_log_payload,
    read_season_skater_stats,
)


class TestPlayerProfiles(unittest.TestCase):
    def test_goal_prob_math(self):
        scorers = [{"player": "A", "team": "BOS", "position": "C", "opponent": "MTL", "base_pred": 0.2, "live_gp": 5, "live_goals": 2, "live_shots": 10, "live_g_gp": 0.4, "eb_live_weight_pct": 50, "def_multiplier": 1.0, "final_score": 0.3, "mode": "Regular Season", "injury_status": None, "injury_out": False, "injury_dtd": False, "injury_note": ""}]
        payload = build_players_payload(slate_scorers=scorers, updated_utc="2026-01-01T00:00:00Z")
        self.assertEqual(len(payload["players"]), 1)
        p = payload["players"][0]
        import math
        self.assertAlmostEqual(p["tonight"]["goal_prob"], 1 - math.exp(-0.3))

    def test_goal_projection_matches_goal_prob(self):
        """Proj G and Goal % must be two views of one rate, not two models."""
        import math

        expected = {
            "goals": 0.459,
            "goals_lo": 0.0,
            "goals_hi": 2.0,
            "assists": 0.402,
            "assists_lo": 0.0,
            "assists_hi": 2.0,
            "points": 0.861,
            "points_lo": 0.0,
            "points_hi": 3.0,
            "sog": 2.51,
        }
        aligned = align_goal_projection(dict(expected), 0.384)

        self.assertAlmostEqual(aligned["goals"], 0.384)
        # the goal probability the site prints is 1 - exp(-rate)
        self.assertAlmostEqual(1 - math.exp(-aligned["goals"]), 1 - math.exp(-0.384))
        # assists are a different quantity and must not move
        self.assertEqual(aligned["assists"], expected["assists"])
        self.assertEqual(aligned["sog"], expected["sog"])
        # points stay G + A
        self.assertAlmostEqual(aligned["points"], round(0.384 + 0.402, 3))
        # intervals still bracket their point estimate
        self.assertLessEqual(aligned["goals_lo"], aligned["goals"])
        self.assertGreaterEqual(aligned["goals_hi"], aligned["goals"])
        self.assertLessEqual(aligned["points_lo"], aligned["points"])
        self.assertGreaterEqual(aligned["points_hi"], aligned["points"])

    def test_goal_projection_handles_bad_rate(self):
        expected = {"goals": 0.4, "goals_lo": 0.0, "goals_hi": 2.0, "assists": 0.3, "points": 0.7}
        for bad in (float("nan"), float("inf"), -1.0):
            out = align_goal_projection(dict(expected), bad)
            self.assertAlmostEqual(out["goals"], 0.4)

    def test_builder_aligns_goal_columns(self):
        """End-to-end wiring: the goal column and probability share the stat rate."""
        import math
        from unittest.mock import patch

        scorers = [{
            "player": "A", "team": "BOS", "position": "C", "opponent": "MTL",
            "base_pred": 0.2, "live_gp": 5, "live_goals": 2, "live_shots": 10,
            "live_g_gp": 0.4, "eb_live_weight_pct": 50, "def_multiplier": 1.1,
            "final_score": 0.449, "mode": "Regular", "injury_status": None,
            "injury_out": False, "injury_dtd": False, "injury_note": "",
        }]
        stat_out = {
            "goals": 0.388, "goals_lo": 0.0, "goals_hi": 2.0,
            "assists": 0.301, "assists_lo": 0.0, "assists_hi": 2.0,
            "points": 0.689, "points_lo": 0.0, "points_hi": 3.0,
            "sog": 2.211, "sog_lo": 1.0, "sog_hi": 4.0,
            "model": "xgboost-poisson-v1",
        }
        with patch("src.player_profiles.predict_expected_stats", return_value=dict(stat_out)):
            payload = build_players_payload(
                slate_scorers=scorers, stat_bundle={"features": []}, updated_utc="x"
            )
        p = payload["players"][0]
        e = p["expected"]
        # The better model wins: the stat lambda drives both columns.
        self.assertAlmostEqual(e["goals"], 0.388)
        self.assertAlmostEqual(p["tonight"]["goal_rate"], 0.388)
        self.assertAlmostEqual(1 - math.exp(-e["goals"]), p["tonight"]["goal_prob"])
        self.assertEqual(e["assists"], 0.301)
        self.assertEqual(e["sog"], 2.211)
        self.assertAlmostEqual(e["points"], round(0.388 + 0.301, 3))

    def test_builder_falls_back_to_tims_without_bundle(self):
        scorers = [{
            "player": "A", "team": "BOS", "position": "C", "opponent": "MTL",
            "live_gp": 5, "final_score": 0.3, "injury_status": None,
            "injury_out": False, "injury_dtd": False, "injury_note": "",
        }]
        p = build_players_payload(slate_scorers=scorers, updated_utc="x")["players"][0]
        self.assertAlmostEqual(p["tonight"]["goal_rate"], 0.3)

    def test_builder_forwards_xg_history(self):
        """The payload must hand each player's xG form to the model."""
        from unittest.mock import patch

        scorers = [{
            "player": "A", "team": "BOS", "position": "C", "opponent": "MTL",
            "live_gp": 5, "final_score": 0.3, "playerId": 77,
            "injury_status": None, "injury_out": False, "injury_dtd": False,
            "injury_note": "",
        }]
        seen = {}

        def fake(*args, **kwargs):
            seen.update(kwargs)
            return {"goals": 0.3, "goals_lo": 0.0, "goals_hi": 1.0,
                    "assists": 0.2, "assists_lo": 0.0, "assists_hi": 1.0,
                    "points": 0.5, "points_lo": 0.0, "points_hi": 2.0,
                    "sog": 2.0, "sog_lo": 1.0, "sog_hi": 4.0}

        xg = {77: {"roll5_xg_xg": 0.41, "roll10_xg_shots": 3.2}}
        with patch("src.player_profiles.predict_expected_stats", side_effect=fake):
            build_players_payload(slate_scorers=scorers, stat_bundle={"features": ["roll5_xg_xg"]},
                                  xg_history=xg, updated_utc="x")
        self.assertEqual(seen.get("xg_feats"), xg[77])

    def test_filter_gp_and_sort_cap(self):
        scorers = []
        for i in range(5):
            scorers.append({"player": f"P{i}", "team": "BOS", "position": "C", "opponent": "MTL", "base_pred": 0.1, "live_gp": 2 if i == 0 else 5, "live_goals": 1, "live_shots": 5, "live_g_gp": 0.2, "eb_live_weight_pct": 50, "def_multiplier": 1.0, "final_score": 0.5 - i * 0.1, "mode": "Regular", "injury_status": None, "injury_out": False, "injury_dtd": False, "injury_note": ""})
        payload = build_players_payload(slate_scorers=scorers)
        # first filtered out (gp<3)
        self.assertEqual(len(payload["players"]), 4)
        # sorted by goal_rate desc
        rates = [p["tonight"]["goal_rate"] for p in payload["players"]]
        self.assertEqual(rates, sorted(rates, reverse=True))

    def test_last6_ordering_limit(self):
        logs = {1: [{"date": "2026-01-01", "opp": "MTL", "g": 1, "a": 0, "p": 1, "sog": 3, "toi": "18:00"}, {"date": "2026-01-05", "opp": "TOR", "g": 0, "a": 1, "p": 1, "sog": 2, "toi": "17:00"}, {"date": "2026-01-03", "opp": "OTT", "g": 2, "a": 0, "p": 2, "sog": 4, "toi": "19:00"}]}
        scorers = [{"player": "A", "team": "BOS", "position": "C", "opponent": "MTL", "base_pred": 0.1, "live_gp": 5, "live_goals": 1, "live_shots": 5, "live_g_gp": 0.2, "eb_live_weight_pct": 50, "def_multiplier": 1.0, "final_score": 0.4, "mode": "Regular", "injury_status": None, "injury_out": False, "injury_dtd": False, "injury_note": "", "playerId": 1}]
        payload = build_players_payload(slate_scorers=scorers, game_logs=logs)
        p = payload["players"][0]
        self.assertEqual(len(p["last6"]), 3)
        # newest-last by date
        self.assertEqual([r["date"] for r in p["last6"]], ["2026-01-01", "2026-01-03", "2026-01-05"])
        # cap 6
        many = [{"date": f"2026-01-{i:02d}", "opp": "X", "g": 0, "a": 0, "p": 0, "sog": 0, "toi": ""} for i in range(1, 10)]
        logs2 = {1: many}
        payload2 = build_players_payload(slate_scorers=scorers, game_logs=logs2)
        self.assertEqual(len(payload2["players"][0]["last6"]), 6)

    def test_read_season_skater_stats(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "2025_regular_skaters.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "situation", "games_played", "I_F_goals", "I_F_assists", "I_F_points", "I_F_shotsOnGoal", "icetime"])
            w.writerow(["Player A", "all", 10, 5, 3, 8, 30, 12000])
            w.writerow(["Player A", "pp", 10, 2, 1, 3, 0, 0])
            w.writerow(["Player B", "all", 4, 1, 1, 2, 8, 2400])
        stats = read_season_skater_stats(d, 2025)
        self.assertIn("player a", stats)
        s = stats["player a"]
        self.assertEqual(s["gp"], 10)
        self.assertEqual(s["goals"], 5)
        self.assertEqual(s["assists"], 3)
        self.assertEqual(s["points"], 8)
        self.assertEqual(s["sog"], 30)
        self.assertAlmostEqual(s["toi_pg"], 12000 / 10 / 60)
        self.assertEqual(s["pp_points"], 3)
        self.assertEqual(stats["player b"]["pp_points"], 0)

    def test_builder_maps_fields_and_missing(self):
        scorers = [{"player": "P", "team": "TOR", "position": "LW", "opponent": "MTL", "base_pred": 0.1, "live_gp": 5, "live_goals": 1, "live_shots": 5, "live_g_gp": 0.2, "eb_live_weight_pct": 50, "def_multiplier": 1.1, "final_score": 0.35, "mode": "Regular", "injury_status": "DTD", "injury_out": False, "injury_dtd": True, "injury_note": "day to day"}]
        schedule = [{"away": "TOR", "home": "MTL", "game_state": "FUT", "start_time_utc": "2026-01-01T00:00:00Z"}]
        starting_goalies = {"MTL": "Montembeault"}
        tims_groups = {"P": 2}
        season_stats = {"p": {"gp": 20, "goals": 10, "assists": 5, "points": 15, "sog": 60, "toi_pg": 18.5, "pp_points": 4}}
        payload = build_players_payload(
            slate_scorers=scorers,
            season_stats=season_stats,
            game_logs={},
            tims_groups=tims_groups,
            schedule_games=schedule,
            starting_goalies=starting_goalies,
            updated_utc="2026-01-01T00:00:00Z",
        )
        p = payload["players"][0]
        self.assertEqual(p["name"], "P")
        self.assertEqual(p["team"], "TOR")
        self.assertEqual(p["gp"], 20)
        self.assertEqual(p["tims_group"], 2)
        self.assertEqual(p["tonight"]["opp"], "MTL")
        self.assertFalse(p["tonight"]["home"])
        self.assertEqual(p["tonight"]["state"], "FUT")
        self.assertEqual(p["tonight"]["goalie"], "Montembeault")
        self.assertEqual(p["injury"]["status"], "DTD")
        self.assertTrue(p["injury"]["dtd"])
        # missing stats handled
        payload2 = build_players_payload(slate_scorers=[{**scorers[0], "player": "Q", "live_gp": 5}], season_stats={}, game_logs={}, schedule_games=[], starting_goalies={}, updated_utc="x")
        q = payload2["players"][0]
        self.assertEqual(q["gp"], 0)
        self.assertEqual(q["last6"], [])

    def test_game_log_parser_fake_payload(self):
        payload = {"gameLog": [
            {"gameDate": "2026-01-02", "opponentAbbrev": "MTL", "goals": 1, "assists": 1, "points": 2, "shots": 4, "toi": "18:30"},
            {"gameDate": "2026-01-01", "opponentAbbrev": "TOR", "goals": 0, "assists": 0, "points": 0, "shots": 2, "toi": "17:00"},
        ]}
        rows = parse_game_log_payload(payload)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["opp"], "TOR")
        self.assertEqual(rows[1]["g"], 1)
        self.assertEqual(rows[1]["toi"], "18:30")

    def test_fetch_player_game_logs_signature_no_network(self):
        # should not raise with no session
        res = fetch_player_game_logs([1, 2], "20252026", 2, None, os.path.join(tempfile.mkdtemp(), "cache.json"))
        self.assertIsInstance(res, dict)


if __name__ == "__main__":
    unittest.main()
