import os
import tempfile
import unittest
from datetime import datetime, timezone

from src.calls_ledger import (
    grade_calls,
    load_calls,
    save_calls,
    snapshot_calls,
    summarize,
    summarize_admin,
    update_calls_ledger,
    update_closing,
)

NOW = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc)
FUTURE = "2026-11-25T23:00:00Z"
PAST = "2026-11-24T23:00:00Z"


def make_game(**kw):
    base = {
        "id": 1,
        "date": "2026-11-25",
        "start_time_utc": FUTURE,
        "game_state": "FUT",
        "away": "BOS",
        "home": "MTL",
        "away_prob": 55.0,
        "home_prob": 45.0,
        "away_score": None,
        "home_score": None,
        "away_edge": {"odds": 2.1, "edge_pct": 5.0},
        "home_edge": {"odds": 1.9, "edge_pct": 1.0},
        "bookie": "Pinnacle",
        "bookie_key": "pinnacle",
    }
    base.update(kw)
    return base


class TestCallsLedger(unittest.TestCase):
    def test_load_save_missing_corrupt(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "x.json")
        self.assertEqual(load_calls(path), [])
        save_calls(path, [{"a": 1}])
        self.assertEqual(load_calls(path), [{"a": 1}])
        with open(path, "w") as f:
            f.write("{bad")
        self.assertEqual(load_calls(path), [])

    def test_snapshot_pick_higher_prob_and_ignores_started(self):
        games = [make_game(id=1), make_game(id=2, start_time_utc=PAST, game_state="FINAL", away_score=3, home_score=2)]
        existing = []
        n = snapshot_calls(games, existing, NOW)
        self.assertEqual(n, 1)
        self.assertEqual(len(existing), 1)
        c = existing[0]
        self.assertEqual(c["pick"], "BOS")
        self.assertAlmostEqual(c["pick_prob"], 0.55)
        self.assertEqual(c["status"], "open")
        self.assertIsNone(c["closing_prob"])
        self.assertIsNone(c["result"])
        # no sensitive keys
        for k in ("price", "bookmaker", "profit"):
            self.assertNotIn(k, c)

    def test_admin_snapshot(self):
        games = [make_game(id=1)]
        existing = []
        n = snapshot_calls(games, existing, NOW, admin=True)
        self.assertEqual(n, 1)
        c = existing[0]
        self.assertEqual(c["market"], "ml")
        self.assertEqual(c["side"], "away")
        self.assertEqual(c["team"], "BOS")
        self.assertEqual(c["price"], 2.1)
        self.assertEqual(c["bookmaker"], "Pinnacle")
        self.assertAlmostEqual(c["edge"], 0.05)
        self.assertAlmostEqual(c["model_prob"], 0.55)

    def test_admin_rejects_implausible_price(self):
        # 2026-12-03 SEA ML at 34.0 (closing 2.93) was a book-feed error.
        games = [
            make_game(
                id=9,
                away_edge={"odds": 34.0, "edge_pct": 1342.06},
                home_edge={"odds": 1.9, "edge_pct": 1.0},
            )
        ]
        existing = []
        self.assertEqual(snapshot_calls(games, existing, NOW, admin=True), 0)
        self.assertEqual(existing, [])

    def test_admin_rejects_implausible_edge(self):
        games = [
            make_game(
                id=10,
                away_edge={"odds": 2.4, "edge_pct": 80.0},
                home_edge={"odds": 1.9, "edge_pct": 1.0},
            )
        ]
        existing = []
        self.assertEqual(snapshot_calls(games, existing, NOW, admin=True), 0)

    def test_admin_uses_plausible_side_of_bad_quote(self):
        games = [
            make_game(
                id=11,
                away_edge={"odds": 34.0, "edge_pct": 1342.06},
                home_edge={"odds": 1.9, "edge_pct": 6.0},
            )
        ]
        existing = []
        self.assertEqual(snapshot_calls(games, existing, NOW, admin=True), 1)
        self.assertEqual(existing[0]["side"], "home")
        self.assertEqual(existing[0]["price"], 1.9)

    def test_admin_best_price_execution(self):
        games = [
            make_game(
                id=20,
                away_prob=55.0,
                home_prob=45.0,
                away_edge={"odds": 1.9, "edge_pct": 4.5},
                home_edge={"odds": 2.0, "edge_pct": 1.0},
                book_odds={
                    "pinnacle": {"title": "Pinnacle", "home": 2.0, "away": 1.9},
                    "draftkings": {"title": "DraftKings", "home": 2.02, "away": 2.02},
                    "fanduel": {"title": "FanDuel", "home": 1.98, "away": 1.98},
                },
            )
        ]
        existing: list = []
        self.assertEqual(
            snapshot_calls(games, existing, NOW, admin=True, best_price_execution=True), 1
        )
        call = existing[0]
        self.assertEqual(call["side"], "away")
        self.assertAlmostEqual(call["price"], 1.9)
        self.assertEqual(call["bookmaker"], "Pinnacle")
        self.assertAlmostEqual(call["edge"], round(0.55 * 1.9 - 1.0, 4))

    def test_admin_default_book_not_allowed_falls_back(self):
        games = [
            make_game(
                id=24,
                away_edge={"odds": 2.02, "edge_pct": 11.1},
                home_edge={"odds": 2.0, "edge_pct": 1.0},
                bookie="DraftKings",
                bookie_key="draftkings",
                book_odds={
                    "pinnacle": {"title": "Pinnacle", "home": 2.0, "away": 1.9},
                    "draftkings": {"title": "DraftKings", "home": 2.02, "away": 2.02},
                },
            )
        ]
        existing: list = []
        snapshot_calls(games, existing, NOW, admin=True, best_price_execution=False)
        self.assertAlmostEqual(existing[0]["price"], 1.9)
        self.assertEqual(existing[0]["bookmaker"], "Pinnacle")

    def test_admin_skips_when_allowed_book_missing(self):
        games = [
            make_game(
                id=25,
                bookie="DraftKings",
                bookie_key="draftkings",
                book_odds={
                    "draftkings": {"title": "DraftKings", "home": 2.02, "away": 2.02},
                },
            )
        ]
        existing: list = []
        self.assertEqual(snapshot_calls(games, existing, NOW, admin=True), 0)
        self.assertEqual(existing, [])

    def test_admin_allowed_books_env(self):
        from unittest.mock import patch

        games = [
            make_game(
                id=26,
                away_edge={"odds": 1.9, "edge_pct": 4.5},
                home_edge={"odds": 2.0, "edge_pct": 1.0},
                book_odds={
                    "pinnacle": {"title": "Pinnacle", "home": 2.0, "away": 1.9},
                    "bet365": {"title": "bet365", "home": 1.96, "away": 2.05},
                },
            )
        ]
        existing: list = []
        with patch.dict(os.environ, {"HP_ALLOWED_BOOKS": "pinnacle,bet365"}):
            snapshot_calls(games, existing, NOW, admin=True)
        self.assertAlmostEqual(existing[0]["price"], 2.05)
        self.assertEqual(existing[0]["bookmaker"], "bet365")

    def test_admin_best_price_opt_out(self):
        games = [
            make_game(
                id=21,
                away_edge={"odds": 1.9, "edge_pct": 4.5},
                home_edge={"odds": 2.0, "edge_pct": 1.0},
                book_odds={
                    "pinnacle": {"title": "Pinnacle", "home": 2.0, "away": 1.9},
                    "draftkings": {"title": "DraftKings", "home": 2.02, "away": 2.02},
                },
            )
        ]
        existing: list = []
        snapshot_calls(games, existing, NOW, admin=True, best_price_execution=False)
        self.assertAlmostEqual(existing[0]["price"], 1.9)
        self.assertEqual(existing[0]["bookmaker"], "Pinnacle")

    def test_admin_best_price_ignores_outlier(self):
        games = [
            make_game(
                id=22,
                away_prob=40.0,
                home_prob=60.0,
                away_edge={"odds": 1.9, "edge_pct": 4.5},
                home_edge={"odds": 2.0, "edge_pct": 1.0},
                book_odds={
                    "betmgm": {"title": "BetMGM", "home": 1.02, "away": 34.0},
                    "pinnacle": {"title": "Pinnacle", "home": 2.0, "away": 2.9},
                    "draftkings": {"title": "DraftKings", "home": 2.02, "away": 3.0},
                },
            )
        ]
        existing: list = []
        snapshot_calls(games, existing, NOW, admin=True, best_price_execution=True)
        self.assertLess(existing[0]["price"], 5.0)

    def test_admin_favorite_gate_picks_favorite_over_bigger_dog_edge(self):
        games = [
            make_game(
                id=12,
                away_prob=45.0,
                home_prob=55.0,
                away_edge={"odds": 2.5, "edge_pct": 10.0},
                home_edge={"odds": 1.8, "edge_pct": 4.0},
            )
        ]
        ungated: list = []
        self.assertEqual(snapshot_calls(games, ungated, NOW, admin=True), 1)
        self.assertEqual(ungated[0]["side"], "away")

        gated: list = []
        self.assertEqual(snapshot_calls(games, gated, NOW, admin=True, favorite_gate=True), 1)
        self.assertEqual(gated[0]["side"], "home")
        self.assertEqual(gated[0]["price"], 1.8)

    def test_admin_favorite_gate_skips_when_favorite_has_no_edge(self):
        games = [
            make_game(
                id=13,
                away_prob=45.0,
                home_prob=55.0,
                away_edge={"odds": 2.5, "edge_pct": 10.0},
                home_edge={"odds": 1.8, "edge_pct": 1.0},
            )
        ]
        existing: list = []
        self.assertEqual(snapshot_calls(games, existing, NOW, admin=True, favorite_gate=True), 0)
        self.assertEqual(existing, [])

    def test_admin_favorite_gate_env_flag(self):
        from unittest.mock import patch

        games = [
            make_game(
                id=14,
                away_prob=45.0,
                home_prob=55.0,
                away_edge={"odds": 2.5, "edge_pct": 10.0},
                home_edge={"odds": 1.8, "edge_pct": 4.0},
            )
        ]
        existing: list = []
        with patch.dict(os.environ, {"HP_ADMIN_FAVORITE_GATE": "1"}):
            self.assertEqual(snapshot_calls(games, existing, NOW, admin=True), 1)
        self.assertEqual(existing[0]["side"], "home")

    def test_no_duplicate_snapshot(self):
        games = [make_game(id=1)]
        existing = []
        snapshot_calls(games, existing, NOW)
        n2 = snapshot_calls(games, existing, NOW)
        self.assertEqual(n2, 0)
        self.assertEqual(len(existing), 1)

    def test_no_lookahead_started_not_snapshotted(self):
        games = [make_game(id=1, start_time_utc=PAST, game_state="LIVE")]
        existing = []
        n = snapshot_calls(games, existing, NOW)
        self.assertEqual(n, 0)

    def test_closing_updates_only_prestart(self):
        games = [make_game(id=1, away_prob=60.0, home_prob=40.0, away_odds=2.2, home_odds=1.8)]
        existing_pub = []
        existing_adm = []
        snapshot_calls(games, existing_pub, NOW)
        snapshot_calls(games, existing_adm, NOW, admin=True)
        # make a started version
        games2 = [make_game(id=1, start_time_utc=PAST, game_state="LIVE", away_prob=70.0, home_prob=30.0, away_odds=2.5, home_odds=1.5)]
        updated = update_closing(games2, existing_pub, existing_adm, NOW)
        self.assertEqual(updated, 0)
        self.assertIsNone(existing_pub[0]["closing_prob"])

        games3 = [make_game(id=1, away_prob=60.0, home_prob=40.0, away_odds=2.2, home_odds=1.8)]
        updated2 = update_closing(games3, existing_pub, existing_adm, NOW)
        self.assertGreater(updated2, 0)
        self.assertAlmostEqual(existing_pub[0]["closing_prob"], 0.60)

    def test_grading_idempotent_and_profit(self):
        games = [make_game(id=1, game_state="FINAL", away_score=3, home_score=2, start_time_utc=PAST)]
        existing_pub = []
        existing_adm = []
        snapshot_calls([make_game(id=1)], existing_pub, NOW)
        snapshot_calls([make_game(id=1)], existing_adm, NOW, admin=True)
        n = grade_calls(games, existing_pub, existing_adm, NOW)
        self.assertEqual(n, 2)
        self.assertEqual(existing_pub[0]["result"], "win")
        self.assertEqual(existing_pub[0]["final_score"], "3-2")
        self.assertEqual(existing_adm[0]["result"], "win")
        self.assertAlmostEqual(existing_adm[0]["profit"], 1.1)
        # idempotent
        n2 = grade_calls(games, existing_pub, existing_adm, NOW)
        self.assertEqual(n2, 0)

    def test_ot_so_counts(self):
        games = [make_game(id=1, game_state="OFF", away_score=2, home_score=3, start_time_utc=PAST)]
        existing_pub = []
        snapshot_calls([make_game(id=1)], existing_pub, NOW)
        # pick home? pick BOS (away) since away_prob 55; away loses -> loss
        grade_calls(games, existing_pub, [], NOW)
        self.assertEqual(existing_pub[0]["result"], "loss")
        self.assertEqual(existing_pub[0]["final_score"], "2-3")

    def test_fetch_scores_fallback(self):
        existing_pub = [{
            "id": 1,
            "call_id": 1,
            "date": "2026-11-24",
            "away": "BOS",
            "home": "MTL",
            "pick": "BOS",
            "pick_prob": 0.55,
            "away_prob": 0.55,
            "home_prob": 0.45,
            "kickoff": "2026-11-24T23:00:00Z",
            "snapshot_at": "2026-11-24T12:00:00+00:00",
            "status": "open",
            "closing_prob": None,
            "result": None,
            "final_score": None,
            "graded_at": None,
        }]
        def fetch_scores(date):
            return {1: {"state": "FINAL", "away_score": 4, "home_score": 1}}
        n = grade_calls([], existing_pub, [], NOW, fetch_scores=fetch_scores)
        self.assertEqual(n, 1)
        self.assertEqual(existing_pub[0]["result"], "win")
        self.assertEqual(existing_pub[0]["final_score"], "4-1")

    def test_summary_brier_streak_winrate(self):
        calls = []
        snapshot_calls([make_game(id=1)], calls, NOW)
        g = [make_game(id=1, game_state="FINAL", away_score=3, home_score=2, start_time_utc=PAST)]
        grade_calls(g, calls, [], NOW)
        s = summarize(calls)
        self.assertEqual(s["calls"], 1)
        self.assertEqual(s["graded"], 1)
        self.assertEqual(s["wins"], 1)
        self.assertEqual(s["losses"], 0)
        self.assertAlmostEqual(s["win_rate"], 1.0)
        self.assertAlmostEqual(s["brier"], (0.55 - 1) ** 2)
        self.assertEqual(s["current_streak"], {"type": "W", "n": 1})
        self.assertIn("recent", s)

    def test_admin_roi(self):
        calls = []
        snapshot_calls([make_game(id=1)], calls, NOW, admin=True)
        g = [make_game(id=1, game_state="FINAL", away_score=3, home_score=2, start_time_utc=PAST)]
        grade_calls(g, [], calls, NOW)
        s = summarize_admin(calls)
        self.assertEqual(s["graded"], 1)
        self.assertAlmostEqual(s["roi"], 1.1)
        self.assertAlmostEqual(s["profit"], 1.1)
        self.assertEqual(s["corrections"], [])

    def test_admin_summary_reports_price_corrections(self):
        calls = []
        snapshot_calls([make_game(id=1)], calls, NOW, admin=True)
        calls[0]["price"] = 2.93
        calls[0]["price_correction"] = {"from": 34.0, "to": 2.93, "reason": "bad book quote"}
        s = summarize_admin(calls)
        self.assertEqual(len(s["corrections"]), 1)
        c = s["corrections"][0]
        self.assertEqual(c["team"], "BOS")
        self.assertEqual(c["from"], 34.0)
        self.assertEqual(c["to"], 2.93)

    def test_admin_summary_clv(self):
        calls = []
        snapshot_calls([make_game(id=1)], calls, NOW, admin=True)  # price 2.1
        calls[0]["closing_price"] = 2.0
        g = [make_game(id=1, game_state="FINAL", away_score=3, home_score=2, start_time_utc=PAST)]
        grade_calls(g, [], calls, NOW)
        s = summarize_admin(calls)
        self.assertEqual(s["clv"]["n"], 1)
        self.assertAlmostEqual(s["clv"]["mean_pct"], 5.0)
        self.assertAlmostEqual(s["clv"]["beat_pct"], 100.0)

    def test_update_ledger_drops_non_executable_opens(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "calls_ledger.json")
        save_calls(path, [
            {"id": 1, "call_id": 1, "side": "home", "team": "A", "price": 1.9, "bookmaker": "Pinnacle", "status": "open", "result": None},
            {"id": 2, "call_id": 2, "side": "home", "team": "B", "price": 2.0, "bookmaker": "DraftKings", "status": "open", "result": None},
            {"id": 3, "call_id": 3, "side": "home", "team": "C", "price": 2.1, "bookmaker": "DraftKings", "status": "graded", "result": "win", "profit": 1.1, "graded_at": "2026-11-24T01:00:00+00:00"},
        ])
        update_calls_ledger(d, [], NOW, private_dir=d)
        out = load_calls(path)
        self.assertEqual({c["id"] for c in out}, {1, 3})

    def test_update_ledger_drops_archived_calls(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "calls_ledger.json")
        save_calls(path, [
            {"id": 2025020400, "date": "2026-12-08", "side": "home", "team": "A",
             "price": 1.9, "bookmaker": "Pinnacle", "status": "graded",
             "result": "win", "profit": 0.9, "graded_at": "2026-12-09T05:00:00+00:00"},
            {"id": 2025020500, "date": "2026-12-10", "side": "home", "team": "B",
             "price": 2.0, "bookmaker": "Pinnacle", "status": "open", "result": None},
        ])
        out = update_calls_ledger(d, [], NOW, private_dir=d)
        self.assertEqual({c["date"] for c in load_calls(path)}, {"2026-12-10"})
        self.assertEqual(out["admin_summary"]["calls"], 1)
        self.assertEqual(out["admin_summary"]["graded"], 0)

    def test_admin_summary_includes_gate_policy(self):
        s = summarize_admin([])
        gate = s["favorite_gate_policy"]
        self.assertFalse(gate["enabled"])
        self.assertEqual(gate["min_graded_games"], 150)
        self.assertEqual(gate["decide_by"], "2027-01-31")

    def test_admin_summary_includes_archive_block(self):
        s = summarize_admin([])
        self.assertEqual(s["calls"], 0)
        self.assertEqual(s["archive"]["calls"], 65)
        self.assertEqual(s["archive"]["wins"], 31)
        self.assertIn("archived", s["execution_note"])

    def test_admin_summary_includes_policy_shadow(self):
        calls = []
        snapshot_calls([make_game(id=1)], calls, NOW, admin=True)
        g = [make_game(id=1, game_state="FINAL", away_score=3, home_score=2, start_time_utc=PAST)]
        grade_calls(g, [], calls, NOW)
        s = summarize_admin(calls)
        self.assertEqual(s["policy_shadow"]["current"]["n"], 1)
        self.assertEqual(s["policy_shadow"]["favorite_only"]["n"], 1)
        self.assertIn("not executable", s["execution_note"])

    def test_public_no_sensitive_keys(self):
        calls = []
        snapshot_calls([make_game(id=1)], calls, NOW)
        for c in calls:
            for k in ("price", "bookmaker", "profit", "roi", "bookie"):
                self.assertNotIn(k, c)

    def test_new_public_call_records_freeze_audit_fields(self):
        existing: list = []
        snapshot_calls([make_game(id=1)], existing, NOW)
        c = existing[0]
        self.assertEqual(c["freeze_rule"], "last_pregame_run")
        self.assertEqual(c["first_pick"], "BOS")
        self.assertAlmostEqual(c["first_pick_prob"], 0.55)
        self.assertEqual(c["first_snapshot_at"], c["snapshot_at"])
        self.assertEqual(c["revision_count"], 0)
        # Admin ledger rows do not pick up the public freeze fields.
        adm: list = []
        snapshot_calls([make_game(id=1)], adm, NOW, admin=True)
        for k in ("first_pick", "first_pick_prob", "first_snapshot_at", "revision_count", "freeze_rule"):
            self.assertNotIn(k, adm[0])

    def test_open_public_call_refreezes_until_faceoff(self):
        calls: list = []
        snapshot_calls([make_game(id=1, away_prob=55.0, home_prob=45.0)], calls, NOW)
        later = datetime(2026, 11, 25, 20, 0, tzinfo=timezone.utc)
        # Probability moves but the pick stays.
        snapshot_calls([make_game(id=1, away_prob=60.0, home_prob=40.0)], calls, later)
        c = calls[0]
        self.assertEqual(c["pick"], "BOS")
        self.assertAlmostEqual(c["pick_prob"], 0.60)
        self.assertAlmostEqual(c["first_pick_prob"], 0.55)
        self.assertEqual(c["first_pick"], "BOS")
        self.assertEqual(c["first_snapshot_at"], NOW.isoformat())
        self.assertEqual(c["snapshot_at"], later.isoformat())
        self.assertEqual(c["revision_count"], 1)
        # Side flip: the frozen call follows the model until puck drop.
        later2 = datetime(2026, 11, 25, 22, 0, tzinfo=timezone.utc)
        snapshot_calls([make_game(id=1, away_prob=44.0, home_prob=56.0)], calls, later2)
        self.assertEqual(c["pick"], "MTL")
        self.assertAlmostEqual(c["pick_prob"], 0.56)
        self.assertAlmostEqual(c["away_prob"], 0.44)
        self.assertAlmostEqual(c["home_prob"], 0.56)
        self.assertEqual(c["first_pick"], "BOS")
        self.assertEqual(c["revision_count"], 2)
        self.assertEqual(c["status"], "open")

    def test_open_public_call_not_refrozen_after_kickoff_or_live(self):
        calls: list = []
        snapshot_calls([make_game(id=1, away_prob=55.0, home_prob=45.0)], calls, NOW)
        # Kickoff passed, even if the feed still says FUT.
        snap = dict(calls[0])
        snapshot_calls(
            [make_game(id=1, away_prob=70.0, home_prob=30.0)],
            calls,
            datetime(2026, 11, 25, 23, 30, tzinfo=timezone.utc),
        )
        self.assertEqual(calls[0]["pick"], "BOS")
        self.assertAlmostEqual(calls[0]["pick_prob"], 0.55)
        self.assertEqual(calls[0], snap)
        # Live state before the nominal kickoff also freezes the call.
        calls2: list = []
        snapshot_calls([make_game(id=2, start_time_utc="2026-11-25T23:00:00Z")], calls2, NOW)
        before = dict(calls2[0])
        snapshot_calls(
            [make_game(id=2, start_time_utc="2026-11-25T23:00:00Z", game_state="LIVE", away_prob=80.0, home_prob=20.0)],
            calls2,
            NOW,
        )
        self.assertEqual(calls2[0], before)

    def test_graded_public_call_never_refrozen(self):
        calls: list = []
        snapshot_calls([make_game(id=1, away_prob=55.0, home_prob=45.0)], calls, NOW)
        grade_calls([make_game(id=1, game_state="FINAL", away_score=3, home_score=2, start_time_utc=PAST)], calls, [], NOW)
        graded = dict(calls[0])
        snapshot_calls([make_game(id=1, away_prob=70.0, home_prob=30.0)], calls, NOW)
        self.assertEqual(calls[0], graded)

    def test_legacy_open_call_backfills_first_sight_and_refreezes(self):
        legacy = {
            "id": 1,
            "call_id": 1,
            "date": "2026-11-25",
            "away": "BOS",
            "home": "MTL",
            "pick": "BOS",
            "pick_prob": 0.55,
            "away_prob": 0.55,
            "home_prob": 0.45,
            "kickoff": FUTURE,
            "snapshot_at": "2026-11-24T12:00:00+00:00",
            "status": "open",
            "closing_prob": None,
            "result": None,
            "final_score": None,
            "graded_at": None,
        }
        calls = [legacy]
        snapshot_calls([make_game(id=1, away_prob=60.0, home_prob=40.0)], calls, NOW)
        c = calls[0]
        self.assertEqual(c["first_pick"], "BOS")
        self.assertAlmostEqual(c["first_pick_prob"], 0.55)
        self.assertEqual(c["first_snapshot_at"], "2026-11-24T12:00:00+00:00")
        self.assertEqual(c["freeze_rule"], "last_pregame_run")
        self.assertAlmostEqual(c["pick_prob"], 0.60)
        self.assertEqual(c["revision_count"], 1)

    def test_missing_game_leaves_open_call_untouched(self):
        calls: list = []
        snapshot_calls([make_game(id=1)], calls, NOW)
        snap = dict(calls[0])
        other = datetime(2026, 11, 25, 18, 0, tzinfo=timezone.utc)
        snapshot_calls([make_game(id=2)], calls, other)
        self.assertEqual(calls[0], snap)

    def test_update_calls_ledger(self):
        d = tempfile.mkdtemp()
        games = [make_game(id=1)]
        private = os.path.join(d, "private")
        res = update_calls_ledger(d, games, NOW, private_dir=private)
        self.assertIn("summary", res)
        self.assertIn("admin_summary", res)
        self.assertIn("recent", res)
        self.assertTrue(os.path.exists(os.path.join(d, "calls_history.json")))
        self.assertFalse(os.path.exists(os.path.join(d, "calls_ledger.json")))
        self.assertTrue(os.path.exists(os.path.join(private, "calls_ledger.json")))
        self.assertTrue(os.path.exists(os.path.join(d, "calls_scoreboard.json")))


if __name__ == "__main__":
    unittest.main()
