"""xG feature tests: train/inference parity and graceful fallback."""

import unittest

import pandas as pd

from src.xg_features import (
    LEAGUE_XG_PER_SHOT,
    add_xg_features,
    fallback_fill,
    feature_names,
    fill_xg_nans,
    next_game_features,
)


def _history(n=6):
    """A player's games, oldest first, with plausible xG values."""
    return [
        {
            "playerId": 1,
            "gameId": 900 + i,
            "Date": pd.Timestamp("2026-11-01") + pd.Timedelta(days=2 * i),
            "xg": 0.2 + 0.1 * i,
            "xg_pp": 0.05 * i,
            "shots": 2 + i,
            "on_goal": 1 + i,
            "xg_per_shot": 0.08,
            "xg_max": 0.2 + 0.05 * i,
        }
        for i in range(n)
    ]


class TestFeatureNames(unittest.TestCase):
    def test_names_are_stable_and_unique(self):
        names = feature_names()
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("roll5_xg_xg", names)
        self.assertIn("roll10_xg_shots", names)
        self.assertIn("season_xg_pg", names)
        self.assertEqual(len(names), 14)


class TestTrainInferenceParity(unittest.TestCase):
    def test_training_row_equals_next_game_summary(self):
        """The shifted training feature must equal the un-shifted inference one.

        Row N's features are built from games < N. The inference summary for
        games < N must therefore match it exactly, or the shipped model is
        served numbers it never saw in training.
        """
        rows = _history(6)
        xg_df = pd.DataFrame(rows)[["playerId", "gameId", "xg", "xg_pp", "shots",
                                    "on_goal", "xg_per_shot", "xg_max"]]
        players = pd.DataFrame([{ "playerId": r["playerId"], "gameId": r["gameId"],
                                  "Date": r["Date"],
                                  "roll10_goals": 0.4, "roll10_sog": 2.5}
                                for r in rows])
        trained = add_xg_features(players, xg_df).sort_values("Date")

        for k in range(1, len(rows)):
            inferred = next_game_features(rows[:k])
            trained_row = trained.iloc[k]
            for name in feature_names():
                if name.startswith("season_"):
                    continue  # season window is checked separately
                self.assertAlmostEqual(
                    float(trained_row[name]), float(inferred[name]), places=9,
                    msg=f"row {k} feature {name}",
                )

    def test_season_rate_uses_prior_games_only(self):
        rows = _history(4)
        out = next_game_features(rows, season=2026)
        expected = sum(r["xg"] for r in rows) / len(rows)
        self.assertAlmostEqual(out["season_xg_pg"], expected, places=9)


class TestFallback(unittest.TestCase):
    def test_missing_history_is_not_zeroed(self):
        feats = {"roll10_goals": 0.42, "roll10_sog": 2.6}
        out = fallback_fill(dict(feats))
        self.assertAlmostEqual(out["roll5_xg_xg"], 0.42)
        self.assertAlmostEqual(out["roll5_xg_on_goal"], 2.6)
        self.assertAlmostEqual(out["roll5_xg_shots"], 2.6 * 1.5)
        self.assertAlmostEqual(out["roll5_xg_xg_per_shot"], LEAGUE_XG_PER_SHOT)
        for name in feature_names():
            self.assertIn(name, out)
            self.assertFalse(pd.isna(out[name]), name)

    def test_fill_xg_nans_matches_fallback(self):
        df = pd.DataFrame([{"roll10_goals": 0.3, "roll10_sog": 2.0,
                            **{n: pd.NA for n in feature_names()}}])
        filled = fill_xg_nans(df)
        self.assertAlmostEqual(float(filled.loc[0, "roll5_xg_xg"]), 0.3)
        self.assertAlmostEqual(float(filled.loc[0, "season_shot_pg"]), 3.0)


if __name__ == "__main__":
    unittest.main()
