"""Tests for the pre-game rolling feature helpers."""

from __future__ import annotations

import unittest

import pandas as pd

from src.features import (
    add_team_rolling_diff,
    add_team_rolling_features,
    pregame_rolling_mean_for_frame,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Season": ["20242025"] * 6,
            "Date": ["2024-10-01", "2024-10-03", "2024-10-05"] * 2,
            "Team": ["TOR"] * 3 + ["BOS"] * 3,
            "Goals": [3.0, 1.0, 4.0, 2.0, 2.0, 5.0],
            "Shots": [30.0, 25.0, 35.0, 28.0, 31.0, 33.0],
        }
    )


class TestRollingFeatures(unittest.TestCase):
    def test_pregame_values_exclude_current_game(self) -> None:
        out = add_team_rolling_features(_frame(), ["Goals"], prefix="")
        # Sort back to original order by Date within team.
        tor = out[out["Team"] == "TOR"].sort_values("Date")
        # First game: no prior -> 0. Second: (3)/1=3. Third: (3+1)/2=2.
        self.assertEqual(tor["Goals"].tolist(), [0.0, 3.0, 2.0])

    def test_row_order_preserved(self) -> None:
        df = _frame()
        out = add_team_rolling_features(df, ["Goals"])
        self.assertEqual(list(out.index), list(df.index))
        self.assertEqual(out["Date"].tolist(), df["Date"].tolist())

    def test_multiple_stat_columns(self) -> None:
        out = add_team_rolling_features(_frame(), ["Goals", "Shots"])
        bos = out[out["Team"] == "BOS"].sort_values("Date")
        self.assertEqual(bos["Shots"].tolist(), [0.0, 28.0, (28.0 + 31.0) / 2.0])

    def test_empty_frame(self) -> None:
        empty = pd.DataFrame(columns=["Season", "Date", "Team", "Goals"])
        out = add_team_rolling_features(empty, ["Goals"])
        self.assertTrue(out.empty)

    def test_missing_stat_column_is_noop(self) -> None:
        df = _frame()
        out = add_team_rolling_features(df, ["NotAColumn"])
        self.assertNotIn("NotAColumn", out.columns)

    def test_single_stat_helper(self) -> None:
        df = _frame()
        s = pregame_rolling_mean_for_frame(df, "Goals")
        self.assertEqual(len(s), len(df))
        self.assertEqual(s.iloc[0], 0.0)


class TestRollingDiff(unittest.TestCase):
    def test_diff_of_home_and_away_columns(self) -> None:
        df = pd.DataFrame(
            {
                "Goals_home": [1.0, 2.5],
                "Goals_away": [0.5, 1.0],
            }
        )
        out = add_team_rolling_diff(df, ["Goals"])
        self.assertEqual(out["Goals_diff"].tolist(), [0.5, 1.5])

    def test_missing_pair_is_skipped(self) -> None:
        df = pd.DataFrame({"Goals_home": [1.0]})
        out = add_team_rolling_diff(df, ["Goals"])
        self.assertNotIn("Goals_diff", out.columns)

    def test_empty_frame(self) -> None:
        out = add_team_rolling_diff(pd.DataFrame(), ["Goals"])
        self.assertTrue(out.empty)


if __name__ == "__main__":
    unittest.main()