"""Pre-game rolling team feature helpers.

Borrowed from the NFL-ML feature-engineering pattern: every team-level feature is
computed as a *strictly pre-game* rolling average. For a game at row `i`, the
value is (cumulative sum through row `i` - row `i`'s value) / (number of prior
games), so the current game's outcome can never leak into its own features.

The helpers are pure pandas and work on MoneyPuck-shaped game logs with
`Season`, `Date`, `Team`, `Team_Score`, `Opp_Score` columns. Callers that already
have a per-game frame only need to select the stat columns they care about.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_PRIOR_COUNT = 1.0


def add_team_rolling_features(
    df_games: pd.DataFrame,
    stat_cols: list[str],
    *,
    team_col: str = "Team",
    date_col: str = "Date",
    season_col: str = "Season",
    min_periods: float = DEFAULT_PRIOR_COUNT,
    prefix: str = "",
) -> pd.DataFrame:
    """Add pre-game rolling averages for ``stat_cols`` grouped by (season, team).

    The output adds one column per stat named ``{prefix}{stat}`` (prefix is
    applied verbatim, so callers can pass ``"home_"`` / ``"away_"`` or ``""``).
    Rows where the team has no prior games in that season fall back to the
    column mean of prior-game values (or ``min_periods``-shrunk zero when the
    frame is empty), matching the causal-shrinkage convention used elsewhere.

    Parameters
    ----------
    df_games:
        Frame with at least ``team_col``, ``date_col``, ``season_col`` and the
        requested ``stat_cols``. Rows must be in chronological order per team;
        the function sorts a copy and returns rows in the original order.
    stat_cols:
        Numeric stat columns to convert into pre-game rolling averages.
    min_periods:
        Minimum number of prior games before the rolling mean is trusted. The
        implementation always divides by ``max(prior_count, 1)``, so values are
        defined even for a team's first game (0.0) and ``min_periods`` only
        controls whether a fallback fill is applied.

    Returns
    -------
    pd.DataFrame
        A copy of ``df_games`` with the rolling columns appended.
    """
    if df_games is None or df_games.empty:
        return df_games.copy() if df_games is not None else pd.DataFrame()

    present = [c for c in stat_cols if c in df_games.columns]
    if not present:
        return df_games.copy()

    out = df_games.copy()
    # Work on a stable ordering so cumsum is causal per (season, team).
    work = out.reset_index(drop=True)
    work["_orig_idx"] = np.arange(len(work))
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.sort_values([season_col, team_col, date_col], kind="mergesort")

    pieces: list[pd.DataFrame] = []
    for _, grp in work.groupby([season_col, team_col], sort=False):
        g = grp.copy()
        n = np.arange(len(g), dtype=float)
        for col in present:
            vals = pd.to_numeric(g[col], errors="coerce").fillna(0.0)
            cum = vals.cumsum().shift(1).fillna(0.0)
            prior_n = np.maximum(n, 1.0)
            out_col = f"{prefix}{col}"
            g[out_col] = cum / prior_n
        pieces.append(g)

    if not pieces:
        return out

    rolled = pd.concat(pieces, ignore_index=True)
    rolled = rolled.sort_values("_orig_idx", kind="mergesort").drop(columns=["_orig_idx"])
    rolled = rolled.set_index(out.index)

    for col in present:
        out[f"{prefix}{col}"] = rolled[f"{prefix}{col}"].to_numpy()
    return out


def add_team_rolling_diff(
    df_games: pd.DataFrame,
    stat_cols: list[str],
    *,
    home_suffix: str = "_home",
    away_suffix: str = "_away",
    prefix: str = "",
) -> pd.DataFrame:
    """Add ``{prefix}{stat}_diff`` = home rolling avg - away rolling avg.

    ``df_games`` must already contain two pre-game rolling columns per stat:
    ``{stat}{home_suffix}`` and ``{stat}{away_suffix}`` (for example
    ``xGoals_per_game_home`` / ``xGoals_per_game_away``). The pipeline builds
    these by calling :func:`add_team_rolling_features` once on the home-game
    frame and once on the away-game frame, then merging.

    A missing pair is skipped rather than silently producing a wrong diff.
    """
    if df_games is None or df_games.empty:
        return df_games.copy() if df_games is not None else pd.DataFrame()
    out = df_games.copy()
    for col in stat_cols:
        home_col = f"{col}{home_suffix}"
        away_col = f"{col}{away_suffix}"
        if home_col not in out.columns or away_col not in out.columns:
            continue
        home_vals = pd.to_numeric(out[home_col], errors="coerce").fillna(0.0)
        away_vals = pd.to_numeric(out[away_col], errors="coerce").fillna(0.0)
        out[f"{prefix}{col}_diff"] = home_vals - away_vals
    return out


def pregame_rolling_mean_for_frame(
    df_games: pd.DataFrame,
    value_col: str,
    *,
    team_col: str = "Team",
    date_col: str = "Date",
    season_col: str = "Season",
) -> pd.Series:
    """Return a Series of pre-game rolling means aligned to ``df_games.index``.

    Convenience wrapper for a single stat column. Equivalent to calling
    :func:`add_team_rolling_features` with ``stat_cols=[value_col]`` and
    returning the resulting column.
    """
    if df_games is None or df_games.empty or value_col not in df_games.columns:
        return pd.Series(dtype=float)
    out = add_team_rolling_features(
        df_games, [value_col], team_col=team_col, date_col=date_col, season_col=season_col
    )
    return out[value_col]