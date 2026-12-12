"""Shot-level expected-goals features, shared by training and inference.

The shot aggregate (``data/shot_xg_player_game.csv``) is built by
``scripts/build_shot_xg.py``. Every feature here is derived from a player's
games strictly *before* the one being predicted, so the same code can serve
both the walk-forward trainer and the live path:

* training calls :func:`add_xg_features`, which shifts each player's series by
  one game;
* inference calls :func:`next_game_features`, which summarises the games the
  player has already played.

Both produce the same names, and ``tests/test_xg_features.py`` asserts they
agree for the same history.

MoneyPuck's xG is a per-shot probability fitted on historical shots. Using it
as an input feature is fine; using a player's *future* xG would leak, which is
why nothing below reads forward.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

WINDOWS = (5, 10)

# Source columns rolled forward from the shot aggregate.
ROLL_COLS = ("xg", "xg_pp", "shots", "on_goal", "xg_per_shot", "xg_max")
# League xG per shot; used only when a player has no shot history at all.
LEAGUE_XG_PER_SHOT = 0.0724


def _feature_name(window: int, col: str) -> str:
    return f"roll{window}_xg_{col}"


def feature_names() -> list[str]:
    """Stable order of the features this module produces."""
    out: list[str] = []
    for w in WINDOWS:
        for c in ROLL_COLS:
            out.append(_feature_name(w, c))
    out += ["season_xg_pg", "season_shot_pg"]
    return out


def load_shot_xg(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in ("playerId", "gameId"):
        df[c] = df[c].astype("int64")
    return df


def join_history(players: pd.DataFrame, xg: pd.DataFrame) -> pd.DataFrame:
    """Attach a calendar date to each per-player per-game xG row.

    The aggregate carries its own ``date`` (from the MoneyPuck bridge), so a
    join to the player cache is only needed for older builds that lack it.
    """
    if "date" in xg.columns and xg["date"].notna().any():
        x = xg.copy()
        x["Date"] = pd.to_datetime(x["date"], errors="coerce")
        x = x.dropna(subset=["Date"])
        return x.sort_values(["playerId", "Date"])

    dates = players[["playerId", "gameId"]].copy()
    src_col = "Date" if "Date" in players.columns else "gameDate"
    dates["Date"] = pd.to_datetime(players[src_col], errors="coerce")
    dates = dates.drop_duplicates(["playerId", "gameId"])
    x = xg[["playerId", "gameId"] + list(ROLL_COLS)].merge(
        dates, on=["playerId", "gameId"], how="inner"
    )
    return x.dropna(subset=["Date"]).sort_values(["playerId", "Date"])


def add_xg_features(players: pd.DataFrame, xg: pd.DataFrame) -> pd.DataFrame:
    """Merge point-in-time xG features into a player-game frame (training).

    ``players`` needs ``playerId``, ``gameId`` and a datetime ``Date``.
    """
    players = players.copy()
    hist = join_history(players[["playerId", "gameId", "Date"]], xg)
    hist["Season"] = hist["Date"].dt.year.where(hist["Date"].dt.month >= 7,
                                                hist["Date"].dt.year - 1)

    g = hist.groupby("playerId", group_keys=False)
    for w in WINDOWS:
        for c in ROLL_COLS:
            hist[_feature_name(w, c)] = g[c].apply(
                lambda s, w=w: s.shift(1).rolling(w, min_periods=1).mean()
            )
    sg = hist.groupby(["playerId", "Season"], group_keys=False)
    hist["season_xg_pg"] = sg["xg"].apply(lambda s: s.shift(1).expanding().mean())
    hist["season_shot_pg"] = sg["shots"].apply(lambda s: s.shift(1).expanding().mean())

    names = feature_names()
    return players.merge(hist[["playerId", "gameId"] + names], on=["playerId", "gameId"], how="left")


def next_game_features(rows: Iterable[dict[str, Any]], season: int | None = None) -> dict[str, float]:
    """Features for a player's next game from their already-played games.

    ``rows`` must be ordered oldest-to-newest and carry the ROLL_COLS keys.
    This is the un-shifted twin of :func:`add_xg_features`: it averages the
    games that have happened, which is what the shifted trainer sees on the
    following row.
    """
    rows = [r for r in (rows or []) if isinstance(r, dict)]
    out: dict[str, float] = {}
    for w in WINDOWS:
        chunk = rows[-w:]
        n = len(chunk)
        for c in ROLL_COLS:
            if not n:
                out[_feature_name(w, c)] = 0.0
                continue
            vals = [float(r.get(c) or 0.0) for r in chunk]
            out[_feature_name(w, c)] = float(sum(vals) / n)
    season_rows = [r for r in rows if season is None or int(r.get("Season", season) or season) == season]
    if season_rows:
        out["season_xg_pg"] = float(np.mean([float(r.get("xg") or 0.0) for r in season_rows]))
        out["season_shot_pg"] = float(np.mean([float(r.get("shots") or 0.0) for r in season_rows]))
    else:
        out["season_xg_pg"] = 0.0
        out["season_shot_pg"] = 0.0
    return out


def fallback_fill(feats: dict[str, float]) -> dict[str, float]:
    """Neutral values for a player the shot feed has never seen.

    Filling with zero would claim the player took no shots, which is a much
    stronger (and wrong) statement than "unknown". Shot-derived counts fall
    back to the goals/SOG rates the model already trusts.
    """
    goals = float(feats.get("roll10_goals") or 0.0)
    sog = float(feats.get("roll10_sog") or 0.0)
    for w in WINDOWS:
        feats.setdefault(_feature_name(w, "xg"), goals)
        feats.setdefault(_feature_name(w, "xg_pp"), goals * 0.25)
        feats.setdefault(_feature_name(w, "shots"), sog * 1.5)
        feats.setdefault(_feature_name(w, "on_goal"), sog)
        feats.setdefault(_feature_name(w, "xg_per_shot"), LEAGUE_XG_PER_SHOT)
        feats.setdefault(_feature_name(w, "xg_max"), goals)
    feats.setdefault("season_xg_pg", goals)
    feats.setdefault("season_shot_pg", sog * 1.5)
    return feats


def fill_xg_nans(df: pd.DataFrame) -> pd.DataFrame:
    """Fill uncovered players with the same neutral values inference uses.

    Training and inference must agree on what "no shot history" looks like, or
    the model learns on NaNs and is served finite numbers. This mirrors
    :func:`fallback_fill` column-wise.
    """
    df = df.copy()
    g10 = df.get("roll10_goals", pd.Series(0.0, index=df.index)).fillna(0.0)
    s10 = df.get("roll10_sog", pd.Series(0.0, index=df.index)).fillna(0.0)
    for w in WINDOWS:
        df[_feature_name(w, "xg")] = df[_feature_name(w, "xg")].fillna(g10)
        df[_feature_name(w, "xg_pp")] = df[_feature_name(w, "xg_pp")].fillna(g10 * 0.25)
        df[_feature_name(w, "shots")] = df[_feature_name(w, "shots")].fillna(s10 * 1.5)
        df[_feature_name(w, "on_goal")] = df[_feature_name(w, "on_goal")].fillna(s10)
        df[_feature_name(w, "xg_per_shot")] = df[_feature_name(w, "xg_per_shot")].fillna(LEAGUE_XG_PER_SHOT)
        df[_feature_name(w, "xg_max")] = df[_feature_name(w, "xg_max")].fillna(g10)
    df["season_xg_pg"] = df["season_xg_pg"].fillna(g10)
    df["season_shot_pg"] = df["season_shot_pg"].fillna(s10 * 1.5)
    return df


def history_by_player(hist: pd.DataFrame, season_of: dict[int, int] | None = None) -> dict[int, dict[str, float]]:
    """Precompute next-game features for every player in a joined history."""
    out: dict[int, dict[str, float]] = {}
    for pid, grp in hist.groupby("playerId", sort=False):
        rows = grp.sort_values("Date").to_dict("records")
        season = None
        if season_of and int(pid) in season_of:
            season = season_of[int(pid)]
        out[int(pid)] = next_game_features(rows, season=season)
    return out
