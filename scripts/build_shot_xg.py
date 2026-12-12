"""Build the per-player per-game xG aggregate from MoneyPuck shot data.

MoneyPuck publishes shot-level data (one row per shot) rather than per-game
skater summaries. This script aggregates it into one row per player per game,
which is what the goal and shots models consume.

Two joins are needed and both are easy to get wrong:

1. The shot files carry no date. Their ``game_id`` is a **per-season counter**
   (20001, 20002, ...) that restarts every season, so it is only unique within
   a season.
2. The NHL ``gameId`` lives in MoneyPuck's team ``gameByGame`` file, alongside
   the date and both team codes.

So the bridge is (season, home team, away team) -> NHL game id, consuming each
fixture once. Joining on ``game_id`` alone silently multiplies rows by the
number of seasons, which is asserted against below.

Usage (run from the repo root):
    python scripts/build_shot_xg.py --data-dir data
    python scripts/build_shot_xg.py --data-dir data --seasons 2026 --refresh

Outputs (both under ``data/``, gitignored and cached by the workflow):
    data/shot_xg_player_game.csv
    data/shot_xg_games.csv
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import urllib.request
import zipfile

import pandas as pd

SHOT_URL = "https://peter-tanner.com/moneypuck/downloads/shots_{year}.zip"
GBG_URL = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"

USE_COLS = [
    "shooterPlayerId", "shooterName", "game_id", "season", "isPlayoffGame",
    "teamCode", "homeTeamCode", "awayTeamCode",
    "xGoal", "goal", "shotWasOnGoal",
    "arenaAdjustedShotDistance", "shotAngleAdjusted", "shotRebound", "shotRush",
    "shotOnEmptyNet", "homeSkatersOnIce", "awaySkatersOnIce",
    "shootingTeamForwardsOnIce",
]
RENAME = {
    "xGoal": "xg",
    "shotWasOnGoal": "on_goal",
    "arenaAdjustedShotDistance": "dist_mean",
    "shotAngleAdjusted": "angle",
    "shotRebound": "rebound",
    "shotRush": "rush",
    "shotOnEmptyNet": "empty_net",
    "homeSkatersOnIce": "home_sk",
    "awaySkatersOnIce": "away_sk",
    "shootingTeamForwardsOnIce": "fwd_on",
    "teamCode": "team",
    "isPlayoffGame": "playoff",
}


def _fetch(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "hockeypicks-ai/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _shots_frame(blob: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        with zf.open(name) as fh:
            df = pd.read_csv(fh, usecols=lambda c: c in USE_COLS, low_memory=False)
    return df.rename(columns=RENAME)


def _strength(row: pd.Series) -> str:
    try:
        if int(row["empty_net"]) == 1:
            return "EN"
        mine = int(row["fwd_on"]) if pd.notna(row["fwd_on"]) else None
        hs, as_ = row["home_sk"], row["away_sk"]
        if mine is None or pd.isna(hs) or pd.isna(as_):
            return "UNK"
        hs, as_ = int(hs), int(as_)
        opp = as_ if hs >= as_ else hs
        return "PP" if mine > opp else "SH" if mine < opp else "EV"
    except (TypeError, ValueError, KeyError):
        return "UNK"


def build_bridge(shots: pd.DataFrame, gbg: pd.DataFrame) -> pd.DataFrame:
    gbg = gbg.copy()
    gbg["home_or_away"] = gbg["home_or_away"].astype(str).str.upper().str[0]
    home = (gbg[gbg["home_or_away"] == "H"][["season", "gameId", "team", "gameDate"]]
            .rename(columns={"team": "home"}).drop_duplicates("gameId"))
    away = (gbg[gbg["home_or_away"] == "A"][["gameId", "team"]]
            .rename(columns={"team": "away"}).drop_duplicates("gameId"))
    nhl = home.merge(away, on="gameId", how="left")
    nhl["date_str"] = pd.to_datetime(
        nhl["gameDate"].astype(str).str.replace(r"\.0$", "", regex=True),
        format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")

    mp = (shots.groupby(["season", "game_id"], observed=True)
          .agg(home=("homeTeamCode", "first"), away=("awayTeamCode", "first"))
          .reset_index())

    rows = []
    for year, grp in mp.groupby("season", observed=True):
        target = nhl[nhl["season"] == year]
        pool: dict[tuple[str, str], list[tuple[int, str]]] = {}
        for r in target.sort_values("gameId").itertuples(index=False):
            pool.setdefault((str(r.home).upper(), str(r.away).upper()), []).append(
                (int(r.gameId), r.date_str or None))
        used: set[int] = set()
        for r in grp.sort_values("game_id").itertuples(index=False):
            key = (str(r.home).upper(), str(r.away).upper())
            pick = next((c for c in pool.get(key, []) if c[0] not in used), None)
            if pick:
                used.add(pick[0])
            rows.append({"season": int(year), "mp_game_id": int(r.game_id),
                         "date_str": pick[1] if pick else None,
                         "nhl_game_id": pick[0] if pick else None})
    return pd.DataFrame(rows)


def aggregate(shots: pd.DataFrame, bridge: pd.DataFrame) -> pd.DataFrame:
    n_raw = len(shots)
    merged = shots.merge(bridge[["season", "mp_game_id", "nhl_game_id", "date_str"]],
                         left_on=["season", "game_id"], right_on=["season", "mp_game_id"],
                         how="left", validate="many_to_one")
    if len(merged) != n_raw:
        raise RuntimeError(f"row fan-out in bridge join: {n_raw:,} in, {len(merged):,} out")

    rows = []
    for (pid, gid), grp in merged.groupby(["shooterPlayerId", "nhl_game_id"], observed=True):
        if pd.isna(gid):
            continue
        first = grp.iloc[0]
        xg_total = float(grp["xg"].sum())
        rows.append({
            "playerId": int(pid), "gameId": int(gid),
            # Carried through so feature building needs no external join.
            "date": first.get("date_str"),
            "shooterName": first.get("shooterName"), "team": first.get("team"),
            "season": int(first["season"]), "is_playoff": int(first.get("playoff") or 0),
            "xg": xg_total,
            "xg_pp": float(grp.loc[grp["strength"] == "PP", "xg"].sum()),
            "goals": int(grp["goal"].sum()),
            "shots": len(grp),
            "on_goal": int(grp["on_goal"].sum()),
            "shots_pp": int((grp["strength"] == "PP").sum()),
            "xg_per_shot": float(xg_total / len(grp)) if len(grp) else 0.0,
            "xg_max": float(grp["xg"].max()),
        })
    out = pd.DataFrame(rows)
    return out.sort_values(["playerId", "gameId"]).reset_index(drop=True)


def build(data_dir: str, seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    player_games = os.path.join(data_dir, "player_game_logs", "history", "player_games.csv.gz")
    have_cache = os.path.exists(player_games)
    if not have_cache:
        # The cross-check below is a safety net, not a requirement: the bridge
        # and row-count assertions still guard the join.
        print(f"  WARNING: {player_games} missing; skipping goal cross-check", flush=True)

    print("fetching MoneyPuck gameByGame bridge…", flush=True)
    gbg = pd.read_csv(io.BytesIO(_fetch(GBG_URL)),
                      usecols=["season", "gameId", "gameDate", "team", "home_or_away"],
                      low_memory=False)

    frames = []
    for year in seasons:
        print(f"  fetching shots_{year}.zip…", flush=True)
        frames.append(_shots_frame(_fetch(SHOT_URL.format(year=year))))
    shots = pd.concat(frames, ignore_index=True)
    shots["strength"] = shots.apply(_strength, axis=1)

    bridge = build_bridge(shots, gbg)
    matched = bridge["nhl_game_id"].notna().sum()
    print(f"  bridge: {matched:,}/{len(bridge):,} games matched to an NHL id")

    out = aggregate(shots, bridge)

    # Sanity: goals must agree with our own cached game logs.
    if have_cache:
        logs = pd.read_csv(player_games, usecols=["gameId", "playerId", "goals"])
        chk = out.merge(logs, on=["gameId", "playerId"], suffixes=("", "_log"))
        if len(chk):
            agree = float((chk["goals"] == chk["goals_log"]).mean())
            print(f"  goals agree with cached logs: {agree*100:.2f}% on {len(chk):,} player-games")
            if agree < 0.98:
                raise RuntimeError("shot aggregate disagrees with game logs — refusing to write")
    print(f"  rows={len(out):,} players={out['playerId'].nunique():,} games={out['gameId'].nunique():,}")
    return out


def refresh(data_dir: str, seasons: list[int]) -> pd.DataFrame:
    """Rebuild only ``seasons`` and merge them into the existing aggregate.

    The active season gains games every day; rebuilding all six seasons each
    run would re-download ~100 MB for no reason. This keeps one season current
    while leaving history untouched.
    """
    out_csv = os.path.join(data_dir, "shot_xg_player_game.csv")
    new = build(data_dir, seasons)
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        old = old[~old["season"].isin(seasons)]
        new = pd.concat([old, new], ignore_index=True)
    return new.sort_values(["playerId", "gameId"]).reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--seasons", default="2021,2022,2023,2024,2025,2026")
    ap.add_argument("--refresh", action="store_true",
                    help="rebuild every requested season from scratch")
    ap.add_argument("--refresh-active", action="store_true",
                    help="rebuild only the season currently in progress")
    args = ap.parse_args()

    out_csv = os.path.join(args.data_dir, "shot_xg_player_game.csv")
    if args.refresh_active:
        import datetime as _dt
        today = _dt.date.today()
        seasons = [today.year if today.month >= 7 else today.year - 1]
    else:
        seasons = [int(s) for s in args.seasons.split(",") if s.strip()]

    if os.path.exists(out_csv) and not args.refresh:
        print(f"{out_csv} exists; refreshing seasons {seasons} only")
        df = refresh(args.data_dir, seasons)
    else:
        if args.refresh:
            print("full refresh requested; rebuilding every requested season")
        df = build(args.data_dir, seasons)
    df.to_csv(out_csv, index=False)
    print(f"wrote {out_csv} ({len(df):,} player-games)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
