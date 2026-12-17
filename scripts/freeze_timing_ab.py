#!/usr/bin/env python3
"""A/B replay: first-sight vs last-pre-game call freezing.

Public calls used to freeze at first sight. Since 2026-12-17 they freeze at
the last pipeline run before faceoff (``FREEZE_RULE`` in ``src/calls_ledger.py``).
This script replays both rules on the graded public call record:

- first-sight: the stored ``pick`` / ``pick_prob`` from ``docs/calls_history.json``.
- last-pre-game: the latest pre-game model probabilities for that game found in
  the git history of ``docs/data.json`` (pipeline snapshots), with the game's
  final score deciding the result.

Output contains no odds and is safe to run locally. It does not write to
``docs/``; pass ``--out`` to save a private JSON report (default:
``data/backtest/freeze_timing_ab.json``, gitignored).

Usage:
    python scripts/freeze_timing_ab.py
    python scripts/freeze_timing_ab.py --format json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HISTORY = REPO_ROOT / "docs" / "calls_history.json"
DEFAULT_OUT = REPO_ROOT / "data" / "backtest" / "freeze_timing_ab.json"
PREGAME_STATES = ("", "FUT", "PRE", "PREGAME", "SCHEDULED", "TBD")
LAST_PREGAME = object()


def _parse_ts(value: Any) -> dt.datetime | None:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _prob(value: Any) -> float | None:
    try:
        p = float(value)
    except (TypeError, ValueError):
        return None
    if p > 1.5:  # percent scale (e.g. 55.0)
        p = p / 100.0
    return p if 0.0 <= p <= 1.0 else None


def _final_scores(calls: list[dict[str, Any]]) -> dict[Any, tuple[int, int]]:
    scores: dict[Any, tuple[int, int]] = {}
    for c in calls:
        score = str(c.get("final_score") or "")
        if "-" not in score:
            continue
        parts = score.split("-", 1)
        try:
            scores[c.get("id")] = (int(parts[0]), int(parts[1]))
        except ValueError:
            continue
    return scores


def _git_commits(repo: str) -> list[tuple[str, dt.datetime]]:
    proc = subprocess.run(
        ["git", "-C", repo, "log", "--format=%H\t%cI", "--", "docs/data.json"],
        capture_output=True, text=True, check=True,
    )
    out: list[tuple[str, dt.datetime]] = []
    for line in proc.stdout.splitlines():
        if "\t" not in line:
            continue
        sha, when = line.split("\t", 1)
        ts = _parse_ts(when)
        if ts is not None:
            out.append((sha, ts))
    return out


def _show_json(repo: str, sha: str) -> dict[str, Any]:
    proc = subprocess.run(
        ["git", "-C", repo, "show", f"{sha}:docs/data.json"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        return {}
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _snapshot_stamp(data: dict[str, Any], commit_ts: dt.datetime) -> dt.datetime:
    meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    return _parse_ts(meta.get("updated_utc")) or commit_ts


def find_last_pregame(
    repo: str,
    calls: list[dict[str, Any]],
) -> dict[Any, dict[str, Any]]:
    """Map call id -> last pre-game snapshot before kickoff from git history."""
    pending: dict[Any, dt.datetime] = {}
    for c in calls:
        kickoff = _parse_ts(c.get("kickoff"))
        if kickoff is not None:
            pending[c.get("id")] = kickoff
    found: dict[Any, dict[str, Any]] = {}
    if not pending:
        return found

    for sha, commit_ts in _git_commits(repo):
        if not pending:
            break
        if commit_ts > max(pending.values()):
            continue
        if commit_ts < min(pending.values()) - dt.timedelta(days=5):
            break
        data = _show_json(repo, sha)
        games = data.get("games")
        if not isinstance(games, list):
            continue
        stamp = _snapshot_stamp(data, commit_ts)
        for game in games:
            if not isinstance(game, dict):
                continue
            gid = game.get("id")
            if gid not in pending or gid in found:
                continue
            state = str(game.get("game_state") or "").upper()
            if state not in PREGAME_STATES:
                continue
            start = _parse_ts(game.get("start_time_utc")) or pending[gid]
            if stamp >= start:
                continue
            away_p = _prob(game.get("away_prob"))
            home_p = _prob(game.get("home_prob"))
            if away_p is None or home_p is None:
                continue
            if away_p >= home_p:
                pick, prob = game.get("away"), away_p
            else:
                pick, prob = game.get("home"), home_p
            found[gid] = {
                "pick": pick,
                "pick_prob": prob,
                "away_prob": away_p,
                "home_prob": home_p,
                "snapshot_at": stamp.isoformat(),
                "commit": sha[:10],
            }
    return found


def _is_win(call: dict[str, Any], pick: str, scores: dict[Any, tuple[int, int]]) -> bool | None:
    score = scores.get(call.get("id"))
    if score is None:
        return None
    a, h = score
    if pick == call.get("away"):
        return a > h
    if pick == call.get("home"):
        return h > a
    return None


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    graded = [r for r in rows if r.get("won") is not None]
    wins = sum(1 for r in graded if r["won"])
    losses = len(graded) - wins
    briers = [(r["prob"] - (1.0 if r["won"] else 0.0)) ** 2 for r in graded]
    leads = [r["lead_hours"] for r in rows if r.get("lead_hours") is not None]
    return {
        "n": len(graded),
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins / len(graded), 4) if graded else None,
        "brier": round(sum(briers) / len(briers), 5) if briers else None,
        "median_lead_hours": round(statistics.median(leads), 2) if leads else None,
    }


def build_report(calls: list[dict[str, Any]], last: dict[Any, dict[str, Any]]) -> dict[str, Any]:
    scores = _final_scores(calls)
    graded = [c for c in calls if c.get("result") in ("win", "loss")]
    rows: list[dict[str, Any]] = []
    flips: list[dict[str, Any]] = []
    unresolved = 0
    for c in graded:
        gid = c.get("id")
        snap = last.get(gid)
        if snap is None:
            unresolved += 1
        first_win = c.get("result") == "win"
        first_pick = c.get("pick")
        first_prob = _prob(c.get("pick_prob"))
        kickoff = _parse_ts(c.get("kickoff"))
        first_at = _parse_ts(c.get("first_snapshot_at") or c.get("snapshot_at"))
        row: dict[str, Any] = {
            "id": gid,
            "date": c.get("date"),
            "first_pick": first_pick,
            "first_prob": first_prob,
            "first_win": first_win,
            "last_pick": None,
            "last_prob": None,
            "last_win": None,
            "flipped": False,
            "first_lead_hours": round((kickoff - first_at).total_seconds() / 3600.0, 2)
            if kickoff and first_at else None,
            "last_lead_hours": None,
        }
        if snap is not None:
            last_win = _is_win(c, snap["pick"], scores)
            snap_at = _parse_ts(snap["snapshot_at"])
            row.update({
                "last_pick": snap["pick"],
                "last_prob": snap["pick_prob"],
                "last_win": last_win,
                "flipped": snap["pick"] != first_pick,
                "last_lead_hours": round((kickoff - snap_at).total_seconds() / 3600.0, 2)
                if kickoff and snap_at else None,
            })
            if snap["pick"] != first_pick and last_win is not None:
                flips.append({
                    "id": gid,
                    "date": c.get("date"),
                    "first_pick": first_pick,
                    "first_win": first_win,
                    "last_pick": snap["pick"],
                    "last_win": last_win,
                })
        rows.append(row)

    matched = [r for r in rows if r["last_win"] is not None and r["last_prob"] is not None]
    first_summary = _summarize([
        {"prob": r["first_prob"], "won": r["first_win"], "lead_hours": r["first_lead_hours"]}
        for r in rows if r["first_prob"] is not None
    ])
    first_matched = _summarize([
        {"prob": r["first_prob"], "won": r["first_win"], "lead_hours": r["first_lead_hours"]}
        for r in matched if r["first_prob"] is not None
    ])
    last_summary = _summarize([
        {"prob": r["last_prob"], "won": r["last_win"], "lead_hours": r["last_lead_hours"]}
        for r in matched
    ])
    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "graded_calls": len(graded),
        "matched_calls": len(matched),
        "unresolved": unresolved,
        "first_sight": first_summary,
        "first_sight_matched": first_matched,
        "last_pregame": last_summary,
        "flips": {
            "count": len(flips),
            "first_sight_wins": sum(1 for f in flips if f["first_win"]),
            "last_pregame_wins": sum(1 for f in flips if f["last_win"]),
            "games": flips,
        },
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="A/B replay of public call freeze timing.")
    parser.add_argument("--repo", default=str(REPO_ROOT))
    parser.add_argument("--history", default=str(DEFAULT_HISTORY))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--format", choices=("table", "json"), default="table")
    args = parser.parse_args()

    try:
        calls = json.loads(Path(args.history).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Error: cannot read {args.history}: {exc}", file=sys.stderr)
        return 1
    if isinstance(calls, dict):
        calls = calls.get("calls") or []
    calls = [c for c in calls if isinstance(c, dict)]

    last = find_last_pregame(args.repo, calls)
    report = build_report(calls, last)

    out_path = Path(args.out)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.format == "json":
        print(json.dumps(report, indent=2))
        return 0
    fs, fm, lp, fl = report["first_sight"], report["first_sight_matched"], report["last_pregame"], report["flips"]
    print(
        f"Graded public calls: {report['graded_calls']}, matched on both rules: "
        f"{report['matched_calls']} (unresolved: {report['unresolved']})"
    )
    print(f"{'Rule':<16}{'n':>4}  {'Record':>7}  {'Win%':>6}  {'Brier':>7}  {'Median lead':>11}")
    for name, s in (("first_sight_all", fs), ("first_sight*", fm), ("last_pregame*", lp)):
        rec = f"{s['wins']}-{s['losses']}"
        wr = f"{s['win_rate'] * 100:.1f}%" if s["win_rate"] is not None else "—"
        brier = f"{s['brier']:.5f}" if s["brier"] is not None else "—"
        lead = f"{s['median_lead_hours']:.1f}h" if s["median_lead_hours"] is not None else "—"
        print(f"{name:<16}{s['n']:>4}  {rec:>7}  {wr:>6}  {brier:>7}  {lead:>11}")
    print("* matched subset (same games scored under both rules)")
    print(
        f"Side flips: {fl['count']} — first-sight {fl['first_sight_wins']}-"
        f"{fl['count'] - fl['first_sight_wins']}, last-pre-game "
        f"{fl['last_pregame_wins']}-{fl['count'] - fl['last_pregame_wins']}"
    )
    print(f"Report written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
