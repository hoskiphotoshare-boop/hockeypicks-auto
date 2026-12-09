"""Private candidate log for evaluating admin selection policies.

The admin ledger only stores the side the max-edge rule picked, so a
favorite-only or market-blend policy cannot be scored on the games where a dog
was picked. This module snapshots *both* sides of every upcoming game:

- ``price`` / ``model_prob``: the first pre-game observation (decision point)
- ``closing_price`` / ``closing_at``: the last pre-game observation
- ``best_price``: best h2h price across the stored books at decision time

Records live in the private admin payload under ``candidates`` and are pruned
after ``keep_days``. Nothing here is published to ``docs/``.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any, Iterable

DEFAULT_KEEP_DAYS = 120
LATE_WINDOW_HOURS = 3.0


def _num(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _prob(value: Any) -> float | None:
    p = _num(value)
    if p is None:
        return None
    if abs(p) > 1.0:
        p = p / 100.0
    return min(1.0, max(0.0, p))


def _kickoff(value: Any) -> dt.datetime | None:
    if isinstance(value, dt.datetime):
        d = value
    elif isinstance(value, str) and value:
        try:
            d = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return d.astimezone(dt.timezone.utc)


def _best_price(book_odds: Any, side: str, reference: float | None) -> float | None:
    """Best sane price across books (reject quotes >2x the cross-book median)."""
    if not isinstance(book_odds, dict):
        return None
    prices = []
    for book in book_odds.values():
        if not isinstance(book, dict):
            continue
        p = _num(book.get(side))
        if p is not None and p > 1.0:
            prices.append(p)
    if not prices:
        return None
    vals = sorted(prices)
    ref = vals[len(vals) // 2] if len(vals) >= 3 else vals[0]
    sane = [p for p in vals if p <= ref * 2.0]
    best = max(sane or vals)
    if reference is not None and best > reference * 2.0:
        return reference
    return best


def collect_candidates(games: Iterable[dict[str, Any]] | None, now_utc: Any) -> list[dict[str, Any]]:
    """Snapshot both sides of each upcoming game at this decision point."""
    now = _kickoff(now_utc) or dt.datetime.now(dt.timezone.utc)
    stamp = now.isoformat()
    out: list[dict[str, Any]] = []
    for game in games or []:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if gid is None:
            continue
        kickoff = _kickoff(game.get("start_time_utc"))
        if kickoff is None or kickoff <= now:
            continue
        hours_to_kick = (kickoff - now).total_seconds() / 3600.0
        in_late_window = 0.0 < hours_to_kick <= LATE_WINDOW_HOURS
        sides: list[dict[str, Any]] = []
        for side in ("away", "home"):
            prob = _prob(game.get(f"{side}_prob"))
            price = _num(game.get(f"{side}_odds"))
            if prob is None or price is None or price <= 1.0:
                sides = []
                break
            sides.append({
                "id": gid,
                "date": game.get("date"),
                "away": game.get("away"),
                "home": game.get("home"),
                "side": side,
                "team": game.get(side),
                "model_prob": round(prob, 6),
                "price": round(price, 4),
                "best_price": _best_price(game.get("book_odds"), side, price),
                "bookmaker": game.get("bookie"),
                "kickoff": kickoff.isoformat(),
                "snapshot_at": stamp,
                "first_snapshot_at": stamp,
                "last_snapshot_at": stamp,
                "closing_price": round(price, 4),
                "closing_at": stamp,
                "late_price": round(price, 4) if in_late_window else None,
                "late_at": stamp if in_late_window else None,
            })
        if len(sides) == 2:
            out.extend(sides)
    return out


def _prune(candidates: list[dict[str, Any]], now: dt.datetime, keep_days: int) -> list[dict[str, Any]]:
    cutoff = (now - dt.timedelta(days=max(1, int(keep_days)))).date().isoformat()
    kept = []
    for c in candidates:
        date = str(c.get("date") or "")
        if date and date < cutoff:
            continue
        kept.append(c)
    return kept


def apply_results(candidates: Iterable[dict[str, Any]] | None, games: Iterable[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Stamp final scores onto candidate records from completed games."""
    scores: dict[Any, tuple[int, int]] = {}
    for g in games or []:
        if not isinstance(g, dict):
            continue
        away = _num(g.get("away_score"))
        home = _num(g.get("home_score"))
        if away is None or home is None:
            continue
        state = str(g.get("game_state") or "").upper()
        if state and state not in ("FINAL", "OFF", "CRIT"):
            continue
        scores[g.get("id")] = (int(away), int(home))
    rows = [dict(c) for c in (candidates or []) if isinstance(c, dict)]
    for c in rows:
        score = scores.get(c.get("id"))
        if score is not None:
            c["final_score"] = f"{score[0]}-{score[1]}"
    return rows


def merge_candidates(
    existing: Iterable[dict[str, Any]] | None,
    new: Iterable[dict[str, Any]] | None,
    *,
    now_utc: Any = None,
    keep_days: int = DEFAULT_KEEP_DAYS,
) -> list[dict[str, Any]]:
    """Merge snapshots, keeping the first decision price and the latest close."""
    merged: dict[tuple[Any, str], dict[str, Any]] = {}
    for source in (existing or [], new or []):
        for c in source:
            if not isinstance(c, dict) or c.get("id") is None or c.get("side") not in ("away", "home"):
                continue
            key = (c["id"], str(c["side"]))
            base = merged.get(key)
            if base is None:
                merged[key] = dict(c)
                continue
            # earliest pre-game snapshot is the decision point
            if str(c.get("snapshot_at") or "") < str(base.get("first_snapshot_at") or "~"):
                for field in ("price", "model_prob", "best_price", "bookmaker", "snapshot_at"):
                    if c.get(field) is not None:
                        base[field] = c[field]
                base["first_snapshot_at"] = c.get("snapshot_at")
            # latest pre-game snapshot is the closing reference
            if str(c.get("snapshot_at") or "") >= str(base.get("last_snapshot_at") or ""):
                base["closing_price"] = c.get("price")
                base["closing_at"] = c.get("snapshot_at")
                base["last_snapshot_at"] = c.get("snapshot_at")
            if c.get("late_price") is not None and str(c.get("snapshot_at") or "") >= str(base.get("late_at") or ""):
                base["late_price"] = c.get("late_price")
                base["late_at"] = c.get("snapshot_at")
    now = _kickoff(now_utc) or dt.datetime.now(dt.timezone.utc)
    rows = _prune(list(merged.values()), now, keep_days)
    return sorted(rows, key=lambda c: (str(c.get("date") or ""), str(c.get("id")), str(c.get("side"))))
