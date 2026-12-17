"""Model call ledger: snapshot, close, grade, and summarize public/admin calls."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from src.infer_gate import parse_utc_timestamp


UTC_TZ = timezone.utc

# Books the operator can actually bet. bet365 Canada is not in The Odds API's
# CA region (only Pinnacle is fetchable), so the executable default is Pinnacle.
DEFAULT_ALLOWED_BOOKS = ("pinnacle",)


def _allowed_books() -> tuple[str, ...]:
    raw = os.environ.get("HP_ALLOWED_BOOKS", "")
    vals = tuple(s.strip().lower() for s in raw.split(",") if s.strip())
    return vals or DEFAULT_ALLOWED_BOOKS

# Moneyline sanity bounds for admin calls. A best-price quote outside these
# bounds is a parsing/book-feed error, not edge: on 2026-12-03 SEA ML was
# recorded at 34.0 (closing 2.93, +1342% edge) and its +33u swamped the ledger.
MAX_ML_PRICE = 15.0
MAX_ML_EDGE_PCT = 50.0

# The live admin ledger starts here. Earlier calls were priced at the pipeline
# default book (DraftKings/FanDuel/BetMGM/BetOnline), which the operator cannot
# bet, so they are frozen in the 2026-12 KV archive instead of counting as a
# real-money record. This date filter also keeps a stale Actions data/ cache
# from re-adding archived calls on merge.
LEDGER_EPOCH_DATE = "2026-12-10"

EXECUTION_NOTE = (
    "Live ledger starts 2026-12-10 and is Pinnacle-only. "
    "The 65 calls graded 2026-11-28 to 2026-12-08 were priced at the pipeline "
    "default book (DraftKings/FanDuel/BetMGM), not executable for this "
    "operator; they are archived and excluded from the live record."
)

# Public call freeze rule. Calls freeze at the last pipeline run before the
# opening faceoff: an open public call is refreshed on every pre-game run
# until the puck drops, keeping the first-sight values as audit fields.
# Graded calls are never touched. Calls graded before the effective date froze
# at first sight and carry no freeze_rule field.
FREEZE_RULE = "last_pregame_run"
FREEZE_RULE_EFFECTIVE_DATE = "2026-12-17"

# Game states that are still pre-game. Empty is allowed because some callers
# pass schedule rows without a state; LIVE/CRIT/FINAL/OFF are never refreshed.
_PREGAME_STATES = ("", "FUT", "PRE", "PREGAME", "SCHEDULED", "TBD")

# Frozen summary of the archived 2026-11-28 -> 2026-12-08 ledger. Kept in code
# so the admin card can still show that model signal after the reset without
# the live ledger carrying non-executable rows.
ARCHIVED_SUMMARY: dict[str, Any] = {
    "label": "2026-12 archive",
    "window": "2026-11-28 -> 2026-12-08",
    "calls": 65,
    "graded": 65,
    "open": 0,
    "wins": 31,
    "losses": 34,
    "win_rate": 0.4769,
    "profit": -9.75,
    "roi": -0.15,
    "clv": {"n": 65, "mean_pct": -0.82, "beat_pct": 35.38},
    "policy_shadow": {
        "current": {"n": 65, "roi": -0.15},
        "favorite_only": {"n": 39, "roi": 0.169},
        "blend_50": {"n": 31, "roi": -0.1229},
        "blend_25": {"n": 16, "roi": 0.0312},
        "favorite_blend_50": {"n": 20, "roi": 0.1025},
    },
    "note": "Priced at books the operator cannot bet (non-executable); model signal only.",
}


def _plausible_ml_quote(price: float, edge_pct: float) -> bool:
    """Reject impossible moneyline quotes before they enter the ledger."""
    return 1.01 <= price <= MAX_ML_PRICE and edge_pct <= MAX_ML_EDGE_PCT


def _now_iso(now_utc: Any) -> str:
    if hasattr(now_utc, "isoformat"):
        return now_utc.isoformat()
    return str(now_utc)


def _normalize_now(now_utc: Any) -> datetime:
    if isinstance(now_utc, str):
        dt = parse_utc_timestamp(now_utc)
        if dt is None:
            try:
                dt = datetime.fromisoformat(now_utc.replace("Z", "+00:00"))
            except ValueError:
                dt = datetime.now(UTC_TZ)
        now_utc = dt
    if not isinstance(now_utc, datetime):
        now_utc = datetime.now(UTC_TZ)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=UTC_TZ)
    else:
        now_utc = now_utc.astimezone(UTC_TZ)
    return now_utc


def _atomic_write(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def load_calls(path: str) -> list[dict[str, Any]]:
    """Load a calls list, tolerating missing or corrupt files."""
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_calls(path: str, calls: list[dict[str, Any]]) -> None:
    """Atomically persist a calls list."""
    _atomic_write(path, calls if isinstance(calls, list) else [])


def _to_prob(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN guard
        return None
    if abs(f) > 1.0:
        f = f / 100.0
    return f


def _parse_start(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC_TZ)
        return dt.astimezone(UTC_TZ)
    return parse_utc_timestamp(value if isinstance(value, str) else (str(value) if value is not None else None))


def _call_id(call: dict[str, Any]) -> Any:
    return call.get("id", call.get("call_id"))


def _is_admin_call(call: dict[str, Any]) -> bool:
    return "side" in call and "price" in call


def _is_graded(call: dict[str, Any]) -> bool:
    return call.get("result") in ("win", "loss") or call.get("graded_at") is not None


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _num(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _median_price(values: Any) -> float | None:
    vals = sorted(float(v) for v in values if v is not None and float(v) > 1.0)
    if not vals:
        return None
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0


def _best_quote(
    game: dict[str, Any],
    side: str,
    fallback_price: float,
    fallback_book: Any,
    fallback_key: Any = None,
    allowed: tuple[str, ...] | None = None,
) -> tuple[float | None, Any, Any]:
    """Best sane h2h price at an allowed book (2x median guard across all books).

    Returns ``(price, title, key)`` or ``(None, None, None)`` when no allowed
    book quotes the side. Historical calls priced at DraftKings/FanDuel/etc.
    are not executable for the operator.
    """
    allowed_set = set(allowed or _allowed_books())
    books = game.get("book_odds")
    if not isinstance(books, dict) or not books:
        key = str(fallback_key or "").lower()
        if key in allowed_set:
            return fallback_price, fallback_book, fallback_key
        return None, None, None
    quotes: list[tuple[float, Any, str]] = []
    for key, book in books.items():
        if not isinstance(book, dict):
            continue
        price = _num(book.get(side))
        if price is not None and price > 1.0:
            quotes.append((price, book.get("title") or key, str(key).lower()))
    if not quotes:
        return None, None, None
    median = _median_price(p for p, _, _ in quotes)
    sane = [q for q in quotes if median is None or q[0] <= median * 2.0]
    eligible = [q for q in sane if q[2] in allowed_set]
    if not eligible:
        return None, None, None
    best_price, best_book, best_key = max(eligible, key=lambda q: q[0])
    fallback = str(fallback_key or "").lower()
    if fallback in allowed_set and fallback_price >= best_price:
        return fallback_price, fallback_book, fallback_key
    return best_price, best_book, best_key


def snapshot_calls(
    games: list[dict[str, Any]],
    existing: list[dict[str, Any]],
    now_utc: Any,
    *,
    admin: bool = False,
    kind: str | None = None,
    favorite_gate: bool | None = None,
    best_price_execution: bool | None = None,
    **kwargs: Any,
) -> int:
    """Snapshot new open calls. Returns number created.

    ``favorite_gate`` (or ``HP_ADMIN_FAVORITE_GATE=1``) restricts admin calls to
    the side the model gives at least 50%: the 2026-12-09 audit showed the
    max-edge rule buying overrated underdogs (3-21 vs 27-11 for favorites).
    Default off; public calls are unaffected.

    ``best_price_execution`` (default on, opt out with
    ``HP_BEST_PRICE_EXECUTION=0``) takes the best median-guarded h2h price
    across books and recomputes the edge at that price.
    """
    now = _normalize_now(now_utc)
    now_iso = now.isoformat()
    existing_ids = {_call_id(c) for c in (existing or []) if _call_id(c) is not None}
    created = 0
    if favorite_gate is None:
        favorite_gate = _env_flag("HP_ADMIN_FAVORITE_GATE")
    if best_price_execution is None:
        best_price_execution = _env_flag("HP_BEST_PRICE_EXECUTION", default=True)
    allowed_books = _allowed_books()
    is_admin_mode = bool(
        admin
        or kind == 'admin'
        or kwargs.get('is_admin')
        or kwargs.get('admin_mode')
        or (existing and _is_admin_call(existing[0]))
    )

    for game in games or []:
        gid = game.get("id")
        if gid is None or gid in existing_ids:
            continue

        start_dt = _parse_start(game.get("start_time_utc"))
        # Never snapshot a started or unparseable-past game; require future kickoff.
        if start_dt is None or start_dt <= now:
            continue

        is_admin = is_admin_mode

        if is_admin:
            # choose larger of away_edge/home_edge only if edge_pct >= 2 and odds present
            ae = game.get("away_edge")
            he = game.get("home_edge")
            candidates = []
            if isinstance(ae, dict) and ae.get("edge_pct") is not None:
                candidates.append({"side": "away", "edge": ae, "team": game.get("away"), "model_prob": game.get("away_prob")})
            if isinstance(he, dict) and he.get("edge_pct") is not None:
                candidates.append({"side": "home", "edge": he, "team": game.get("home"), "model_prob": game.get("home_prob")})
            chosen = None
            for cand in candidates:
                edge = cand["edge"]
                if edge.get("odds") is None:
                    continue
                try:
                    _edge_pct = float(edge.get("edge_pct", 0) or 0)
                    _price = float(edge.get("odds"))
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(_edge_pct) or not math.isfinite(_price):
                    continue
                side_prob = _to_prob(cand["model_prob"])
                _book = game.get("bookie")
                _book_key = game.get("bookie_key")
                if side_prob is None:
                    continue
                best_price, best_book, best_key = _best_quote(
                    game, cand["side"], _price, _book, _book_key, allowed_books
                )
                if best_price is None:
                    continue
                if best_price_execution and best_price > _price:
                    _price = best_price
                    _book = best_book
                    _book_key = best_key
                    _edge_pct = (side_prob * best_price - 1.0) * 100.0
                elif str(_book_key or "").lower() not in allowed_books:
                    # Default book is not executable; fall back to an allowed one.
                    _price = best_price
                    _book = best_book
                    _book_key = best_key
                    _edge_pct = (side_prob * best_price - 1.0) * 100.0
                if _edge_pct < 2:
                    continue
                if not _plausible_ml_quote(_price, _edge_pct):
                    print(
                        f"Warning: skipping implausible admin call {gid} "
                        f"({cand['team']} ML {_price:g}, edge {_edge_pct:g}%)"
                    )
                    continue
                if favorite_gate and (side_prob is None or side_prob < 0.5):
                    continue
                if chosen is None or _edge_pct > chosen["edge_pct"]:
                    chosen = {
                        **cand,
                        "price": _price,
                        "edge_pct": _edge_pct,
                        "book": _book,
                        "book_key": _book_key,
                        "model_prob_val": side_prob,
                    }
            if chosen is None:
                continue
            side = chosen["side"]
            team = chosen["team"]
            call = {
                "id": gid,
                "call_id": gid,
                "date": game.get("date"),
                "away": game.get("away"),
                "home": game.get("home"),
                "market": "ml",
                "side": side,
                "team": team,
                "price": float(chosen["price"]),
                "bookmaker": chosen["book"],
                "edge": (float(chosen["edge_pct"]) / 100.0),
                "model_prob": chosen["model_prob_val"],
                "kickoff": game.get("start_time_utc"),
                "closing_price": None,
                "closing_at": None,
                "snapshot_at": now_iso,
                "status": "open",
                "result": None,
                "profit": None,
                "final_score": None,
                "graded_at": None,
            }
            existing.append(call)
            existing_ids.add(gid)
            created += 1
        else:
            away_prob = _to_prob(game.get("away_prob"))
            home_prob = _to_prob(game.get("home_prob"))
            if away_prob is None or home_prob is None:
                continue
            if away_prob >= home_prob:
                pick = game.get("away")
                pick_prob = away_prob
            else:
                pick = game.get("home")
                pick_prob = home_prob
            call = {
                "id": gid,
                "call_id": gid,
                "date": game.get("date"),
                "away": game.get("away"),
                "home": game.get("home"),
                "pick": pick,
                "pick_prob": pick_prob,
                "away_prob": away_prob,
                "home_prob": home_prob,
                "kickoff": game.get("start_time_utc"),
                "snapshot_at": now_iso,
                "first_pick": pick,
                "first_pick_prob": pick_prob,
                "first_snapshot_at": now_iso,
                "revision_count": 0,
                "freeze_rule": FREEZE_RULE,
                "status": "open",
                "closing_prob": None,
                "result": None,
                "final_score": None,
                "graded_at": None,
            }
            existing.append(call)
            existing_ids.add(gid)
            created += 1

    if not is_admin_mode:
        refresh_open_public_calls(games, existing, now)

    return created


def refresh_open_public_calls(
    games: list[dict[str, Any]],
    public_calls: list[dict[str, Any]],
    now_utc: Any,
) -> int:
    """Re-freeze open public calls at the latest pre-game probabilities.

    Implements the freeze rule: a call freezes at the last pipeline run before
    faceoff. Open calls are refreshed while the game is still pre-game and
    kickoff is in the future; once the puck drops the last pre-game values (or
    for a game missing from the feed, the previous values) stand. Graded calls
    and admin ledger rows are never modified.

    First-sight lineage is preserved in ``first_pick`` / ``first_pick_prob`` /
    ``first_snapshot_at``; ``snapshot_at`` is the time of the latest pre-game
    snapshot and ``revision_count`` counts pre-game runs that changed the pick
    or its probability. Legacy calls without ``freeze_rule`` are backfilled
    from their stored values on their first pre-game run under the new rule.

    Returns the number of calls refreshed.
    """
    now = _normalize_now(now_utc)
    now_iso = now.isoformat()
    games_by_id = {
        g.get("id"): g for g in (games or []) if isinstance(g, dict) and g.get("id") is not None
    }
    refreshed = 0
    for call in public_calls or []:
        if not isinstance(call, dict):
            continue
        if _is_admin_call(call):
            continue
        if _is_graded(call) or call.get("status") not in (None, "open"):
            continue
        gid = _call_id(call)
        game = games_by_id.get(gid)
        if not game:
            continue
        state = str(game.get("game_state") or "").upper()
        if state not in _PREGAME_STATES:
            continue
        start_dt = _parse_start(game.get("start_time_utc")) or _parse_start(call.get("kickoff"))
        if start_dt is None or start_dt <= now:
            continue
        away_prob = _to_prob(game.get("away_prob"))
        home_prob = _to_prob(game.get("home_prob"))
        if away_prob is None or home_prob is None:
            continue
        if away_prob >= home_prob:
            pick, pick_prob = game.get("away"), away_prob
        else:
            pick, pick_prob = game.get("home"), home_prob

        if call.get("freeze_rule") != FREEZE_RULE:
            call.setdefault("first_pick", call.get("pick"))
            call.setdefault("first_pick_prob", call.get("pick_prob"))
            call.setdefault("first_snapshot_at", call.get("snapshot_at"))
            call.setdefault("revision_count", 0)
            call["freeze_rule"] = FREEZE_RULE

        old_pick = call.get("pick")
        old_prob = _to_prob(call.get("pick_prob"))
        changed = (
            pick != old_pick
            or old_prob is None
            or abs(pick_prob - old_prob) > 1e-9
        )
        call["pick"] = pick
        call["pick_prob"] = pick_prob
        call["away_prob"] = away_prob
        call["home_prob"] = home_prob
        call["snapshot_at"] = now_iso
        if changed:
            try:
                prior = int(call.get("revision_count") or 0)
            except (TypeError, ValueError):
                prior = 0
            call["revision_count"] = prior + 1
        refreshed += 1
    return refreshed


def update_closing(
    games: list[dict[str, Any]],
    existing_public: list[dict[str, Any]],
    existing_admin: list[dict[str, Any]],
    now_utc: Any,
) -> int:
    """Refresh closing probs/prices for open, pre-start calls."""
    now = _normalize_now(now_utc)
    now_iso = now.isoformat()
    games_by_id = {g.get("id"): g for g in (games or []) if g.get("id") is not None}

    updated = 0

    # public
    for call in existing_public or []:
        if _is_graded(call):
            continue
        if call.get("status") not in (None, "open"):
            continue
        gid = _call_id(call)
        game = games_by_id.get(gid)
        if not game:
            continue
        start_dt = _parse_start(game.get("start_time_utc")) or _parse_start(call.get("kickoff"))
        if start_dt is None or start_dt <= now:
            continue
        state = str(game.get("game_state", "")).upper()
        if state not in ("FUT", "PRE"):
            continue

        pick = call.get("pick")
        away = game.get("away")
        home = game.get("home")
        if pick == away:
            closing = _to_prob(game.get("away_prob"))
        elif pick == home:
            closing = _to_prob(game.get("home_prob"))
        else:
            closing = None
        if closing is None:
            continue
        call["closing_prob"] = closing
        call["closing_at"] = now_iso
        updated += 1

    # admin
    for call in existing_admin or []:
        if _is_graded(call):
            continue
        if call.get("status") not in (None, "open"):
            continue
        gid = _call_id(call)
        game = games_by_id.get(gid)
        if not game:
            continue
        start_dt = _parse_start(game.get("start_time_utc")) or _parse_start(call.get("kickoff"))
        if start_dt is None or start_dt <= now:
            continue
        state = str(game.get("game_state", "")).upper()
        if state not in ("FUT", "PRE"):
            continue

        side = call.get("side")
        if side == "away":
            price = game.get("away_odds")
        elif side == "home":
            price = game.get("home_odds")
        else:
            price = None
        if price is None:
            # fall back to edge odds if available
            edge = game.get("away_edge") if side == "away" else game.get("home_edge")
            if isinstance(edge, dict):
                price = edge.get("odds")
        if price is None:
            continue
        try:
            call["closing_price"] = round(float(price), 3) if not isinstance(price, int) else price
        except (TypeError, ValueError):
            call["closing_price"] = price
        call["closing_at"] = now_iso
        updated += 1

    return updated


def _grade_one_public(call: dict[str, Any], away_score: Any, home_score: Any, now_iso: str) -> bool:
    try:
        a = int(float(away_score))
        h = int(float(home_score))
    except (TypeError, ValueError):
        return False
    pick = call.get("pick")
    away = call.get("away")
    home = call.get("home")
    if pick == away:
        win = a > h
    elif pick == home:
        win = h > a
    else:
        # fallback: pick side unknown; infer from pick_prob? default home
        win = h > a
    call["result"] = "win" if win else "loss"
    call["final_score"] = f"{a}-{h}"
    call["graded_at"] = now_iso
    call["status"] = "graded"
    return True


def _grade_one_admin(call: dict[str, Any], away_score: Any, home_score: Any, now_iso: str) -> bool:
    try:
        a = int(float(away_score))
        h = int(float(home_score))
    except (TypeError, ValueError):
        return False
    side = call.get("side")
    if side == "away":
        win = a > h
    elif side == "home":
        win = h > a
    else:
        win = False
    call["result"] = "win" if win else "loss"
    call["final_score"] = f"{a}-{h}"
    call["graded_at"] = now_iso
    call["status"] = "graded"
    price = call.get("price")
    try:
        p = float(price) if price is not None else 0.0
    except (TypeError, ValueError):
        p = 0.0
    if win:
        call["profit"] = round(p - 1.0, 4) if p else 0.0
    else:
        call["profit"] = -1.0
    return True


def grade_calls(
    games: list[dict[str, Any]],
    public_calls: list[dict[str, Any]],
    admin_calls: list[dict[str, Any]],
    now_utc: Any,
    fetch_scores: Optional[Callable[[str], dict[str, Any]]] = None,
) -> int:
    """Grade final games. Returns number of calls graded."""
    now = _normalize_now(now_utc)
    now_iso = now.isoformat()
    today_str = now.date().isoformat()

    games_by_id = {g.get("id"): g for g in (games or []) if g.get("id") is not None}

    # fetch_scores cache by date
    fetch_cache: dict[str, dict[str, Any]] = {}

    def _get_scores_for_missing(call: dict[str, Any]) -> tuple[Any, Any, str] | None:
        # returns (away_score, home_score, state) if available
        date_str = str(call.get("date") or "")
        if not date_str or date_str >= today_str:
            return None
        if fetch_scores is None:
            return None
        if date_str not in fetch_cache:
            try:
                fetch_cache[date_str] = fetch_scores(date_str) or {}
            except Exception:
                fetch_cache[date_str] = {}
        info = (fetch_cache[date_str] or {}).get(_call_id(call))
        if not isinstance(info, dict):
            return None
        state = str(info.get("state", "")).upper()
        a = info.get("away_score")
        h = info.get("home_score")
        if a is None or h is None:
            return None
        if state not in ("FINAL", "OFF"):
            return None
        return a, h, state

    graded_count = 0

    # public
    for call in public_calls or []:
        if _is_graded(call):
            continue
        gid = _call_id(call)
        game = games_by_id.get(gid)
        away_score = None
        home_score = None
        state = None
        if game is not None:
            state = str(game.get("game_state", "")).upper()
            away_score = game.get("away_score")
            home_score = game.get("home_score")
        else:
            res = _get_scores_for_missing(call)
            if res is not None:
                away_score, home_score, state = res
        if state not in ("FINAL", "OFF"):
            continue
        if away_score is None or home_score is None:
            continue
        if _grade_one_public(call, away_score, home_score, now_iso):
            graded_count += 1

    # admin
    for call in admin_calls or []:
        if _is_graded(call):
            continue
        gid = _call_id(call)
        game = games_by_id.get(gid)
        away_score = None
        home_score = None
        state = None
        if game is not None:
            state = str(game.get("game_state", "")).upper()
            away_score = game.get("away_score")
            home_score = game.get("home_score")
        else:
            res = _get_scores_for_missing(call)
            if res is not None:
                away_score, home_score, state = res
        if state not in ("FINAL", "OFF"):
            continue
        if away_score is None or home_score is None:
            continue
        if _grade_one_admin(call, away_score, home_score, now_iso):
            graded_count += 1

    return graded_count


def _is_graded_call(call: dict[str, Any]) -> bool:
    return call.get("result") in ("win", "loss")


def summarize(public_calls: list[dict[str, Any]]) -> dict[str, Any]:
    calls = list(public_calls or [])
    graded = sorted(
        [c for c in calls if _is_graded_call(c)],
        key=lambda c: str(c.get("graded_at") or c.get("kickoff") or ""),
    )
    open_calls = [c for c in calls if not _is_graded_call(c)]
    wins = sum(1 for c in graded if c.get("result") == "win")
    losses = sum(1 for c in graded if c.get("result") == "loss")
    total_graded = len(graded)
    win_rate = (wins / total_graded) if total_graded else 0.0

    brier_vals = []
    for c in graded:
        pp = c.get("pick_prob")
        try:
            p = float(pp)
        except (TypeError, ValueError):
            continue
        outcome = 1.0 if c.get("result") == "win" else 0.0
        brier_vals.append((p - outcome) ** 2)
    brier = (sum(brier_vals) / len(brier_vals)) if brier_vals else 0.0

    # current streak from list order (most recent graded at end)
    streak_type = None
    streak_n = 0
    for c in graded:
        r = c.get("result")
        t = "W" if r == "win" else "L"
        if streak_type == t:
            streak_n += 1
        else:
            streak_type = t
            streak_n = 1
    if streak_type is None:
        current_streak = {"type": "W", "n": 0}
    else:
        current_streak = {"type": streak_type, "n": streak_n}

    buckets = {"50-55": [], "55-60": [], "60-65": [], "65+": []}
    for c in graded:
        try:
            p = float(c.get("pick_prob")) * 100.0
        except (TypeError, ValueError):
            continue
        if p < 55:
            key = "50-55"
        elif p < 60:
            key = "55-60"
        elif p < 65:
            key = "60-65"
        else:
            key = "65+"
        buckets[key].append(c)

    by_confidence = {}
    for key, items in buckets.items():
        w = sum(1 for c in items if c.get("result") == "win")
        g = len(items)
        by_confidence[key] = {
            "calls": g,
            "n": g,
            "wins": w,
            "losses": g - w,
            "win_rate": (w / g) if g else 0.0,
        }

    ordered = sorted(calls, key=lambda c: (str(c.get("kickoff") or c.get("date") or ""), str(c.get("call_id") or "")))
    recent = [dict(c) for c in ordered[-12:]]

    return {
        "calls": len(calls),
        "graded": total_graded,
        "open": len(open_calls),
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "brier": brier,
        "current_streak": current_streak,
        "by_confidence": by_confidence,
        "recent": recent,
    }


def summarize_admin(admin_calls: list[dict[str, Any]]) -> dict[str, Any]:
    calls = list(admin_calls or [])
    graded = sorted(
        [c for c in calls if _is_graded_call(c)],
        key=lambda c: str(c.get("graded_at") or c.get("kickoff") or ""),
    )
    open_calls = [c for c in calls if not _is_graded_call(c)]
    wins = sum(1 for c in graded if c.get("result") == "win")
    losses = sum(1 for c in graded if c.get("result") == "loss")
    total_graded = len(graded)
    win_rate = (wins / total_graded) if total_graded else 0.0
    profit = 0.0
    for c in graded:
        try:
            profit += float(c.get("profit") or 0.0)
        except (TypeError, ValueError):
            continue
    roi = (profit / total_graded) if total_graded else 0.0
    clv_vals: list[float] = []
    for c in graded:
        try:
            price = float(c.get("price"))
            closing = float(c.get("closing_price"))
        except (TypeError, ValueError):
            continue
        if price > 1.0 and closing > 1.0:
            clv_vals.append((price - closing) / closing)
    clv = {
        "n": len(clv_vals),
        "mean_pct": round(sum(clv_vals) / len(clv_vals) * 100.0, 2) if clv_vals else 0.0,
        "beat_pct": round(sum(1 for v in clv_vals if v > 0) / len(clv_vals) * 100.0, 2) if clv_vals else 0.0,
    }
    ordered = sorted(calls, key=lambda c: (str(c.get("kickoff") or c.get("date") or ""), str(c.get("call_id") or "")))
    recent = [dict(c) for c in ordered[-12:]]
    corrections = []
    for c in ordered:
        fix = c.get("price_correction")
        if isinstance(fix, dict) and fix.get("from") is not None:
            corrections.append({
                "id": c.get("id") or c.get("call_id"),
                "date": c.get("date"),
                "team": c.get("team"),
                "from": fix.get("from"),
                "to": c.get("price"),
                "reason": fix.get("reason") or "",
            })
    try:
        from src.call_policy import GATE_POLICY, summarize_policies

        policy_shadow = summarize_policies(calls).get("policies", {})
        gate_policy = GATE_POLICY
    except Exception:
        policy_shadow = {}
        gate_policy = {}
    return {
        "calls": len(calls),
        "graded": total_graded,
        "open": len(open_calls),
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "roi": roi,
        "profit": profit,
        "clv": clv,
        "recent": recent,
        "corrections": corrections,
        "policy_shadow": policy_shadow,
        "favorite_gate_policy": gate_policy,
        "archive": ARCHIVED_SUMMARY,
        "execution_note": EXECUTION_NOTE,
    }


def _merge_remote_ledger(
    local: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool, int]:
    """Merge the canonical KV ledger into the local copy.

    Returns ``(calls, remote_ok, remote_count)``. ``remote_ok`` is False when
    sync is unconfigured or the read failed; the caller must not push then, or
    a transient read error would replace the canonical history with a partial
    local list.
    """
    try:
        from src.ledger_store import fetch_remote_calls_ex, merge_calls

        ok, remote = fetch_remote_calls_ex()
        if not ok:
            return local, False, 0
        remote_count = len(remote or [])
        if not remote:
            return local, True, 0
        return merge_calls(remote, local), True, remote_count
    except Exception as exc:  # pragma: no cover - best-effort guard
        print(f"Warning: remote ledger merge skipped: {exc}")
        return local, False, 0


def _push_remote_ledger(calls: list[dict[str, Any]], remote_count: int = 0) -> None:
    """Persist the merged ledger to KV so every workflow shares one copy."""
    if len(calls) < remote_count:
        print(
            f"Warning: remote ledger has {remote_count} calls but merged has {len(calls)}; "
            "skipping push to avoid a silent reset"
        )
        return
    try:
        from src.ledger_store import push_remote_calls

        result = push_remote_calls(calls)
        if result.get("saved"):
            print(f"Admin ledger -> synced {len(calls)} calls to KV")
    except Exception as exc:  # pragma: no cover - best-effort guard
        print(f"Warning: remote ledger sync skipped: {exc}")


def _drop_non_executable_opens(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop open admin calls priced at a book the operator cannot bet.

    Graded calls stay for history; only ungraded, non-allocated-book calls are
    removed. This also cleans a stale ``data/`` cache that predates the
    allowed-book policy.
    """
    allowed = set(_allowed_books())
    kept: list[dict[str, Any]] = []
    for call in calls or []:
        if _is_admin_call(call) and not _is_graded(call):
            book = str(call.get("bookmaker") or "").strip().lower().replace(" ", "")
            if book and book not in allowed:
                continue
        kept.append(call)
    return kept


def _drop_archived_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only calls from the live ledger epoch onward.

    Calls dated before :data:`LEDGER_EPOCH_DATE` belong to the frozen
    non-executable archive. Filtering on date (not id, which is the NHL game
    id) makes the split deterministic and cache-proof.
    """
    kept: list[dict[str, Any]] = []
    for call in calls or []:
        date = str(call.get("date") or "")
        if _is_admin_call(call) and date and date < LEDGER_EPOCH_DATE:
            continue
        kept.append(call)
    return kept


def update_calls_ledger(
    docs_dir: str,
    games: list[dict[str, Any]],
    now_utc: Any,
    fetch_scores: Optional[Callable[[str], dict[str, Any]]] = None,
    private_dir: str | None = None,
) -> dict[str, Any]:
    now = _normalize_now(now_utc)
    history_path = os.path.join(docs_dir, "calls_history.json")
    private_dir = private_dir or docs_dir
    os.makedirs(private_dir, exist_ok=True)
    ledger_path = os.path.join(private_dir, "calls_ledger.json")
    scoreboard_path = os.path.join(docs_dir, "calls_scoreboard.json")

    public_calls = load_calls(history_path)
    admin_calls = load_calls(ledger_path)
    admin_calls, remote_ok, remote_count = _merge_remote_ledger(admin_calls)
    admin_calls = _drop_non_executable_opens(admin_calls)
    admin_calls = _drop_archived_calls(admin_calls)

    snapshot_calls(games, public_calls, now, admin=False)
    snapshot_calls(games, admin_calls, now, admin=True)

    update_closing(games, public_calls, admin_calls, now)
    grade_calls(games, public_calls, admin_calls, now, fetch_scores=fetch_scores)

    save_calls(history_path, public_calls)
    save_calls(ledger_path, admin_calls)
    if remote_ok:
        _push_remote_ledger(admin_calls, remote_count)

    summary = summarize(public_calls)
    admin_summary = summarize_admin(admin_calls)
    # Public file: no admin odds/ROI. The admin summary goes to
    # calls_ledger.json and data.json.calls_admin (stripped by the worker).
    _atomic_write(scoreboard_path, summary)

    return {"summary": summary, "admin_summary": admin_summary, "recent": summary.get("recent", [])}
