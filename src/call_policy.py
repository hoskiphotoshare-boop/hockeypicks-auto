"""Shadow evaluators for admin call-selection policies.

The shipped admin ledger takes the side with the larger model-vs-market edge.
That is a winner's-curse selection: when the model disagrees with the market,
the disagreement is often the model's error. These pure helpers score the
current policy against market-anchored alternatives on already-graded calls,
without changing what the pipeline publishes.

Everything here is descriptive and stdlib-only; no network or model imports.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any, Callable, Iterable

DEFAULT_BLEND_WEIGHT = 0.5
DEFAULT_MARKET_WEIGHT = 0.25
DEFAULT_MIN_EDGE_PCT = 2.0

POLICIES = (
    "current",
    "favorite_only",
    "blend_50",
    "blend_25",
    "favorite_blend_50",
)


def _num(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def implied_prob(price: Any) -> float | None:
    """Market-implied probability from decimal odds (no de-vig)."""
    p = _num(price)
    if p is None or p <= 1.0:
        return None
    return 1.0 / p


def blend_prob(model_prob: Any, price: Any, weight: float = DEFAULT_BLEND_WEIGHT) -> float | None:
    """Weighted mix of the model probability and the market-implied probability."""
    model = _num(model_prob)
    market = implied_prob(price)
    if model is None or market is None:
        return None
    model = min(1.0, max(0.0, model))
    w = min(1.0, max(0.0, _num(weight) if _num(weight) is not None else DEFAULT_BLEND_WEIGHT))
    return w * model + (1.0 - w) * market


def _edge_pct(prob: float | None, price: float | None) -> float | None:
    if prob is None or price is None or price <= 1.0:
        return None
    return (prob * price - 1.0) * 100.0


def evaluate_call(
    call: dict[str, Any],
    *,
    blend_weight: float = DEFAULT_BLEND_WEIGHT,
    min_edge_pct: float = DEFAULT_MIN_EDGE_PCT,
    market_weight: float = DEFAULT_MARKET_WEIGHT,
) -> dict[str, Any]:
    """Per-call policy flags and edge metrics."""
    price = _num(call.get("price"))
    model_prob = _num(call.get("model_prob"))
    implied = implied_prob(price)
    blend = blend_prob(model_prob, price, blend_weight)
    market_blend = blend_prob(model_prob, price, market_weight)
    blend_edge = _edge_pct(blend, price)
    market_edge = _edge_pct(market_blend, price)
    favorite = price is not None and model_prob is not None and model_prob >= 0.5
    return {
        "price": price,
        "model_prob": model_prob,
        "implied_prob": implied,
        "model_edge_pct": _edge_pct(model_prob, price),
        "blend_prob": blend,
        "blend_edge_pct": blend_edge,
        "market_blend_prob": market_blend,
        "market_blend_edge_pct": market_edge,
        "bet_current": price is not None and model_prob is not None,
        "bet_favorite": favorite,
        "bet_blend_50": blend_edge is not None and blend_edge >= min_edge_pct,
        "bet_blend_25": market_edge is not None and market_edge >= min_edge_pct,
        "bet_favorite_blend_50": favorite and blend_edge is not None and blend_edge >= min_edge_pct,
    }


def _profit(call: dict[str, Any]) -> float:
    stored = _num(call.get("profit"))
    if stored is not None:
        return stored
    price = _num(call.get("price"))
    if call.get("result") == "win" and price is not None:
        return price - 1.0
    return -1.0


def _clv_pct(call: dict[str, Any]) -> float | None:
    price = _num(call.get("price"))
    closing = _num(call.get("closing_price"))
    if price is None or closing is None or price <= 1.0 or closing <= 1.0:
        return None
    return (price - closing) / closing * 100.0


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    wins = sum(1 for c in rows if c.get("result") == "win")
    losses = sum(1 for c in rows if c.get("result") == "loss")
    profit = sum(_profit(c) for c in rows)
    clvs = [v for v in (_clv_pct(c) for c in rows) if v is not None]
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "win_rate": round(wins / n, 4) if n else 0.0,
        "profit": round(profit, 4),
        "roi": round(profit / n, 4) if n else 0.0,
        "clv_n": len(clvs),
        "clv_mean_pct": round(sum(clvs) / len(clvs), 4) if clvs else 0.0,
        "clv_beat_pct": round(sum(1 for v in clvs if v > 0) / len(clvs) * 100.0, 4) if clvs else 0.0,
    }


def _calibration(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[str, list[tuple[float, bool]]] = {
        "<45%": [],
        "45-50%": [],
        "50-55%": [],
        "55-60%": [],
        "60%+": [],
    }
    for call in rows:
        p = _num(call.get("model_prob"))
        if p is None:
            continue
        key = (
            "<45%" if p < 0.45
            else "45-50%" if p < 0.50
            else "50-55%" if p < 0.55
            else "55-60%" if p < 0.60
            else "60%+"
        )
        buckets[key].append((p, call.get("result") == "win"))
    out: list[dict[str, Any]] = []
    for key, vals in buckets.items():
        if not vals:
            continue
        out.append({
            "bucket": key,
            "n": len(vals),
            "predicted_pct": round(sum(p for p, _ in vals) / len(vals) * 100.0, 2),
            "actual_pct": round(sum(1 for _, win in vals if win) / len(vals) * 100.0, 2),
        })
    return out


def _final_scores(calls: Iterable[dict[str, Any]] | None) -> dict[Any, tuple[int, int]]:
    scores: dict[Any, tuple[int, int]] = {}
    for call in calls or []:
        if not isinstance(call, dict) or call.get("result") not in ("win", "loss"):
            continue
        gid = call.get("id", call.get("call_id"))
        raw = str(call.get("final_score") or "")
        away, _, home = raw.partition("-")
        try:
            scores[gid] = (int(away), int(home))
        except ValueError:
            continue
    return scores


# Pre-registered favorite-gate rule. The gate stays OFF until the forward
# candidate log satisfies every clause below; thresholds are frozen so the
# decision cannot be re-tuned after seeing results.
GATE_POLICY: dict[str, Any] = {
    "env": "HP_ADMIN_FAVORITE_GATE",
    "enabled": False,
    "min_graded_games": 150,
    "min_favorite_roi_pct": 0.0,
    "min_edge_vs_max_edge_pp": 5.0,
    "min_favorite_clv_pct": -0.5,
    "decide_by": "2027-01-31",
    "note": (
        "Enable the favorite gate only if, on the forward Pinnacle candidate log, "
        "favorite-only ROI is positive, beats max-edge ROI by >=5pp, and favorite "
        "CLV is >= -0.5% after >=150 graded games."
    ),
}


def evaluate_gate(
    candidate_summary: dict[str, Any] | None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score the pre-registered gate rule against a candidate-log summary.

    Returns ``collecting`` until the sample is large enough, then ``pass`` or
    ``fail``. Never enables anything: the caller (a human) flips the env var.
    """
    p = policy or GATE_POLICY
    summary = candidate_summary or {}
    policies = summary.get("policies") or {}
    fav = policies.get("favorite_only") or {}
    max_edge = policies.get("max_edge") or {}
    games = int(summary.get("games") or 0)
    fav_n = int(fav.get("n") or 0)
    fav_roi = float(fav.get("roi") or 0.0) * 100.0
    me_roi = float(max_edge.get("roi") or 0.0) * 100.0
    gap = fav_roi - me_roi
    fav_clv = float(fav.get("clv_mean_pct") or 0.0)
    checks = [
        {
            "id": "sample",
            "label": f">= {p['min_graded_games']} graded games",
            "ok": games >= p["min_graded_games"],
            "detail": f"{games} graded, {fav_n} favorite sides",
        },
        {
            "id": "favorite_roi",
            "label": f"favorite ROI > {p['min_favorite_roi_pct']:.0f}%",
            "ok": fav_n > 0 and fav_roi > p["min_favorite_roi_pct"],
            "detail": f"{fav_roi:+.1f}%",
        },
        {
            "id": "vs_max_edge",
            "label": f">= {p['min_edge_vs_max_edge_pp']:.0f}pp over max-edge",
            "ok": gap >= p["min_edge_vs_max_edge_pp"],
            "detail": f"{gap:+.1f}pp (max-edge {me_roi:+.1f}%)",
        },
        {
            "id": "favorite_clv",
            "label": f"favorite CLV >= {p['min_favorite_clv_pct']:.1f}%",
            "ok": int(fav.get("clv_n") or 0) > 0 and fav_clv >= p["min_favorite_clv_pct"],
            "detail": f"{fav_clv:+.2f}%",
        },
    ]
    ready = games >= p["min_graded_games"]
    if not ready:
        status = "collecting"
    elif all(c["ok"] for c in checks):
        status = "pass"
    else:
        status = "fail"
    return {
        "status": status,
        "ready": ready,
        "games": games,
        "remaining_games": max(0, p["min_graded_games"] - games),
        "checks": checks,
        "policy": p,
    }


def summarize_candidates(
    candidates: Iterable[dict[str, Any]] | None,
    calls: Iterable[dict[str, Any]] | None,
    *,
    blend_weight: float = DEFAULT_BLEND_WEIGHT,
    min_edge_pct: float = DEFAULT_MIN_EDGE_PCT,
    market_weight: float = DEFAULT_MARKET_WEIGHT,
) -> dict[str, Any]:
    """Score policies on both sides of graded games (the gate counterfactual)."""
    scores: dict[Any, tuple[int, int]] = {}
    for c in candidates or []:
        if not isinstance(c, dict):
            continue
        raw = str(c.get("final_score") or "")
        away, _, home = raw.partition("-")
        try:
            scores[c.get("id")] = (int(away), int(home))
        except ValueError:
            continue
    scores.update(_final_scores(calls))
    rows: list[dict[str, Any]] = []
    for c in candidates or []:
        if not isinstance(c, dict):
            continue
        gid = c.get("id")
        if gid not in scores:
            continue
        away, home = scores[gid]
        side = c.get("side")
        price = _num(c.get("price"))
        model_prob = _num(c.get("model_prob"))
        if side not in ("away", "home") or price is None or model_prob is None or price <= 1.0:
            continue
        win = (side == "away" and away > home) or (side == "home" and home > away)
        rows.append({
            "id": gid,
            "side": side,
            "team": c.get("team"),
            "price": price,
            "model_prob": model_prob,
            "closing_price": _num(c.get("closing_price")),
            "late_price": _num(c.get("late_price")),
            "result": "win" if win else "loss",
            "profit": round(price - 1.0, 4) if win else -1.0,
        })

    by_game: dict[Any, list[dict[str, Any]]] = {}
    for r in rows:
        by_game.setdefault(r["id"], []).append(r)
    max_edge: list[dict[str, Any]] = []
    for sides in by_game.values():
        best = max(
            sides,
            key=lambda r: ((r["model_prob"] * r["price"] - 1.0), r["model_prob"]),
        )
        edge_pct = (best["model_prob"] * best["price"] - 1.0) * 100.0
        if best["price"] > 15.0 or edge_pct > 50.0:
            continue
        if edge_pct >= min_edge_pct:
            max_edge.append(best)

    evaluated = [
        (r, evaluate_call(
            r,
            blend_weight=blend_weight,
            min_edge_pct=min_edge_pct,
            market_weight=market_weight,
        ))
        for r in rows
    ]
    selectors: dict[str, Callable[[dict[str, Any]], bool]] = {
        "favorite_only": lambda e: e["bet_favorite"],
        "blend_50": lambda e: e["bet_blend_50"],
        "blend_25": lambda e: e["bet_blend_25"],
        "favorite_blend_50": lambda e: e["bet_favorite_blend_50"],
    }
    policies = {"max_edge": _stats(max_edge)}

    def _late_row(row: dict[str, Any]) -> dict[str, Any] | None:
        late = row.get("late_price")
        if late is None or late <= 1.0:
            return None
        return {
            **row,
            "price": late,
            "profit": round(late - 1.0, 4) if row["result"] == "win" else -1.0,
        }

    policies["max_edge_late"] = _stats(
        [r for r in (_late_row(row) for row in max_edge) if r is not None]
    )
    policies["favorite_late"] = _stats(
        [r for r in (_late_row(row) for row in rows if row["model_prob"] >= 0.5) if r is not None]
    )
    for name, fn in selectors.items():
        policies[name] = _stats([r for r, e in evaluated if fn(e)])
    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "params": {
            "blend_weight": blend_weight,
            "market_weight": market_weight,
            "min_edge_pct": min_edge_pct,
        },
        "candidates": len(rows),
        "games": len(by_game),
        "policies": policies,
        "calibration": _calibration(rows),
    }


def summarize_policies(
    calls: Iterable[dict[str, Any]] | None,
    *,
    blend_weight: float = DEFAULT_BLEND_WEIGHT,
    min_edge_pct: float = DEFAULT_MIN_EDGE_PCT,
    market_weight: float = DEFAULT_MARKET_WEIGHT,
) -> dict[str, Any]:
    """Score each selection policy on graded calls with a usable price/prob."""
    rows: list[dict[str, Any]] = []
    evaluated: list[dict[str, Any]] = []
    for call in calls or []:
        if not isinstance(call, dict):
            continue
        if call.get("result") not in ("win", "loss"):
            continue
        metrics = evaluate_call(
            call,
            blend_weight=blend_weight,
            min_edge_pct=min_edge_pct,
            market_weight=market_weight,
        )
        if not metrics["bet_current"]:
            continue
        rows.append(call)
        evaluated.append(metrics)

    selectors: dict[str, Callable[[dict[str, Any]], bool]] = {
        "current": lambda e: e["bet_current"],
        "favorite_only": lambda e: e["bet_favorite"],
        "blend_50": lambda e: e["bet_blend_50"],
        "blend_25": lambda e: e["bet_blend_25"],
        "favorite_blend_50": lambda e: e["bet_favorite_blend_50"],
    }
    policies: dict[str, Any] = {}
    for name, fn in selectors.items():
        policies[name] = _stats(
            [call for call, metrics in zip(rows, evaluated) if fn(metrics)]
        )
    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "params": {
            "blend_weight": blend_weight,
            "market_weight": market_weight,
            "min_edge_pct": min_edge_pct,
        },
        "policies": policies,
        "calibration": _calibration(rows),
    }
