#!/usr/bin/env python3
"""Shadow-evaluate admin call-selection policies on the graded ledger.

The shipped ledger takes the larger model-vs-market edge. This script replays
that policy against market-anchored alternatives (model favorites only, blended
probability, market-weighted blend) so we can judge a change on closing-line
value and ROI before touching production.

Output stays under ``data/backtest/`` (gitignored) because it contains
odds-derived performance; it must never be published in ``docs/``.

Usage:
    python scripts/call_policy_shadow.py
    python scripts/call_policy_shadow.py --source kv --format json
    python scripts/call_policy_shadow.py --input data/calls_ledger.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.call_policy import (  # noqa: E402
    DEFAULT_BLEND_WEIGHT,
    DEFAULT_MARKET_WEIGHT,
    DEFAULT_MIN_EDGE_PCT,
    evaluate_gate,
    summarize_candidates,
    summarize_policies,
)

DEFAULT_INPUT = "data/calls_ledger.json"
DEFAULT_OUT = "data/backtest/call_policy_shadow.json"

LABELS = {
    "current": "Current max-edge",
    "favorite_only": "Model favorites only",
    "blend_50": "50/50 blend",
    "blend_25": "25/75 market-weighted",
    "favorite_blend_50": "Favorites + 50/50 blend",
    "max_edge": "Max-edge (production)",
    "max_edge_late": "Max-edge @ T-3h",
    "favorite_late": "Favorites @ T-3h",
}


def _load_file(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = data.get("calls") or []
    return [c for c in data if isinstance(c, dict)] if isinstance(data, list) else []


def _load_kv() -> list[dict] | None:
    from src.ledger_store import fetch_remote_calls_ex

    ok, calls = fetch_remote_calls_ex()
    if not ok:
        return None
    return calls or []


def _print_table(report: dict) -> None:
    print(
        f"Policy                 n   Record   Win%    Profit     ROI     CLV%   Beat%"
    )
    print("-" * 76)
    for name, s in report.get("policies", {}).items():
        roi = f"{s['roi'] * 100:+.1f}%"
        clv = f"{s['clv_mean_pct']:+.2f}" if s["clv_n"] else "—"
        beat = f"{s['clv_beat_pct']:.1f}%" if s["clv_n"] else "—"
        print(
            f"{LABELS.get(name, name):<22} {s['n']:>3}  "
            f"{s['wins']:>2}-{s['losses']:<2}   {s['win_rate'] * 100:>5.1f}%  "
            f"{s['profit']:>+7.2f}u {roi:>7}  {clv:>6}  {beat:>6}"
        )
    gate = report.get("gate")
    if gate:
        print(
            f"\nFavorite gate (pre-registered, off): {gate['status'].upper()} "
            f"— {gate['games']}/{gate['policy']['min_graded_games']} graded games"
            f"{', ' + str(gate['remaining_games']) + ' to go' if gate['remaining_games'] else ''}"
        )
        for c in gate.get("checks") or []:
            print(f"  [{'x' if c['ok'] else ' '}] {c['label']} ({c['detail']})")
    cal = report.get("calibration") or []
    if cal:
        print("\nCalibration (model probability -> actual):")
        for b in cal:
            print(
                f"  {b['bucket']:<7} n={b['n']:<3} "
                f"{b['predicted_pct']:>5.1f}% -> {b['actual_pct']:>5.1f}%"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Shadow-evaluate admin call policies.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--source", choices=("file", "kv", "bundle"), default="file")
    parser.add_argument("--candidates", default=None, help="candidate JSON (both sides) for gate replay")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--blend-weight", type=float, default=DEFAULT_BLEND_WEIGHT)
    parser.add_argument("--market-weight", type=float, default=DEFAULT_MARKET_WEIGHT)
    parser.add_argument("--min-edge-pct", type=float, default=DEFAULT_MIN_EDGE_PCT)
    parser.add_argument("--format", choices=("table", "json"), default="table")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress the table/JSON output (still writes --out); safe for cron logs",
    )
    args = parser.parse_args()

    candidates = None
    if args.source == "bundle":
        from src.admin_payload import fetch_admin_payload

        bundle = fetch_admin_payload()
        calls = _load_kv()
        if bundle is None or calls is None:
            print(
                "Error: no bundle/ledger from KV (missing HP_ADMIN_PUBLISH_TOKEN or sync disabled).",
                file=sys.stderr,
            )
            return 1
        candidates = bundle.get("candidates") or []
    elif args.source == "kv":
        calls = _load_kv()
        if calls is None:
            print(
                "Error: no ledger from KV (missing HP_ADMIN_PUBLISH_TOKEN or sync disabled).",
                file=sys.stderr,
            )
            return 1
    else:
        try:
            calls = _load_file(args.input)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Error: cannot read {args.input}: {exc}", file=sys.stderr)
            return 1

    if args.candidates:
        try:
            candidates = _load_file(args.candidates)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Error: cannot read {args.candidates}: {exc}", file=sys.stderr)
            return 1

    if candidates is not None:
        report = summarize_candidates(
            candidates,
            calls,
            blend_weight=args.blend_weight,
            min_edge_pct=args.min_edge_pct,
            market_weight=args.market_weight,
        )
        report["mode"] = "candidates"
        report["gate"] = evaluate_gate(report)
    else:
        report = summarize_policies(
            calls,
            blend_weight=args.blend_weight,
            min_edge_pct=args.min_edge_pct,
            market_weight=args.market_weight,
        )
        report["mode"] = "calls"

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp, out_path)

    if args.quiet:
        if args.out:
            gate = report.get("gate") or {}
            gate_txt = ""
            if gate:
                gate_txt = (
                    f" | gate {gate.get('status')} "
                    f"{gate.get('games', 0)}/{gate.get('policy', {}).get('min_graded_games', '?')} games"
                )
            print(
                f"Policy shadow updated: {report.get('candidates') or report['policies'].get('current', {}).get('n', 0)} candidates/sides "
                f"-> {args.out}{gate_txt}"
            )
    elif args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        _print_table(report)
        if args.out:
            print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
