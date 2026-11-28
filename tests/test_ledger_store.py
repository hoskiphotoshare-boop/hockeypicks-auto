"""Tests for the KV-backed admin ledger merge/sync helpers."""

from __future__ import annotations

import unittest

from src.ledger_store import _merge_pair, merge_calls


def _call(**kwargs):
    base = {
        "date": "2026-11-28",
        "away": "TBL",
        "home": "FLA",
        "side": "home",
        "market": "ml",
        "snapshot_at": "2026-11-28T17:00:00+00:00",
    }
    base.update(kwargs)
    return base


class TestMergeCalls(unittest.TestCase):
    def test_open_union_keeps_both(self):
        a = _call(side="home")
        b = _call(side="away")
        merged = merge_calls([a], [b])
        self.assertEqual(len(merged), 2)

    def test_graded_never_reverts_to_open(self):
        frozen = _call(status="open", result=None)
        graded = _call(
            status="graded",
            result="win",
            graded_at="2026-11-29T03:00:00+00:00",
            profit=0.9,
        )
        merged = merge_calls([graded], [frozen])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["result"], "win")
        self.assertEqual(merged[0]["profit"], 0.9)

    def test_newest_graded_wins(self):
        older = _call(result="win", graded_at="2026-11-29T01:00:00+00:00")
        newer = _call(result="loss", graded_at="2026-11-29T05:00:00+00:00")
        merged = merge_calls([older], [newer])
        self.assertEqual(merged[0]["result"], "loss")

    def test_earliest_snapshot_is_frozen_base(self):
        early = _call(snapshot_at="2026-11-28T17:00:00+00:00", price=2.0)
        late = _call(snapshot_at="2026-11-28T23:00:00+00:00", price=1.8)
        merged = merge_calls([early], [late])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["price"], 2.0)

    def test_closing_data_taken_from_newest(self):
        early = _call(snapshot_at="2026-11-28T17:00:00+00:00", price=2.0)
        late = _call(
            snapshot_at="2026-11-28T23:00:00+00:00",
            price=1.8,
            closing_price=1.75,
            closing_at="2026-11-28T23:00:00+00:00",
        )
        merged = merge_calls([early], [late])
        self.assertEqual(merged[0]["price"], 2.0)
        self.assertEqual(merged[0]["closing_price"], 1.75)

    def test_missing_fields_backfilled_from_fallback(self):
        early = _call(snapshot_at="2026-11-28T17:00:00+00:00", price=2.0, edge=None)
        late = _call(snapshot_at="2026-11-28T23:00:00+00:00", price=1.8, edge=0.04)
        merged = merge_calls([early], [late])
        self.assertEqual(merged[0]["edge"], 0.04)

    def test_empty_and_none_inputs(self):
        self.assertEqual(merge_calls(None, None), [])
        self.assertEqual(len(merge_calls([], [_call()])), 1)


class TestMergePair(unittest.TestCase):
    def test_identical_ids_dedupe(self):
        a = _call()
        b = dict(a)
        self.assertEqual(len(merge_calls([a], [b])), 1)

    def test_merge_pair_preserves_scores(self):
        open_call = _call(result=None)
        graded = _call(result="win", graded_at="2026-11-29T03:00:00+00:00", away_score=3, home_score=2)
        out = _merge_pair(graded, open_call)
        self.assertEqual(out["result"], "win")
        self.assertEqual(out["away_score"], 3)


if __name__ == "__main__":
    unittest.main()
