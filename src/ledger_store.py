"""Remote persistence for the private admin call ledger.

The admin odds ledger cannot live in the public repo, and the GitHub Actions
`data` cache is only restored by the full pipeline job -- infer and live-loop
runs would reset it every few minutes. The Worker therefore owns a single
canonical copy in KV behind the publish bearer token:

    GET  /api/admin/calls-ledger  -> {"ok": true, "calls": [...]}
    PUT  /api/admin/calls-ledger  <- JSON array of calls

Everything here is best-effort: a missing token, network failure or HTTP error
must never break a pipeline run or leak the token.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Iterable

DEFAULT_URL = "https://hockeypicks-ai.pages.dev/api/admin/calls-ledger"

_CLOSING_FIELDS = ("closing_price", "closing_at", "closing_prob")


def ledger_url() -> str:
    return (os.environ.get("HP_CALLS_LEDGER_URL") or DEFAULT_URL).strip()


def ledger_token() -> str:
    return (os.environ.get("HP_ADMIN_PUBLISH_TOKEN") or "").strip()


def ledger_sync_enabled() -> bool:
    """Allow local runs and tests to opt out with HP_CALLS_LEDGER_SYNC=0."""
    return (os.environ.get("HP_CALLS_LEDGER_SYNC") or "1").strip() != "0"


def _call_id(call: dict[str, Any]) -> Any:
    cid = call.get("id", call.get("call_id"))
    if cid is not None:
        return cid
    return (
        str(call.get("date") or ""),
        str(call.get("away") or ""),
        str(call.get("home") or ""),
        str(call.get("side") or call.get("pick") or ""),
        str(call.get("market") or "ml"),
    )


def is_graded(call: dict[str, Any]) -> bool:
    return call.get("result") in ("win", "loss") or call.get("graded_at") is not None


def _snapshot_at(call: dict[str, Any]) -> str:
    return str(call.get("snapshot_at") or call.get("kickoff") or "")


def _merge_pair(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """Merge two records for the same call without losing freeze/closing data."""
    base_graded = is_graded(base)
    other_graded = is_graded(other)
    if base_graded != other_graded:
        chosen, fallback = (base, other) if base_graded else (other, base)
    elif base_graded and other_graded:
        chosen, fallback = (
            (base, other)
            if str(base.get("graded_at") or "") >= str(other.get("graded_at") or "")
            else (other, base)
        )
    else:
        # Open calls: keep the earliest pre-lock snapshot, which is the frozen one.
        chosen, fallback = (
            (base, other) if _snapshot_at(base) <= _snapshot_at(other) else (other, base)
        )

    merged = dict(chosen)
    for key, value in fallback.items():
        if merged.get(key) in (None, "", [], {}):
            merged[key] = value

    # Closing data belongs to the freshest observation, even when an older
    # snapshot is the frozen base.
    newest = base if _snapshot_at(base) >= _snapshot_at(other) else other
    for key in _CLOSING_FIELDS:
        if newest.get(key) not in (None, ""):
            merged[key] = newest[key]
    return merged


def merge_calls(
    remote: Iterable[dict[str, Any]] | None,
    local: Iterable[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Union two ledgers by call id, preserving graded results and frozen snapshots."""
    merged: dict[Any, dict[str, Any]] = {}
    for source in (remote or [], local or []):
        if not isinstance(source, Iterable):
            continue
        for call in source:
            if not isinstance(call, dict):
                continue
            key = _call_id(call)
            previous = merged.get(key)
            merged[key] = dict(call) if previous is None else _merge_pair(previous, call)
    return list(merged.values())


def fetch_remote_calls_ex(timeout: int = 15) -> tuple[bool, list[dict[str, Any]] | None]:
    """Fetch the canonical ledger.

    Returns ``(ok, calls)``. ``ok`` is False when the ledger is unconfigured or
    the read failed; callers must not push in that case, or a transient network
    error would overwrite the canonical history with a partial local list.
    """
    token = ledger_token()
    if not token or not ledger_sync_enabled():
        return False, None
    try:
        req = urllib.request.Request(
            ledger_url(),
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "User-Agent": "hockeypicks-calls-ledger",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw) if raw else {}
        calls = parsed.get("calls") if isinstance(parsed, dict) else parsed
        if not isinstance(calls, list):
            return True, []
        return True, calls
    except urllib.error.HTTPError as exc:
        print(f"Warning: calls ledger fetch failed: HTTP {exc.code}")
        return False, None
    except Exception as exc:  # pragma: no cover - network guard
        print(f"Warning: calls ledger fetch failed: {exc}")
        return False, None


def fetch_remote_calls(timeout: int = 15) -> list[dict[str, Any]] | None:
    """Backwards-compatible wrapper returning only the calls (or None)."""
    ok, calls = fetch_remote_calls_ex(timeout=timeout)
    return calls if ok else None


def push_remote_calls(calls: list[dict[str, Any]], timeout: int = 25) -> dict[str, Any]:
    """Persist the merged ledger, best-effort."""
    token = ledger_token()
    if not token or not ledger_sync_enabled():
        return {"saved": False, "reason": "disabled"}
    try:
        payload = json.dumps(calls).encode("utf-8")
        req = urllib.request.Request(
            ledger_url(),
            data=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "User-Agent": "hockeypicks-calls-ledger",
            },
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw) if raw else {}
        return {"saved": True, **(parsed if isinstance(parsed, dict) else {})}
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            body = ""
        print(f"Warning: calls ledger save failed: HTTP {exc.code} {body}")
        return {"saved": False, "error": f"HTTP {exc.code}"}
    except Exception as exc:  # pragma: no cover - network guard
        print(f"Warning: calls ledger save failed: {exc}")
        return {"saved": False, "error": str(exc)}
