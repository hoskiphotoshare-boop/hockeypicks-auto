"""Read the private admin payload from the Worker (bearer token required).

Infer and live-loop runs check out only the repo, so they have no
``data/full_data.json`` and ``docs/data.json`` is sanitized (no odds, line
markets, or usage counters). Without the previous payload they would republish
a stripped slate and wipe the line prices that the full run just fetched.

This module fetches the canonical engine payload from KV:

    GET /api/admin/payload   (Authorization: Bearer <publish token>)

Everything is best-effort: a missing token or network/HTTP error returns None so
the caller falls back to the on-disk payload and never fails a run.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_URL = "https://hockeypicks-ai.pages.dev/api/admin/payload"


def payload_url() -> str:
    explicit = (os.environ.get("HP_ADMIN_PAYLOAD_URL") or "").strip()
    if explicit:
        return explicit
    publish = (os.environ.get("HP_ADMIN_PUBLISH_URL") or "").strip()
    if publish.endswith("/publish"):
        return publish[: -len("/publish")] + "/payload"
    return DEFAULT_URL


def payload_token() -> str:
    return (os.environ.get("HP_ADMIN_PUBLISH_TOKEN") or "").strip()


def fetch_admin_payload(timeout: int = 20) -> dict[str, Any] | None:
    """Return the previous full payload (data dict), or None when unavailable."""
    token = payload_token()
    if not token:
        return None
    try:
        req = urllib.request.Request(
            payload_url(),
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "User-Agent": "hockeypicks-admin-payload",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw) if raw else {}
        data = parsed.get("data") if isinstance(parsed, dict) else None
        return data if isinstance(data, dict) else None
    except urllib.error.HTTPError as exc:
        print(f"Warning: admin payload fetch failed: HTTP {exc.code}")
        return None
    except Exception as exc:  # pragma: no cover - network guard
        print(f"Warning: admin payload fetch failed: {exc}")
        return None
