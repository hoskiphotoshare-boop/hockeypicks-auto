"""Tests for reading the private admin payload from the Worker."""

from __future__ import annotations

import io
import json
import os
import unittest
from unittest import mock
from urllib.error import HTTPError

from src.admin_payload import DEFAULT_URL, fetch_admin_payload, payload_url


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestPayloadUrl(unittest.TestCase):
    def test_default_url(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(payload_url(), DEFAULT_URL)

    def test_explicit_override(self) -> None:
        with mock.patch.dict(os.environ, {"HP_ADMIN_PAYLOAD_URL": "https://x.test/p"}, clear=True):
            self.assertEqual(payload_url(), "https://x.test/p")

    def test_derives_from_publish_url(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"HP_ADMIN_PUBLISH_URL": "https://site.test/api/admin/publish"},
            clear=True,
        ):
            self.assertEqual(payload_url(), "https://site.test/api/admin/payload")


class TestFetchAdminPayload(unittest.TestCase):
    def test_returns_data(self) -> None:
        body = json.dumps({"published_utc": "x", "data": {"games": [{"id": 1}]}}).encode()
        with mock.patch.dict(os.environ, {"HP_ADMIN_PUBLISH_TOKEN": "t"}, clear=True), \
             mock.patch("urllib.request.urlopen", return_value=_Resp(body)):
            data = fetch_admin_payload()
        self.assertEqual(data, {"games": [{"id": 1}]})

    def test_no_token_returns_none(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(fetch_admin_payload())

    def test_http_error_returns_none(self) -> None:
        err = HTTPError("u", 403, "forbidden", {}, None)
        with mock.patch.dict(os.environ, {"HP_ADMIN_PUBLISH_TOKEN": "t"}, clear=True), \
             mock.patch("urllib.request.urlopen", side_effect=err), \
             mock.patch("builtins.print"):
            self.assertIsNone(fetch_admin_payload())

    def test_non_dict_body_returns_none(self) -> None:
        body = json.dumps({"ok": True}).encode()
        with mock.patch.dict(os.environ, {"HP_ADMIN_PUBLISH_TOKEN": "t"}, clear=True), \
             mock.patch("urllib.request.urlopen", return_value=_Resp(body)):
            self.assertIsNone(fetch_admin_payload())


if __name__ == "__main__":
    unittest.main()
