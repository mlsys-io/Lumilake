"""Unit tests for lumid_data_client blob and catalog methods.

Tests mock the HTTP layer; the reuse test opens a local socket.
"""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import lumilake_server.utils.http_client as http_client
import lumilake_server.utils.lumid_data_client as m
from lumilake_server.utils.lumid_data_client import (
    BlobNotFound,
    _validate_sql_identifier,
    acatalog_column_exists,
    alist_blob_keys,
    get_blob,
    list_blobs,
    put_blob,
)
from tests.support.lumid_envs import set_lumid_env

pytestmark = pytest.mark.usefixtures("lumid_envs")


def _make_sync_response(
    status_code: int, content: bytes = b"", headers: dict | None = None
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content
    resp.headers = headers or {}
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = RuntimeError(f"HTTP {status_code}")
    return resp


def _session():
    m = MagicMock()  # put_blob calls session.request("PUT", ...): alias put onto it
    m.put = m.request
    return patch.object(http_client, "_SESSION", m)


class TestPutBlob:
    def test_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        resp = _make_sync_response(200)
        with _session() as mock_req:
            mock_req.put.return_value = resp
            put_blob("archive/job1/record.json", b'{"ok":1}', "application/json")
        mock_req.put.assert_called_once()
        call_kwargs = mock_req.put.call_args
        assert "http://lumid-data/blobs/archive/job1/record.json" in call_kwargs.args

    def test_413_raises_runtime_error_naming_quota(self) -> None:
        resp = _make_sync_response(413)
        resp.raise_for_status = MagicMock()
        with _session() as mock_req:
            mock_req.put.return_value = resp
            with pytest.raises(RuntimeError, match="blob_max_bytes"):
                put_blob("big/file.bin", b"x" * 1000, "application/octet-stream")

    def test_url_encodes_special_chars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Spaces, ``#``, ``?`` in keys are URL-encoded; ``/`` is preserved."""
        resp = _make_sync_response(200)
        with _session() as mock_req:
            mock_req.put.return_value = resp
            put_blob("dir a/b#c?d.txt", b"x", "text/plain")
        url = mock_req.put.call_args.args[1]
        assert url == "http://lumid-data/blobs/dir%20a/b%23c%3Fd.txt"

    def test_allow_redirects_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        resp = _make_sync_response(200)
        with _session() as mock_req:
            mock_req.put.return_value = resp
            put_blob("k.txt", b"x", "text/plain")
        assert mock_req.put.call_args.kwargs.get("allow_redirects") is False


class TestGetBlob:
    def test_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        resp = _make_sync_response(
            200,
            content=b"hello bytes",
            headers={"Content-Type": "text/plain"},
        )
        with _session() as mock_req:
            mock_req.get.return_value = resp
            body, ct = get_blob("some/key.txt")
        assert body == b"hello bytes"
        assert ct == "text/plain"

    def test_404_raises_blob_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        resp = _make_sync_response(404)
        resp.raise_for_status = MagicMock()
        with _session() as mock_req:
            mock_req.get.return_value = resp
            with pytest.raises(BlobNotFound):
                get_blob("missing/key.json")

    def test_allow_redirects_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        resp = _make_sync_response(
            200, content=b"x", headers={"Content-Type": "text/plain"}
        )
        with _session() as mock_req:
            mock_req.get.return_value = resp
            get_blob("k.txt")
        assert mock_req.get.call_args.kwargs.get("allow_redirects") is False


def test_shares_one_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    peers: list[tuple[str, int]] = []

    class _H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            peers.append(self.client_address)
            self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nx")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(m.envs, "LUMID_DATA_URL", f"http://localhost:{srv.server_port}")
    try:
        get_blob("a")
        get_blob("b")
    finally:
        srv.shutdown()
        srv.server_close()
    assert peers[0] == peers[1]


class TestAlistBlobKeys:
    @pytest.mark.asyncio
    async def test_single_page(self, monkeypatch: pytest.MonkeyPatch) -> None:
        page = {
            "objects": [
                {"key": "pfx/b.txt"},
                {"key": "pfx/a.txt"},
            ],
            "truncated": False,
        }
        with patch(
            "lumilake_server.utils.lumid_data_client.aget_json",
            new=AsyncMock(return_value=page),
        ):
            keys = await alist_blob_keys(prefix="pfx/", recursive=True)
        assert keys == ["pfx/a.txt", "pfx/b.txt"]

    @pytest.mark.asyncio
    async def test_sends_limit_10000_and_returns_all_keys(self) -> None:
        page = {
            "objects": [
                {"key": "pfx/a.txt"},
                {"key": "pfx/b.txt"},
                {"key": "pfx/c.txt"},
            ],
            "truncated": False,
        }
        captured_params: dict[str, Any] = {}

        async def _fake_aget_json(url: str, **kwargs: Any) -> dict:
            captured_params.update(kwargs.get("params", {}))
            return page

        with patch(
            "lumilake_server.utils.lumid_data_client.aget_json", new=_fake_aget_json
        ):
            keys = await alist_blob_keys(prefix="pfx/", recursive=True)
        assert captured_params.get("limit") == "10000"
        assert keys == ["pfx/a.txt", "pfx/b.txt", "pfx/c.txt"]

    @pytest.mark.asyncio
    async def test_truncated_response_raises_runtime_error(self) -> None:
        page = {
            "objects": [{"key": f"pfx/{i}.txt"} for i in range(10000)],
            "truncated": True,
        }
        with patch(
            "lumilake_server.utils.lumid_data_client.aget_json",
            new=AsyncMock(return_value=page),
        ):
            with pytest.raises(RuntimeError, match="10000-key server cap"):
                await alist_blob_keys(prefix="pfx/", recursive=True)


class TestListBlobs:
    @pytest.mark.asyncio
    async def test_a_reply_without_objects_is_refused(self) -> None:
        with patch(
            "lumilake_server.utils.lumid_data_client.aget_json",
            new=AsyncMock(return_value={"truncated": False}),
        ):
            with pytest.raises(RuntimeError, match="objects"):
                await list_blobs("pfx/")

    @pytest.mark.asyncio
    async def test_sends_limit_10000(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured_params: dict[str, Any] = {}

        async def _fake_aget_json(url: str, **kwargs: Any) -> dict:
            captured_params.update(kwargs.get("params", {}))
            return {"objects": [], "truncated": False}

        with patch(
            "lumilake_server.utils.lumid_data_client.aget_json", new=_fake_aget_json
        ):
            await list_blobs("pfx/")
        assert captured_params.get("limit") == "10000"

    @pytest.mark.asyncio
    async def test_truncated_response_raises_runtime_error(self) -> None:
        page = {
            "objects": [{"key": f"pfx/{i}.txt", "size": 1} for i in range(10000)],
            "truncated": True,
        }
        with patch(
            "lumilake_server.utils.lumid_data_client.aget_json",
            new=AsyncMock(return_value=page),
        ):
            with pytest.raises(RuntimeError, match="10000-key server cap"):
                await list_blobs("pfx/")

    @pytest.mark.asyncio
    async def test_drops_sibling_prefix_matches(self) -> None:
        page = {
            "objects": [
                {"key": "foo/a.json", "size": 10},
                {"key": "foo.json", "size": 99},
                {"key": "foobar/x.json", "size": 77},
            ],
            "truncated": False,
        }
        with patch(
            "lumilake_server.utils.lumid_data_client.aget_json",
            new=AsyncMock(return_value=page),
        ):
            sizes, _ = await list_blobs("foo/")
        assert sizes == {"a.json": 10}


class TestValidateSqlIdentifier:
    @pytest.mark.parametrize("name", ["1abc", "pg-cat", "", "drop;--", "a b"])
    def test_rejects_invalid_identifiers(self, name: str) -> None:
        with pytest.raises(ValueError, match="invalid"):
            _validate_sql_identifier(name, "schema")

    @pytest.mark.parametrize("name", ["a", "A", "_x", "abc_123", "PublicSchema"])
    def test_accepts_valid_identifiers(self, name: str) -> None:
        _validate_sql_identifier(name, "schema")


class TestAcatalogColumnExists:
    @pytest.mark.asyncio
    async def test_column_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_resp = MagicMock()
        fake_resp.status = 200
        fake_resp.raise_for_status = MagicMock()
        fake_resp.json = AsyncMock(
            return_value={"columns": [{"name": "user_id"}, {"name": "email"}]}
        )
        with patch(
            "lumilake_server.utils.lumid_data_client.arequest",
            new=AsyncMock(return_value=fake_resp),
        ):
            result = await acatalog_column_exists("public", "users", "email")
        assert result is True

    @pytest.mark.asyncio
    async def test_column_not_in_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_resp = MagicMock()
        fake_resp.status = 200
        fake_resp.raise_for_status = MagicMock()
        fake_resp.json = AsyncMock(return_value={"columns": [{"name": "user_id"}]})
        with patch(
            "lumilake_server.utils.lumid_data_client.arequest",
            new=AsyncMock(return_value=fake_resp),
        ):
            result = await acatalog_column_exists("public", "users", "nonexistent")
        assert result is False

    @pytest.mark.asyncio
    async def test_404_returns_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_resp = MagicMock()
        fake_resp.status = 404
        fake_resp.raise_for_status = MagicMock()
        with patch(
            "lumilake_server.utils.lumid_data_client.arequest",
            new=AsyncMock(return_value=fake_resp),
        ):
            result = await acatalog_column_exists("public", "missing_table", "col")
        assert result is False


class TestRateLimitRetry:
    def test_put_blob_waits_retry_after_then_succeeds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleeps: list[float] = []
        monkeypatch.setattr(m.time, "sleep", sleeps.append)
        limited = _make_sync_response(429, headers={"Retry-After": "7"})
        ok = _make_sync_response(200)
        with _session() as mock_req:
            mock_req.put.side_effect = [limited, ok]
            put_blob("k.json", b"{}", "application/json")
        assert mock_req.put.call_count == 2
        assert sleeps == [7.0]
        ok.raise_for_status.assert_called_once()

    def test_get_blob_backs_off_without_retry_after(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleeps: list[float] = []
        monkeypatch.setattr(m.time, "sleep", sleeps.append)
        limited = _make_sync_response(429)
        ok = _make_sync_response(200, content=b"x", headers={"Content-Type": "a/b"})
        with _session() as mock_req:
            mock_req.get.side_effect = [limited, limited, ok]
            assert get_blob("k.txt") == (b"x", "a/b")
        assert sleeps == [1.0, 2.0]

    @pytest.mark.parametrize("status", [502, 503, 504])
    def test_put_blob_retries_while_lumid_data_is_unavailable(
        self, monkeypatch: pytest.MonkeyPatch, status: int
    ) -> None:
        sleeps: list[float] = []
        monkeypatch.setattr(m.time, "sleep", sleeps.append)
        unavailable = _make_sync_response(status)
        ok = _make_sync_response(200)
        with _session() as mock_req:
            mock_req.put.side_effect = [unavailable, ok]
            put_blob("k.json", b"{}", "application/json")
        assert mock_req.put.call_count == 2
        assert sleeps == [1.0]
        ok.raise_for_status.assert_called_once()

    def test_put_blob_does_not_retry_unauthorized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleeps: list[float] = []
        monkeypatch.setattr(m.time, "sleep", sleeps.append)
        denied = _make_sync_response(401)
        with _session() as mock_req:
            mock_req.put.return_value = denied
            with pytest.raises(RuntimeError, match="HTTP 401"):
                put_blob("k.json", b"{}", "application/json")
        assert mock_req.put.call_count == 1
        assert sleeps == []

    def test_put_blob_raises_after_retries_exhausted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleeps: list[float] = []
        monkeypatch.setattr(m.time, "sleep", sleeps.append)
        limited = _make_sync_response(429, headers={"Retry-After": "600"})
        with _session() as mock_req:
            mock_req.put.return_value = limited
            with pytest.raises(RuntimeError, match="HTTP 429"):
                put_blob("k.json", b"{}", "application/json")
        retries = m._RETRIES_BY_STATUS[429]
        assert mock_req.put.call_count == retries + 1
        assert sleeps == [m._RETRY_MAX_WAIT_S] * retries

    @pytest.mark.parametrize("status", [502, 503, 504])
    def test_unavailability_without_retry_after_spans_minutes(
        self, monkeypatch: pytest.MonkeyPatch, status: int
    ) -> None:
        """A 503 from the lum.id outage carries no Retry-After; the budget must
        still cover the minutes it lasts, not the ~15 s a 429 budget gives."""
        sleeps: list[float] = []
        monkeypatch.setattr(m.time, "sleep", sleeps.append)
        unavailable = _make_sync_response(status)
        with _session() as mock_req:
            mock_req.put.return_value = unavailable
            with pytest.raises(RuntimeError, match=f"HTTP {status}"):
                put_blob("k.json", b"{}", "application/json")
        retries = m._RETRIES_BY_STATUS[status]
        assert mock_req.put.call_count == retries + 1
        assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0, 60.0, 60.0]
        assert sum(sleeps) >= 5 * 60

    def test_unavailability_honours_retry_after(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleeps: list[float] = []
        monkeypatch.setattr(m.time, "sleep", sleeps.append)
        unavailable = _make_sync_response(503, headers={"Retry-After": "45"})
        ok = _make_sync_response(200)
        with _session() as mock_req:
            mock_req.put.side_effect = [unavailable, ok]
            put_blob("k.json", b"{}", "application/json")
        assert sleeps == [45.0]


class TestRequestIdForwarding:
    def test_put_blob_forwards_x_request_id(self) -> None:
        token = m.trace_id_var.set("trace-abc-123")
        try:
            resp = _make_sync_response(200)
            with _session() as mock_req:
                mock_req.put.return_value = resp
                put_blob("k.txt", b"x", "text/plain")
            headers = mock_req.put.call_args.kwargs.get("headers", {})
            assert headers.get("X-Request-ID") == "trace-abc-123"
            assert headers.get("Authorization") == "Bearer test-token"
        finally:
            m.trace_id_var.reset(token)

    def test_put_blob_omits_x_request_id_when_unset(self) -> None:
        resp = _make_sync_response(200)
        with _session() as mock_req:
            mock_req.put.return_value = resp
            put_blob("k.txt", b"x", "text/plain")
        headers = mock_req.put.call_args.kwargs.get("headers", {})
        assert "X-Request-ID" not in headers

    def test_get_blob_forwards_x_request_id(self) -> None:
        token = m.trace_id_var.set("trace-get-1")
        try:
            resp = _make_sync_response(
                200, content=b"x", headers={"Content-Type": "text/plain"}
            )
            with _session() as mock_req:
                mock_req.get.return_value = resp
                get_blob("k.txt")
            headers = mock_req.get.call_args.kwargs.get("headers", {})
            assert headers.get("X-Request-ID") == "trace-get-1"
        finally:
            m.trace_id_var.reset(token)

    @pytest.mark.asyncio
    async def test_acatalog_forwards_x_request_id(self) -> None:
        token = m.trace_id_var.set("trace-cat-2")
        captured: dict[str, Any] = {}

        async def _fake_arequest(method: str, url: str, **kwargs: Any) -> MagicMock:
            captured.update(kwargs.get("headers", {}))
            fake_resp = MagicMock()
            fake_resp.status = 404
            fake_resp.raise_for_status = MagicMock()
            return fake_resp

        try:
            with patch(
                "lumilake_server.utils.lumid_data_client.arequest", new=_fake_arequest
            ):
                await acatalog_column_exists("public", "x", "y")
        finally:
            m.trace_id_var.reset(token)
        assert captured.get("X-Request-ID") == "trace-cat-2"


class TestProfile:
    def test_a_reply_without_variants_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(m, "post_json", lambda *args, **kwargs: {"ok": True})
        with pytest.raises(RuntimeError, match="variants"):
            m.profile("SELECT 1", [])


class TestRetrieveSampleMaterializedUri:
    def test_resolves_relative_path_against_base_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        captured: dict[str, str] = {}

        def _fake_post_json(*args: Any, **kwargs: Any) -> Any:
            return {"materialized_uri": "/blobs/retrievals/abc/result.jsonl"}

        fetch_resp = MagicMock()
        fetch_resp.status_code = 200
        fetch_resp.text = '{"col": 1}\n{"col": 2}\n'
        fetch_resp.raise_for_status = MagicMock()

        def _fake_get(url: str, **kwargs: Any) -> Any:
            captured["url"] = url
            return fetch_resp

        monkeypatch.setattr(m, "post_json", _fake_post_json)
        monkeypatch.setattr(m, "get", _fake_get)
        rows = m.retrieve_sample("SELECT 1")
        assert rows == [{"col": 1}, {"col": 2}]
        assert captured["url"] == "http://lumid-data/blobs/retrievals/abc/result.jsonl"

    def test_rejects_absolute_url(self, monkeypatch: pytest.MonkeyPatch) -> None:

        def _fake_post_json(*args: Any, **kwargs: Any) -> Any:
            return {"materialized_uri": "https://attacker.example/leak"}

        monkeypatch.setattr(m, "post_json", _fake_post_json)
        with pytest.raises(RuntimeError, match="must be an app-relative path"):
            m.retrieve_sample("SELECT 1")

    def test_rejects_missing_uri(self, monkeypatch: pytest.MonkeyPatch) -> None:

        def _fake_post_json(*args: Any, **kwargs: Any) -> Any:
            return {}

        monkeypatch.setattr(m, "post_json", _fake_post_json)
        with pytest.raises(RuntimeError, match="materialized_uri"):
            m.retrieve_sample("SELECT 1")


def test_job_token_covers_reads_but_not_the_archive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    set_lumid_env(monkeypatch)
    reset = m.data_token_var.set("job-token")
    try:
        assert (
            m._default_headers(job_scoped=True)["Authorization"] == "Bearer job-token"
        )
        archive = m._default_headers(job_scoped=False)
        assert archive["Authorization"] == "Bearer test-token"
    finally:
        m.data_token_var.reset(reset)
    assert m._default_headers(job_scoped=True)["Authorization"] == "Bearer test-token"
