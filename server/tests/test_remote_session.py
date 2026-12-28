"""Upstream MCP session handling in the remote proxy (_proxy_remote).

The proxy keeps one upstream mcp-session-id per server and user. These tests check:
  * an initialize always starts a fresh upstream session (cache dropped, client session
    header not forwarded, the new id stored);
  * a 404 for a request that carried a cached session id drops the cache and returns no
    session header;
  * the 400 retry path and a plain 404 (no cached session) are unchanged.

The upstream is an httpx.MockTransport. No network is used: DNS validation of the
server URL is replaced, and no database or credential store is touched.
Run from the server/ directory:  python -m pytest tests
"""
import asyncio
import json
import os
from types import SimpleNamespace

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost/test")
os.environ.setdefault("SECRET_KEY", "test-only-secret-key")
os.environ.setdefault("TOKEN_ENCRYPTION_KEY", "test-only-encryption-key")

import httpx  # noqa: E402
import pytest  # noqa: E402

from app.api.v1.endpoints import connect  # noqa: E402

SERVER = SimpleNamespace(id=1, url="https://upstream.test/mcp", remote_headers=[], _proxy_user_id=7)
SESSION_KEY = "1:7"
AUTH_NAME = "Authorization"
AUTH_VALUE = "Bearer test-fixture-value"

INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                   "clientInfo": {"name": "test", "version": "0"}}}
CALL = {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "ping", "arguments": {}}}
LIST = {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}


class FakeRequest:
    """The subset of the Starlette request that _proxy_remote uses."""

    def __init__(self, body, headers=None):
        self.method = "POST"
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self.query_params = {}
        self._body = body

    async def body(self):
        return self._body


class Upstream:
    """Scripted upstream: pops one response per request and records the session header sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.seen_sessions = []

    def __call__(self, request):
        self.seen_sessions.append(request.headers.get("mcp-session-id"))
        return self.responses.pop(0)


def json_response(payload, session=None, status=200):
    headers = {"content-type": "application/json"}
    if session is not None:
        headers["mcp-session-id"] = session
    return httpx.Response(status, headers=headers, content=json.dumps(payload).encode())


def plain_response(status, text, session=None):
    headers = {"content-type": "text/plain"}
    if session is not None:
        headers["mcp-session-id"] = session
    return httpx.Response(status, headers=headers, content=text.encode())


def proxy(payload, client_session=None):
    body = json.dumps(payload).encode()
    headers = {"mcp-session-id": client_session} if client_session else {}
    request = FakeRequest(body, headers)
    return asyncio.run(connect._proxy_remote(
        SERVER, request, "", auth_header_name=AUTH_NAME, auth_header_value=AUTH_VALUE,
        body=body, conn=None))


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    connect._remote_sessions.clear()

    async def no_dns_check(url, **kwargs):
        return None

    monkeypatch.setattr(connect, "validate_remote_url", no_dns_check)
    yield
    connect._remote_sessions.clear()


@pytest.fixture
def upstream(monkeypatch):
    def install(responses):
        up = Upstream(responses)
        real_client = httpx.AsyncClient

        def client_with_mock_transport(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(up)
            return real_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", client_with_mock_transport)
        return up

    return install


def session_header(resp):
    return resp.headers.get("mcp-session-id")


# 1b: a 404 for a request that carried a cached session id.
def test_404_on_cached_session_drops_cache_and_returns_no_session_header(upstream):
    connect._remote_sessions[SESSION_KEY] = "dead-1"
    up = upstream([plain_response(404, "Session not found")])

    resp = proxy(CALL)

    assert up.seen_sessions == ["dead-1"]
    assert resp.status_code == 404
    assert session_header(resp) is None
    assert SESSION_KEY not in connect._remote_sessions


# 1a: an initialize never carries a session id, and the cache is dropped first.
@pytest.mark.parametrize("cached", [True, False])
def test_initialize_with_client_session_header_is_forwarded_without_session(upstream, cached):
    if cached:
        connect._remote_sessions[SESSION_KEY] = "old-1"
    up = upstream([json_response({"jsonrpc": "2.0", "id": 1, "result": {}}, session="new-1")])

    resp = proxy(INIT, client_session="client-stale")

    assert up.seen_sessions == [None]
    assert session_header(resp) == "new-1"
    assert connect._remote_sessions[SESSION_KEY] == "new-1"


def test_batch_containing_initialize_is_treated_as_initialize(upstream):
    connect._remote_sessions[SESSION_KEY] = "old-1"
    up = upstream([json_response([{"jsonrpc": "2.0", "id": 1, "result": {}}], session="new-1")])

    proxy([INIT, LIST], client_session="client-stale")

    assert up.seen_sessions == [None]
    assert connect._remote_sessions[SESSION_KEY] == "new-1"


# 1a + cache use: the next initialize starts clean and the new id is used afterwards.
def test_next_initialize_carries_no_session_and_new_id_is_used_after(upstream):
    up = upstream([
        json_response({"jsonrpc": "2.0", "id": 1, "result": {}}, session="s-1"),
        json_response({"jsonrpc": "2.0", "id": 2, "result": {}}),
        json_response({"jsonrpc": "2.0", "id": 1, "result": {}}, session="s-2"),
        json_response({"jsonrpc": "2.0", "id": 2, "result": {}}),
    ])

    proxy(INIT)
    proxy(CALL)
    proxy(INIT)
    proxy(CALL)

    assert up.seen_sessions == [None, "s-1", None, "s-2"]
    assert connect._remote_sessions[SESSION_KEY] == "s-2"


# 400 path (unchanged): a session error clears the cache and retries once without it.
def test_400_session_error_retries_without_session_unchanged(upstream):
    connect._remote_sessions[SESSION_KEY] = "old-4"
    up = upstream([
        plain_response(400, "invalid session id"),
        json_response({"jsonrpc": "2.0", "id": 2, "result": {}}, session="new-4"),
    ])

    resp = proxy(CALL)

    assert up.seen_sessions == ["old-4", None]
    assert resp.status_code == 200
    assert session_header(resp) == "new-4"
    assert connect._remote_sessions[SESSION_KEY] == "new-4"


# 404 with no cached session (unchanged): passed through, nothing cached or returned.
def test_404_without_cached_session_is_unchanged(upstream):
    up = upstream([plain_response(404, "not found")])

    resp = proxy(LIST)

    assert up.seen_sessions == [None]
    assert resp.status_code == 404
    assert session_header(resp) is None
    assert SESSION_KEY not in connect._remote_sessions
