"""Shared bearer tokens on the two upstream paths: Test connection and /connect.

Both paths must send the same Authorization value for the same saved token:
  * servers.test_connection (the Test button);
  * connect._handle (the /connect proxy, through its bearer branch).
A saved value may be bare or carry a leading "Bearer " (any case, padded).
Expected on both paths: exactly one "Bearer " prefix.

No network: httpx.MockTransport stands in for the upstream, and the database,
token store and decrypt are replaced. Fixture values only.
"""
import os
from types import SimpleNamespace

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost/test")
os.environ.setdefault("SECRET_KEY", "test-only-secret-key")
os.environ.setdefault("TOKEN_ENCRYPTION_KEY", "test-only-encryption-key")

import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402

import app.core.encryption as encryption  # noqa: E402
from app.api.v1.endpoints import connect, servers  # noqa: E402
from app.models.server import AuthMode, Runtime  # noqa: E402

UPSTREAM = "https://upstream.test/mcp"
UPSTREAM_VALUE = "fixture-upstream-value"
USER_VALUE = "fixture-user-value"
ACCESS = "fixture-access-token"
RAW_KEY = "fixture-raw-key"
OK_BODY = {"jsonrpc": "2.0", "id": 1, "result": {"capabilities": {"tools": {}}}}

BARE_CASES = [
    UPSTREAM_VALUE,
    f"Bearer {UPSTREAM_VALUE}",
    f"bearer {UPSTREAM_VALUE}",
    f"  Bearer {UPSTREAM_VALUE}  ",
]


class UpstreamMock:
    """Answers 200 only when the named header carries the expected value, else 401."""

    def __init__(self, header_name, expected):
        self.header_name = header_name
        self.expected = expected
        self.seen = []

    def __call__(self, request):
        value = request.headers.get(self.header_name)
        self.seen.append(value)
        if value == self.expected:
            return httpx.Response(200, json=OK_BODY)
        return httpx.Response(401, json={"error": "unauthorized"})


@pytest.fixture
def upstream(monkeypatch):
    real_client = httpx.AsyncClient
    holder = {}

    def install(header_name, expected):
        mock = UpstreamMock(header_name, expected)
        holder["mock"] = mock

        def client_with_mock(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(mock)
            return real_client(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", client_with_mock)
        return mock

    return install


@pytest.fixture(autouse=True)
def _no_real_decrypt(monkeypatch):
    # Stored values are plaintext in the fixtures; decrypt is the identity.
    identity = lambda ciphertext, context="": ciphertext  # noqa: E731
    monkeypatch.setattr(encryption, "decrypt", identity)
    monkeypatch.setattr(connect, "decrypt", identity)


def make_server(remote_auth, stored, header_name="Authorization", auth_mode=AuthMode.shared):
    return SimpleNamespace(
        id=5, name="fixture", url=UPSTREAM, runtime=Runtime.remote,
        remote_auth=remote_auth, auth_mode=auth_mode,
        auth_header_name=header_name, auth_header_value=stored,
        remote_headers=None, transport="http", _proxy_user_id=None,
    )


class _Result:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class FakeDB:
    def __init__(self, server):
        self.server = server

    async def execute(self, _stmt):
        return _Result(self.server)


async def _call_test_connection(server):
    return await servers.test_connection(
        server.id, db=FakeDB(server), user=SimpleNamespace(id=7),
    )


# ── Test connection (servers.test_connection) ─────────────────────────────────

@pytest.mark.parametrize("stored", BARE_CASES)
def test_test_connection_shared_bearer_sends_one_bearer(stored, upstream):
    import asyncio
    mock = upstream("Authorization", f"Bearer {UPSTREAM_VALUE}")
    server = make_server("bearer", stored)

    result = asyncio.run(_call_test_connection(server))

    assert mock.seen == [f"Bearer {UPSTREAM_VALUE}"]
    assert result["ok"] is True


def test_test_connection_header_type_sends_stored_value_raw(upstream):
    import asyncio
    mock = upstream("X-Api-Key", RAW_KEY)
    server = make_server("header", RAW_KEY, header_name="X-Api-Key")

    result = asyncio.run(_call_test_connection(server))

    assert mock.seen == [RAW_KEY]
    assert result["ok"] is True


def test_test_connection_header_type_keeps_bearer_looking_value_raw(upstream):
    import asyncio
    stored = f"Bearer {RAW_KEY}"
    mock = upstream("X-Api-Key", stored)
    server = make_server("header", stored, header_name="X-Api-Key")

    result = asyncio.run(_call_test_connection(server))

    assert mock.seen == [stored]
    assert result["ok"] is True


def test_test_connection_per_user_bearer_sends_one_bearer(upstream, monkeypatch):
    import asyncio
    import app.services.token_store as token_store

    async def fake_get_token(_db, _server_id, _user_id):
        return SimpleNamespace(access_token=USER_VALUE)

    monkeypatch.setattr(token_store, "get_token", fake_get_token)
    mock = upstream("Authorization", f"Bearer {USER_VALUE}")
    server = make_server("bearer", None, auth_mode=AuthMode.per_user)

    result = asyncio.run(_call_test_connection(server))

    assert mock.seen == [f"Bearer {USER_VALUE}"]
    assert result["ok"] is True


# ── /connect (connect._handle, bearer and header branches) ────────────────────

class _FakeRequest:
    def __init__(self, access):
        self.headers = {"authorization": f"Bearer {access}", "content-type": "application/json"}
        self.method = "POST"
        self.query_params = {}

    async def body(self):
        return b"{}"


class _FakeSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, _model, _id):
        return SimpleNamespace(role="admin")

    async def execute(self, *_a, **_k):
        raise AssertionError("no database query expected in this test")


@pytest.fixture
def proxy_capture(monkeypatch):
    """Replace the upstream call in connect with a recorder: the test sees exactly the
    auth header value /connect would send, and nothing leaves the process."""
    captured = {}

    async def fake_proxy_remote(server, request, path, auth_header_name=None,
                                auth_header_value=None, body=None, conn=None):
        captured["name"] = auth_header_name
        captured["value"] = auth_header_value
        return {"ok": True}

    async def fake_resolve(bearer):
        return SimpleNamespace(user_id=7), server_holder["server"]

    server_holder = {}
    monkeypatch.setattr(connect, "_proxy_remote", fake_proxy_remote)
    monkeypatch.setattr(connect, "_resolve_by_access_token", fake_resolve)
    monkeypatch.setattr(connect, "AsyncSessionLocal", lambda: _FakeSession())
    captured["_holder"] = server_holder
    return captured


async def _call_connect(server, proxy_capture):
    proxy_capture["_holder"]["server"] = server
    return await connect._handle(ACCESS, _FakeRequest(ACCESS), "")


@pytest.mark.parametrize("stored", BARE_CASES)
def test_connect_shared_bearer_sends_one_bearer(stored, proxy_capture):
    import asyncio
    server = make_server("bearer", stored)

    asyncio.run(_call_connect(server, proxy_capture))

    assert proxy_capture["name"] == "Authorization"
    assert proxy_capture["value"] == f"Bearer {UPSTREAM_VALUE}"


def test_connect_shared_bearer_empty_value_sends_bearer_prefix_only(proxy_capture):
    import asyncio
    server = make_server("bearer", "")

    asyncio.run(_call_connect(server, proxy_capture))

    assert proxy_capture["value"] == "Bearer "


def test_connect_header_type_sends_stored_value_raw(proxy_capture):
    import asyncio
    server = make_server("header", RAW_KEY, header_name="X-Api-Key")

    asyncio.run(_call_connect(server, proxy_capture))

    assert proxy_capture["name"] == "X-Api-Key"
    assert proxy_capture["value"] == RAW_KEY


@pytest.mark.parametrize("stored", BARE_CASES)
def test_connect_per_user_bearer_sends_one_bearer(stored, proxy_capture, monkeypatch):
    import asyncio
    stored_per_user = stored.replace(UPSTREAM_VALUE, USER_VALUE)

    async def fake_get_token(_db, _server_id, _user_id):
        return SimpleNamespace(access_token=stored_per_user)

    monkeypatch.setattr(connect, "get_token", fake_get_token)
    server = make_server("bearer", "unused-shared", auth_mode=AuthMode.per_user)

    asyncio.run(_call_connect(server, proxy_capture))

    assert proxy_capture["value"] == f"Bearer {USER_VALUE}"


def test_connect_header_type_per_user_sends_stored_value_raw(proxy_capture, monkeypatch):
    import asyncio

    async def fake_get_token(_db, _server_id, _user_id):
        return SimpleNamespace(access_token=RAW_KEY)

    monkeypatch.setattr(connect, "get_token", fake_get_token)
    server = make_server("header", "unused-shared", header_name="X-Api-Key",
                         auth_mode=AuthMode.per_user)

    asyncio.run(_call_connect(server, proxy_capture))

    assert proxy_capture["value"] == RAW_KEY


def test_test_connection_and_connect_send_the_same_value(upstream, proxy_capture):
    """A saved value that passes Test must also work on /connect."""
    import asyncio
    for stored in BARE_CASES:
        mock = upstream("Authorization", f"Bearer {UPSTREAM_VALUE}")
        asyncio.run(_call_test_connection(make_server("bearer", stored)))
        asyncio.run(_call_connect(make_server("bearer", stored), proxy_capture))
        assert mock.seen == [proxy_capture["value"]], stored


# ── Ruling 2026-12-23 (QA FAIL 19:42Z): header name must not matter for bearer ──

@pytest.mark.parametrize("header_name", [None, "", "X-Other", "Authorization"])
def test_test_connection_shared_bearer_ignores_auth_header_name(header_name, upstream):
    import asyncio
    mock = upstream("Authorization", f"Bearer {UPSTREAM_VALUE}")
    server = make_server("bearer", UPSTREAM_VALUE, header_name=header_name)

    result = asyncio.run(_call_test_connection(server))

    assert mock.seen == [f"Bearer {UPSTREAM_VALUE}"]
    assert result["ok"] is True


def test_test_connection_shared_bearer_padded_bare_value(upstream):
    import asyncio
    mock = upstream("Authorization", f"Bearer {UPSTREAM_VALUE}")
    server = make_server("bearer", f"   {UPSTREAM_VALUE}   ")

    result = asyncio.run(_call_test_connection(server))

    assert mock.seen == [f"Bearer {UPSTREAM_VALUE}"]
    assert result["ok"] is True


@pytest.mark.parametrize("stored", ["", "   ", "\t \n", None])
def test_test_connection_shared_bearer_empty_token_sends_no_authorization(stored, upstream):
    import asyncio
    from fastapi import HTTPException
    mock = upstream("Authorization", f"Bearer {UPSTREAM_VALUE}")
    server = make_server("bearer", stored)

    with pytest.raises(HTTPException) as info:
        asyncio.run(_call_test_connection(server))

    assert mock.seen == [None]
    assert info.value.status_code == 400
    assert "needs credentials" in info.value.detail


@pytest.mark.parametrize("header_name", [None, "", "X-Other"])
def test_test_connection_shared_bearer_empty_token_ignores_header_name(header_name, upstream):
    import asyncio
    from fastapi import HTTPException
    mock = upstream("Authorization", f"Bearer {UPSTREAM_VALUE}")
    server = make_server("bearer", "   ", header_name=header_name)

    with pytest.raises(HTTPException) as info:
        asyncio.run(_call_test_connection(server))

    assert mock.seen == [None]
    assert "needs credentials" in info.value.detail


@pytest.mark.parametrize("stored", BARE_CASES)
def test_test_connection_per_user_prefixed_bearer_sends_one_bearer(stored, upstream, monkeypatch):
    import asyncio
    import app.services.token_store as token_store

    stored_per_user = stored.replace(UPSTREAM_VALUE, USER_VALUE)

    async def fake_get_token(_db, _server_id, _user_id):
        return SimpleNamespace(access_token=stored_per_user)

    monkeypatch.setattr(token_store, "get_token", fake_get_token)
    mock = upstream("Authorization", f"Bearer {USER_VALUE}")
    server = make_server("bearer", "unused-shared", auth_mode=AuthMode.per_user)

    result = asyncio.run(_call_test_connection(server))

    assert mock.seen == [f"Bearer {USER_VALUE}"]
    assert result["ok"] is True


def test_test_connection_per_user_whitespace_token_reports_credentials_required(upstream, monkeypatch):
    import asyncio
    import app.services.token_store as token_store

    async def fake_get_token(_db, _server_id, _user_id):
        return SimpleNamespace(access_token="   ")

    monkeypatch.setattr(token_store, "get_token", fake_get_token)
    mock = upstream("Authorization", f"Bearer {USER_VALUE}")
    server = make_server("bearer", "unused-shared", auth_mode=AuthMode.per_user)

    result = asyncio.run(_call_test_connection(server))

    assert mock.seen == []
    assert result["status"] == "credentials_required"
