"""Card 335: the access-control DB session in connect._handle must be closed before the upstream call.

Bug (card 335, GW LEAK): the remote-server branch of _handle sat inside the
`async with AsyncSessionLocal() as _db:` access-check block (indentation), so one
DB connection stayed checked out for the whole upstream call. _check_policies then
asked the pool for a second connection while holding the first. With pool_size 10
+ max_overflow 20 (30 connections) and 30 requests in that state, every request
waited for a connection that no request would release -> pool timeout -> HTTP 500.

These tests use a fake pool with the production capacity (30) and a short acquire
timeout, so they run without PostgreSQL. The real-PostgreSQL run is recorded on the card.

Run from the server/ directory:  python -m pytest tests/test_access_session_scope.py
"""
import asyncio
import os
from types import SimpleNamespace

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost/test")
os.environ.setdefault("SECRET_KEY", "test-only-secret-key")
os.environ.setdefault("TOKEN_ENCRYPTION_KEY", "test-only-encryption-key")

import httpx  # noqa: E402
import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402

from app.api.v1.endpoints import connect  # noqa: E402
from app.models.server import Runtime  # noqa: E402

POOL_CAPACITY = 30          # production: pool_size 10 + max_overflow 20
ACQUIRE_TIMEOUT = 1.0       # shortened from the production 30 s so a leak fails fast
UPSTREAM_DELAY = 0.2        # a slow upstream MCP server


class FakePool:
    def __init__(self, size=POOL_CAPACITY, timeout=ACQUIRE_TIMEOUT):
        self.sem = asyncio.Semaphore(size)
        self.timeout = timeout
        self.in_use = 0

    async def acquire(self):
        try:
            await asyncio.wait_for(self.sem.acquire(), self.timeout)
        except asyncio.TimeoutError:
            raise TimeoutError("fake pool: timed out waiting for a connection")
        self.in_use += 1

    def release(self):
        self.in_use -= 1
        self.sem.release()


class FakeSession:
    """Takes a pool connection on first use and holds it until close(), like SQLAlchemy."""

    def __init__(self, pool):
        self.pool = pool
        self.held = False

    async def _connect(self):
        if not self.held:
            await self.pool.acquire()
            self.held = True

    async def get(self, model, pk):
        await self._connect()
        return SimpleNamespace(role="member")

    async def execute(self, *args, **kwargs):
        await self._connect()
        return SimpleNamespace(scalar_one_or_none=lambda: None)

    async def commit(self):
        pass

    async def rollback(self):
        pass

    async def close(self):
        if self.held:
            self.held = False
            self.pool.release()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.close()


CONN = SimpleNamespace(id=1, token="conn-token", user_id=7, server_id=1, expires_at=None)
SERVER = SimpleNamespace(
    id=1, slug="remote", name="Remote", url="https://upstream.test/mcp",
    runtime=Runtime.remote, remote_auth="none", auth_mode="none",
    auth_header_name=None, auth_header_value=None, oauth_auth_url=None,
    oauth_client_id=None, remote_headers=[], transport="http",
)
CALL = b'{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ping","arguments":{}}}'


class FakeRequest:
    def __init__(self, body=CALL):
        self.method = "POST"
        self.headers = {"authorization": "Bearer mat_test", "content-type": "application/json",
                        "accept": "application/json, text/event-stream"}
        self.query_params = {}
        self._body = body

    async def body(self):
        return self._body


@pytest.fixture
def world(monkeypatch):
    pool = FakePool()
    upstream_in_use = []   # pool.in_use observed at each upstream call

    async def resolve(bearer):
        return CONN, SERVER

    async def allowed(db, user_id, server_id):
        return True

    async def no_policies(**kwargs):
        return True, None, None

    async def no_token(db, server_id, user_id):
        return None

    async def no_log(*args, **kwargs):
        return None

    async def upstream(request):
        upstream_in_use.append(pool.in_use)
        await asyncio.sleep(UPSTREAM_DELAY)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 2, "result": {}},
                              headers={"content-type": "application/json"})

    real_client = httpx.AsyncClient

    def client_with_mock(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(upstream)
        return real_client(*args, **kwargs)

    from app.services import access_control, policy_enforcer

    monkeypatch.setattr(connect, "AsyncSessionLocal", lambda: FakeSession(pool))
    monkeypatch.setattr(connect, "_resolve_by_access_token", resolve)
    monkeypatch.setattr(connect, "validate_remote_url", lambda url, **kw: asyncio.sleep(0))
    monkeypatch.setattr(connect, "get_token", no_token)
    monkeypatch.setattr(connect, "_log", no_log)
    monkeypatch.setattr(access_control, "has_server_access", allowed)
    monkeypatch.setattr(policy_enforcer, "check_policies", no_policies)
    monkeypatch.setattr(httpx, "AsyncClient", client_with_mock)
    connect._remote_sessions.clear()
    return SimpleNamespace(pool=pool, upstream_in_use=upstream_in_use, allowed_setter=access_control)


def test_no_db_connection_held_during_upstream_call(world):
    resp = asyncio.run(connect._handle("tok", FakeRequest(), ""))
    assert resp.status_code == 200
    assert world.upstream_in_use == [0], (
        "a DB connection was still checked out during the upstream call: %r" % world.upstream_in_use
    )


def test_40_concurrent_slow_upstreams_with_pool_30_all_succeed(world):
    async def many():
        return await asyncio.gather(*[connect._handle("tok", FakeRequest(), "") for _ in range(40)],
                                    return_exceptions=True)

    results = asyncio.run(many())
    errors = [r for r in results if isinstance(r, BaseException)]
    assert not errors, "requests failed (pool starvation): %r" % errors[:3]
    assert all(r.status_code == 200 for r in results)
    assert len(world.upstream_in_use) == 40, "only %d of 40 requests reached the upstream" % len(world.upstream_in_use)
    assert world.pool.in_use == 0


def test_non_member_is_still_refused_and_releases_the_connection(world, monkeypatch):
    async def denied(db, user_id, server_id):
        return False

    monkeypatch.setattr(world.allowed_setter, "has_server_access", denied)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(connect._handle("tok", FakeRequest(), ""))
    assert exc.value.status_code == 403
    assert world.upstream_in_use == []
    assert world.pool.in_use == 0
