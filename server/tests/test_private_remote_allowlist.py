# SPDX-License-Identifier: AGPL-3.0-or-later
"""M1-fix (card 335): exact private-remote allowlist for remote MCP servers.

Addresses are RFC 5737 documentation ranges, so no real private address appears in this file.
DNS is replaced by a fake resolver; nothing touches the network.
"""
import ast
import asyncio
import pathlib
import socket

import pytest
from fastapi import HTTPException

from app.core import ssrf

ROOT = pathlib.Path(__file__).resolve().parents[2]  # tests -> server -> repo root

PRIVATE_OK = "192.0.2.10"        # stands in for the one allowlisted private address
PRIVATE_OTHER = "198.51.100.7"   # private, never allowlisted
PUBLIC = "8.8.8.8"
ALLOW = {"192.0.2.10", "arcane.lan.test"}


@pytest.fixture
def dns(monkeypatch):
    table = {}

    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host not in table:
            raise socket.gaierror("no such host in fake resolver")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in table[host]]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    return table


def check(url, allow=ALLOW):
    asyncio.run(ssrf.validate_remote_url(url, allowed_private_hosts=allow))


def assert_rejected(url, allow=ALLOW):
    with pytest.raises(HTTPException) as exc:
        check(url, allow)
    assert exc.value.status_code == 422
    return exc.value.detail


# --- exact allowlist: allowed at create/update and proxy --------------------

def test_exact_allowlisted_ip_passes(dns):
    dns["192.0.2.10"] = [PRIVATE_OK]
    check("http://192.0.2.10:10028/mcp")


def test_exact_allowlisted_hostname_passes(dns):
    dns["arcane.lan.test"] = [PRIVATE_OK]
    check("http://arcane.lan.test:10028/mcp")


# --- everything else stays blocked -------------------------------------------

def test_other_private_ip_rejected(dns):
    dns["198.51.100.7"] = [PRIVATE_OTHER]
    assert_rejected("http://198.51.100.7:10028/mcp")


def test_hostname_resolving_to_other_private_address_rejected(dns):
    dns["other.lan.test"] = [PRIVATE_OTHER]
    assert_rejected("http://other.lan.test:10028/mcp")


def test_empty_allowlist_fails_closed(dns):
    dns["192.0.2.10"] = [PRIVATE_OK]
    assert_rejected("http://192.0.2.10:10028/mcp", allow=set())


def test_metadata_and_loopback_never_pass_with_allowlist(dns):
    dns["169.254.169.254"] = ["169.254.169.254"]
    dns["loopback.test"] = ["127.0.0.1"]
    assert_rejected("http://169.254.169.254/latest/meta-data/")
    assert_rejected("http://loopback.test:10028/mcp")


def test_unresolvable_hostname_fails_closed(dns):
    assert_rejected("http://no-such-host.test/mcp")


def test_rejection_message_does_not_echo_allowlist(dns):
    dns["198.51.100.7"] = [PRIVATE_OTHER]
    detail = assert_rejected("http://198.51.100.7:10028/mcp")
    assert "arcane.lan.test" not in str(detail)
    assert PRIVATE_OK not in str(detail)


# --- DNS rebinding: public at create, private at proxy ----------------------

def test_rebinding_public_at_create_private_at_proxy_fails_closed(dns):
    dns["rebind.test"] = [PUBLIC]
    check("http://rebind.test/mcp")                    # create-time check passes
    dns["rebind.test"] = [PRIVATE_OTHER]               # proxy-time re-resolution
    assert_rejected("http://rebind.test/mcp")


# --- existing public-hostname servers are unaffected -------------------------

def test_public_hostname_unaffected_by_allowlist(dns):
    dns["api.example.com"] = [PUBLIC]
    check("https://api.example.com/mcp", allow=ALLOW)
    check("https://api.example.com/mcp", allow=set())


# --- configuration value ----------------------------------------------------

@pytest.fixture
def cfg_env(monkeypatch):
    # Test-only placeholders for the three required settings; they are not secrets.
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.setenv("SECRET_KEY", "test-only-placeholder")
    monkeypatch.setenv("TOKEN_ENCRYPTION_KEY", "test-only-placeholder")


def test_setting_parses_exact_entries(monkeypatch, cfg_env):
    from app.core.config import Settings

    monkeypatch.setenv("ALLOWED_PRIVATE_REMOTE_HOSTS", " 192.0.2.10 , Arcane.LAN.Test ,, ")
    assert Settings().allowed_private_remote_hosts == {"192.0.2.10", "arcane.lan.test"}


def test_setting_defaults_to_empty(monkeypatch, cfg_env):
    from app.core.config import Settings

    monkeypatch.delenv("ALLOWED_PRIVATE_REMOTE_HOSTS", raising=False)
    assert Settings(_env_file=None).allowed_private_remote_hosts == set()


def test_remote_setting_is_separate_from_webhook_setting(monkeypatch, cfg_env):
    from app.core.config import Settings

    monkeypatch.delenv("ALLOWED_PRIVATE_REMOTE_HOSTS", raising=False)
    monkeypatch.setenv("ALLOWED_PRIVATE_WEBHOOK_HOSTS", "192.0.2.10")
    assert Settings().allowed_private_remote_hosts == set()


# --- wiring: every remote call site passes the REMOTE allowlist -------------

EXPECTED_CALLS = {
    "server/app/api/v1/endpoints/servers.py": 2,        # create, update
    "server/app/api/v1/endpoints/connect.py": 1,        # proxy revalidation
    "server/app/services/mcp_client_oauth.py": 4,       # OAuth discovery paths
}


def _validate_calls(rel):
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
            if name in ("validate_remote_url", "_validate_remote_url"):
                yield node


@pytest.mark.parametrize("rel", sorted(EXPECTED_CALLS))
def test_every_remote_call_site_passes_remote_allowlist(rel):
    calls = list(_validate_calls(rel))
    assert len(calls) == EXPECTED_CALLS[rel], (rel, len(calls))
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords}
        assert "allowed_private_hosts" in kw, (rel, call.lineno)
        value = kw["allowed_private_hosts"]
        assert isinstance(value, ast.Attribute) and value.attr == "allowed_private_remote_hosts", (rel, call.lineno)
