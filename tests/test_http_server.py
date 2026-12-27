"""Tests for the authenticated HTTP transport."""

import pytest
from starlette.testclient import TestClient

INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    },
}
HEADERS = {"Accept": "application/json, text/event-stream"}


def make_app(token="secret"):
    from mcp.server.fastmcp import FastMCP

    from makelaar_mcp.http_server import build_app

    # A fresh server per app: a session manager can only be started once.
    return build_app(FastMCP("test"), token, ["funda.example"])


def test_refuses_to_start_without_token():
    with pytest.raises(SystemExit):
        make_app(token="")


def test_auth_and_host_checks():
    with TestClient(make_app(), base_url="http://funda.example") as client:
        auth = {**HEADERS, "Authorization": "Bearer secret"}
        assert client.get("/healthz").text == "ok"
        assert client.post("/mcp", json=INIT, headers=HEADERS).status_code == 401
        wrong = {**HEADERS, "Authorization": "Bearer nope"}
        assert client.post("/mcp", json=INIT, headers=wrong).status_code == 401
        evil = {**auth, "Host": "evil.example"}
        assert client.post("/mcp", json=INIT, headers=evil).status_code == 421
        ok = client.post("/mcp", json=INIT, headers=auth)
        assert ok.status_code == 200
        assert ok.json()["result"]["serverInfo"]["name"] == "test"
