"""Authenticated Streamable HTTP for running the server remotely."""

from __future__ import annotations

import hmac
import os

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send


def build_app(mcp: FastMCP, token: str, allowed_hosts: list[str]) -> ASGIApp:
    """Wrap the MCP endpoint with a bearer check and an open /healthz."""
    if not token:
        raise SystemExit("MCP_AUTH_TOKEN is required for the streamable-http transport")
    expected = f"Bearer {token}".encode()

    mcp.settings.stateless_http = True  # no per-client sessions held in memory
    mcp.settings.json_response = True
    # The SDK trusts only localhost Host headers unless told otherwise.
    mcp.settings.transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=allowed_hosts
    )
    inner = mcp.streamable_http_app()

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            if scope["path"] == "/healthz":
                await PlainTextResponse("ok")(scope, receive, send)
                return
            sent = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(sent, expected):
                response = JSONResponse(
                    {"error": "unauthorized"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await response(scope, receive, send)
                return
        await inner(scope, receive, send)

    return app


def serve(mcp: FastMCP, host: str, port: int) -> None:
    hosts = os.environ.get("MCP_ALLOWED_HOSTS", "localhost:*,127.0.0.1:*")
    app = build_app(
        mcp,
        os.environ.get("MCP_AUTH_TOKEN", "").strip(),
        [h.strip() for h in hosts.split(",") if h.strip()],
    )
    uvicorn.run(app, host=host, port=port, access_log=False)
