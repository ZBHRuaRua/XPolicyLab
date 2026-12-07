"""Compatibility shim: keepalive helpers now live in ``core.keepalive``."""

from client_server.ws.core.keepalive import normalize_ws_ping

__all__ = ["normalize_ws_ping"]
