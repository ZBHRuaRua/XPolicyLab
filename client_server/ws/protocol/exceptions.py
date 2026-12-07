"""Compatibility shim: exceptions now live in ``core.exceptions``."""

from client_server.ws.core.exceptions import (
    ErrorCode,
    ServerRestartedError,
    WsError,
)

__all__ = ["ErrorCode", "ServerRestartedError", "WsError"]
