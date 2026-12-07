"""Compatibility shim: PolicyEvalClient now lives in ``policy_service.client``."""

from client_server.ws.policy_service.client import (
    PolicyEvalClient,
    PolicyEvalClientConfig,
    WebSocketConnection,
    _status,
)

__all__ = [
    "PolicyEvalClient",
    "PolicyEvalClientConfig",
    "WebSocketConnection",
    "_status",
]
