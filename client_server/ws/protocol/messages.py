"""Compatibility shim: policy message types now live in ``policy_service.messages``."""

from client_server.ws.policy_service.messages import (
    REQUEST_RESPONSE_PAIRS,
    MessageType,
)

__all__ = ["MessageType", "REQUEST_RESPONSE_PAIRS"]
