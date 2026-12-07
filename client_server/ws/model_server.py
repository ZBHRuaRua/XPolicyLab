"""Compatibility shim: PolicyServer now lives in ``policy_service.server``."""

from client_server.ws.policy_service.server import (
    PolicyServer,
    PolicyServerConfig,
    _MAX_INFLIGHT_RESPONSES,
    _RESPONSE_CACHE_SIZE,
    _SHUTDOWN_DRAIN_TIMEOUT_S,
    logger,
    main,
)

__all__ = [
    "PolicyServer",
    "PolicyServerConfig",
    "_MAX_INFLIGHT_RESPONSES",
    "_RESPONSE_CACHE_SIZE",
    "_SHUTDOWN_DRAIN_TIMEOUT_S",
    "logger",
    "main",
]

if __name__ == "__main__":
    main()
