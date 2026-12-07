"""Compatibility shim: policy Frame schema now lives in ``policy_service.schemas``."""

from client_server.ws.policy_service.schemas import Frame

__all__ = ["Frame"]
