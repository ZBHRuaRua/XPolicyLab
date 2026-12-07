"""Compatibility shim: WsModelClient now lives in ``policy_service.client``."""

from client_server.ws.policy_service.client import WsModelClient

__all__ = ["WsModelClient"]
