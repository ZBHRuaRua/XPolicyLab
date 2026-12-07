"""Compatibility shim: codec now lives in ``core.codec`` and ``policy_service.schemas``."""

from client_server.ws.core.codec import decode_frame, encode_frame
from client_server.ws.policy_service.schemas import (
    decode_policy_envelope as decode_envelope,
)

__all__ = ["decode_envelope", "decode_frame", "encode_frame"]
