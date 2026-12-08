"""Shared WebSocket transport exceptions and error codes."""

from __future__ import annotations

from enum import Enum
from typing import Any


class ErrorCode(str, Enum):
    # Generic / PolicyServer codes (preserved for wire compatibility)
    INVALID_FRAME = "invalid_frame"
    UNKNOWN_MESSAGE_TYPE = "unknown_message_type"
    TIMEOUT = "timeout"
    CALL_FAILED = "call_failed"
    INFER_FAILED = "infer_failed"
    RESET_FAILED = "reset_failed"
    INTERNAL = "internal"

    # SimService domain error codes (aligned with RL env service contract)
    TASK_NOT_FOUND = "TaskNotFound"
    SESSION_NOT_FOUND = "SessionNotFound"
    SLOT_BUSY = "SlotBusy"
    STALE_EPISODE = "StaleEpisode"
    INVALID_ACTION = "InvalidAction"
    SIMULATOR_CRASHED = "SimulatorCrashed"
    ENV_TIMEOUT = "EnvTimeout"
    CAPACITY_EXCEEDED = "CapacityExceeded"
    UNAUTHORIZED = "Unauthorized"
    UNSUPPORTED_OPERATION = "UnsupportedOperation"


class WsError(Exception):
    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


class ServerRestartedError(ConnectionError):
    """The remote server process restarted mid-session.

    A fresh server lost in-memory state (policy hidden state or simulation
    session state) and its request deduplication cache, so continuing would
    silently corrupt results. Raised instead of retrying so callers handle
    the restart explicitly.
    """
