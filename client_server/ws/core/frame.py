"""Generic RPC frame envelope for WebSocket binary messages."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from client_server.ws.core.exceptions import ErrorCode, WsError


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def message_type_str(value: str | Enum) -> str:
    return value.value if isinstance(value, Enum) else str(value)


@dataclass
class RpcFrame:
    """Lightweight wire envelope shared by generic WS RPC services (e.g. sim_service)."""

    message_type: str
    request_id: str
    session_id: str | None = None
    batch_id: str | None = None
    step: int = 0
    sent_at: str = field(default_factory=utc_now_iso)
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.message_type = message_type_str(self.message_type)
        if not self.message_type:
            raise WsError(ErrorCode.INVALID_FRAME, "message_type must not be empty")
        if not isinstance(self.request_id, str) or not self.request_id:
            raise WsError(ErrorCode.INVALID_FRAME, "request_id must not be empty")

    def to_wire_dict(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "message_type": self.message_type,
            "message_id": self.request_id,
            "step": self.step,
            "sent_at": self.sent_at,
            "payload": self.payload,
        }
        if self.session_id is not None:
            wire["session_id"] = self.session_id
        if self.batch_id is not None:
            wire["batch_id"] = self.batch_id
        return wire

    @classmethod
    def from_wire_dict(cls, data: Mapping[str, Any]) -> RpcFrame:
        msg_type = data.get("message_type")
        if msg_type is None or not str(msg_type).strip():
            raise WsError(ErrorCode.INVALID_FRAME, "missing message_type")

        message_id = data.get("message_id")
        if message_id is None or not str(message_id).strip():
            raise WsError(ErrorCode.INVALID_FRAME, "missing message_id")

        payload = data.get("payload")
        if payload is None:
            payload_dict: dict[str, Any] = {}
        elif isinstance(payload, Mapping):
            payload_dict = dict(payload)
        else:
            raise WsError(ErrorCode.INVALID_FRAME, "payload must be a map")

        session_id = data.get("session_id")
        batch_id = data.get("batch_id")
        try:
            step = int(data.get("step", 0))
        except (TypeError, ValueError) as exc:
            raise WsError(ErrorCode.INVALID_FRAME, f"invalid step: {exc}") from exc

        return cls(
            message_type=str(msg_type),
            request_id=str(message_id),
            session_id=str(session_id) if session_id is not None else None,
            batch_id=str(batch_id) if batch_id is not None else None,
            step=step,
            sent_at=str(data.get("sent_at") or utc_now_iso()),
            payload=payload_dict,
        )
