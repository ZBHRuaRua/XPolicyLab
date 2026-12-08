"""WebSocket message types and error codes for the Simulation Service."""

from __future__ import annotations

from enum import Enum

from client_server.ws.core.exceptions import ErrorCode

SIM_PROTOCOL_VERSION = "1.0"
VALID_SESSION_MODES = ("train", "eval")


class SimMessageType(str, Enum):
    HELLO = "hello"
    HELLO_ACK = "hello_ack"
    CAPABILITIES = "capabilities"
    CAPABILITIES_RESULT = "capabilities_result"
    DESCRIBE_TASK = "describe_task"
    DESCRIBE_TASK_RESULT = "describe_task_result"
    HEALTH = "health"
    HEALTH_RESULT = "health_result"
    CREATE_SESSION = "create_session"
    CREATE_SESSION_RESULT = "create_session_result"
    CLOSE_SESSION = "close_session"
    CLOSE_SESSION_RESULT = "close_session_result"
    RESET = "reset"
    RESET_RESULT = "reset_result"
    STEP = "step"
    STEP_RESULT = "step_result"
    STEP_CHUNK = "step_chunk"
    STEP_CHUNK_RESULT = "step_chunk_result"
    OBSERVE = "observe"
    OBSERVE_RESULT = "observe_result"
    SCORE = "score"
    SCORE_RESULT = "score_result"
    FINISH = "finish"
    FINISH_RESULT = "finish_result"
    ABORT = "abort"
    ABORT_RESULT = "abort_result"
    HEARTBEAT = "heartbeat"
    HEARTBEAT_ACK = "heartbeat_ack"
    CLOSE = "close"
    ERROR = "error"


SIM_REQUEST_RESPONSE_PAIRS: dict[str, str] = {
    SimMessageType.HELLO.value: SimMessageType.HELLO_ACK.value,
    SimMessageType.CAPABILITIES.value: SimMessageType.CAPABILITIES_RESULT.value,
    SimMessageType.DESCRIBE_TASK.value: SimMessageType.DESCRIBE_TASK_RESULT.value,
    SimMessageType.HEALTH.value: SimMessageType.HEALTH_RESULT.value,
    SimMessageType.CREATE_SESSION.value: SimMessageType.CREATE_SESSION_RESULT.value,
    SimMessageType.CLOSE_SESSION.value: SimMessageType.CLOSE_SESSION_RESULT.value,
    SimMessageType.RESET.value: SimMessageType.RESET_RESULT.value,
    SimMessageType.STEP.value: SimMessageType.STEP_RESULT.value,
    SimMessageType.STEP_CHUNK.value: SimMessageType.STEP_CHUNK_RESULT.value,
    SimMessageType.OBSERVE.value: SimMessageType.OBSERVE_RESULT.value,
    SimMessageType.SCORE.value: SimMessageType.SCORE_RESULT.value,
    SimMessageType.FINISH.value: SimMessageType.FINISH_RESULT.value,
    SimMessageType.ABORT.value: SimMessageType.ABORT_RESULT.value,
    SimMessageType.HEARTBEAT.value: SimMessageType.HEARTBEAT_ACK.value,
}

# Convenient namespace for simulation-domain error codes (same enum values as ErrorCode).
SIM_ERROR_CODES = {
    "TaskNotFound": ErrorCode.TASK_NOT_FOUND,
    "SessionNotFound": ErrorCode.SESSION_NOT_FOUND,
    "SlotBusy": ErrorCode.SLOT_BUSY,
    "StaleEpisode": ErrorCode.STALE_EPISODE,
    "InvalidAction": ErrorCode.INVALID_ACTION,
    "SimulatorCrashed": ErrorCode.SIMULATOR_CRASHED,
    "EnvTimeout": ErrorCode.ENV_TIMEOUT,
    "CapacityExceeded": ErrorCode.CAPACITY_EXCEEDED,
    "Unauthorized": ErrorCode.UNAUTHORIZED,
    "UnsupportedOperation": ErrorCode.UNSUPPORTED_OPERATION,
}
