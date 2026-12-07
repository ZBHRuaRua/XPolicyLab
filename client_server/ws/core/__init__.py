"""Shared WebSocket transport primitives (direction-agnostic)."""

from client_server.ws.core.codec import (
    decode_envelope_as,
    decode_frame,
    decode_rpc_frame,
    encode_frame,
)
from client_server.ws.core.exceptions import (
    ErrorCode,
    ServerRestartedError,
    WsError,
)
from client_server.ws.core.frame import RpcFrame, message_type_str, utc_now_iso
from client_server.ws.core.keepalive import normalize_ws_ping
from client_server.ws.core.rpc_client import (
    ClosedDuringConnect,
    WebSocketConnection,
    WsRpcClient,
    WsRpcClientConfig,
    compact_exception,
    default_status_printer,
)
from client_server.ws.core.rpc_server import (
    WsRpcServer,
    WsRpcServerConfig,
    json_http_response,
)
from client_server.ws.core.sync_client import SyncWsLoopRunner

__all__ = [
    "ClosedDuringConnect",
    "ErrorCode",
    "RpcFrame",
    "ServerRestartedError",
    "SyncWsLoopRunner",
    "WebSocketConnection",
    "WsError",
    "WsRpcClient",
    "WsRpcClientConfig",
    "WsRpcServer",
    "WsRpcServerConfig",
    "compact_exception",
    "decode_envelope_as",
    "decode_frame",
    "decode_rpc_frame",
    "default_status_printer",
    "encode_frame",
    "json_http_response",
    "message_type_str",
    "normalize_ws_ping",
    "utc_now_iso",
]
