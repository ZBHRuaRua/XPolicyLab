"""Generic async WebSocket RPC server core.

Provides:
- WebSocket serving with compression disabled (for multi-MB camera frames)
- Optional same-port HTTP probe handling via websockets>=14 ``process_request``
  (e.g. ``/healthz`` and ``/readyz``)
- Request deduplication (``_inflight`` + bounded ``_response_cache`` by count
  and optional byte budget) with shielded execution so dropped connections do
  not double-execute non-idempotent steps
- Pre-encoded byte response fast path (encode once, send & cache the exact bytes)
- Bounded graceful shutdown drain
"""

from __future__ import annotations

import asyncio
import hashlib
import http
import json
import logging
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from client_server.ws.core.codec import decode_frame, decode_rpc_frame, encode_frame
from client_server.ws.core.exceptions import ErrorCode, WsError
from client_server.ws.core.frame import RpcFrame
from client_server.ws.core.keepalive import normalize_ws_ping

logger = logging.getLogger(__name__)


def json_http_response(status: int, body: dict[str, Any]) -> Response:
    """Build a websockets>=14 HTTP JSON response for same-port health probes."""
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    try:
        phrase = http.HTTPStatus(status).phrase
    except ValueError:
        phrase = "OK" if 200 <= status < 300 else "Error"
    headers = Headers(
        [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(raw))),
            ("Cache-Control", "no-store"),
        ]
    )
    return Response(status, phrase, headers, raw)


@dataclass
class WsRpcServerConfig:
    host: str = "0.0.0.0"
    port: int = 19000
    ws_ping_interval_s: float | None = 20.0
    ws_ping_timeout_s: float | None = 20.0
    response_cache_size: int = 16
    response_cache_max_bytes: int | None = 256 * 1024 * 1024
    max_inflight_responses: int = 128
    shutdown_drain_timeout_s: float = 30.0

    def __post_init__(self) -> None:
        self.ws_ping_interval_s = normalize_ws_ping(
            self.ws_ping_interval_s, field_name="ws_ping_interval_s"
        )
        self.ws_ping_timeout_s = normalize_ws_ping(
            self.ws_ping_timeout_s, field_name="ws_ping_timeout_s"
        )
        if self.response_cache_size < 1:
            raise ValueError(
                f"response_cache_size must be >= 1, got {self.response_cache_size!r}"
            )
        if (
            self.response_cache_max_bytes is not None
            and self.response_cache_max_bytes < 1
        ):
            raise ValueError(
                "response_cache_max_bytes must be >= 1 or None, "
                f"got {self.response_cache_max_bytes!r}"
            )
        if self.max_inflight_responses < 1:
            raise ValueError(
                "max_inflight_responses must be >= 1, "
                f"got {self.max_inflight_responses!r}"
            )


DispatchFn = Callable[[RpcFrame], Awaitable[RpcFrame | None]]
HttpRequestHook = Callable[
    [ServerConnection, Request], Awaitable[Response | None] | Response | None
]


@dataclass
class WsRpcServer:
    """Generic WebSocket RPC server using :class:`RpcFrame`."""

    dispatch: DispatchFn
    config: WsRpcServerConfig = field(default_factory=WsRpcServerConfig)
    http_handler: HttpRequestHook | None = None
    on_frame_validate: Callable[[RpcFrame, ServerConnection | None], None] | None = None
    on_disconnect: Callable[[ServerConnection], None] | None = None
    log: logging.Logger = field(default_factory=lambda: logger)
    _server: Server | None = field(default=None, init=False)
    _instance_id: str = field(default_factory=lambda: uuid4().hex, init=False)
    # request_id -> (request fingerprint, encoded response bytes)
    _response_cache: OrderedDict[str, tuple[bytes, bytes]] = field(
        default_factory=OrderedDict, init=False, repr=False
    )
    _response_cache_bytes: int = field(default=0, init=False, repr=False)
    # request_id -> (request fingerprint, task returning encoded bytes or None for CLOSE)
    _inflight: dict[str, tuple[bytes, asyncio.Task[bytes | None]]] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def instance_id(self) -> str:
        return self._instance_id

    @property
    def url(self) -> str:
        port = self.config.port
        if self._server is not None and self._server.sockets:
            port = self._server.sockets[0].getsockname()[1]
        return f"ws://{self.config.host}:{port}"

    @property
    def http_base_url(self) -> str:
        port = self.config.port
        if self._server is not None and self._server.sockets:
            port = self._server.sockets[0].getsockname()[1]
        return f"http://{self.config.host}:{port}"

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await serve(
            self._handle_connection,
            self.config.host,
            self.config.port,
            max_size=None,
            compression=None,
            ping_interval=self.config.ws_ping_interval_s,
            ping_timeout=self.config.ws_ping_timeout_s,
            process_request=self.http_handler,
        )
        self.log.info("websocket rpc server listening on %s", self.url)

    async def stop(self) -> None:
        if self._server is None:
            return
        self._server.close()
        await self._server.wait_closed()
        self._server = None
        inflight = [task for _fp, task in self._inflight.values()]
        if inflight:
            _done, still_running = await asyncio.wait(
                inflight, timeout=self.config.shutdown_drain_timeout_s
            )
            if still_running:
                self.log.warning(
                    "%d rpc call(s) still running %ss after stop(); abandoning them",
                    len(still_running),
                    self.config.shutdown_drain_timeout_s,
                )

    async def serve_forever(self) -> None:
        await self.start()
        assert self._server is not None
        try:
            await self._server.serve_forever()
        finally:
            await self.stop()

    @staticmethod
    def _request_fingerprint(frame: RpcFrame) -> bytes:
        wire = frame.to_wire_dict()
        wire.pop("sent_at", None)
        return hashlib.sha256(encode_frame(wire)).digest()

    def _cache_response_bytes(
        self, request_id: str, fingerprint: bytes, encoded: bytes
    ) -> None:
        cache = self._response_cache
        prev = cache.pop(request_id, None)
        if prev is not None:
            self._response_cache_bytes -= len(prev[1])
        cache[request_id] = (fingerprint, encoded)
        self._response_cache_bytes += len(encoded)
        cache.move_to_end(request_id)
        max_bytes = self.config.response_cache_max_bytes
        while len(cache) > self.config.response_cache_size or (
            max_bytes is not None
            and len(cache) > 1
            and self._response_cache_bytes > max_bytes
        ):
            _old_id, (_old_fp, old_bytes) = cache.popitem(last=False)
            self._response_cache_bytes -= len(old_bytes)

    def reply(
        self,
        frame: RpcFrame,
        message_type: str,
        payload: dict[str, Any] | None = None,
    ) -> RpcFrame:
        return RpcFrame(
            message_type=message_type,
            request_id=frame.request_id,
            session_id=frame.session_id,
            batch_id=frame.batch_id,
            step=frame.step,
            payload=payload or {},
        )

    def error_reply(
        self,
        frame: RpcFrame,
        code: ErrorCode,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> RpcFrame:
        return self.reply(
            frame,
            "error",
            {
                "code": code.value,
                "message": message,
                "details": details or {},
            },
        )

    def _reused_id_error(self, frame: RpcFrame) -> bytes:
        self.log.error(
            "request_id %s reused with different content or context", frame.request_id
        )
        return encode_frame(
            self.error_reply(
                frame,
                ErrorCode.INVALID_FRAME,
                "request_id already used with different request content or context; "
                "request ids must be unique per request",
            )
        )

    async def process_frame(self, frame: RpcFrame) -> RpcFrame | None:
        encoded = await self.process_frame_bytes(frame)
        if encoded is None:
            return None
        return decode_rpc_frame(encoded)

    async def process_frame_bytes(
        self, frame: RpcFrame, websocket: ServerConnection | None = None
    ) -> bytes | None:
        try:
            if self.on_frame_validate is not None:
                self.on_frame_validate(frame, websocket)
            fingerprint = self._request_fingerprint(frame)
        except WsError as exc:
            return encode_frame(
                self.error_reply(frame, exc.code, exc.message, exc.details)
            )

        cached = self._response_cache.get(frame.request_id)
        if cached is not None:
            original_fp, encoded = cached
            if original_fp != fingerprint:
                return self._reused_id_error(frame)
            self._response_cache.move_to_end(frame.request_id)
            self.log.info(
                "duplicate request %s (%s); replaying cached response",
                frame.request_id,
                frame.message_type,
            )
            return encoded

        return await self._execute_once(frame, fingerprint)

    async def _execute_once(
        self, frame: RpcFrame, fingerprint: bytes
    ) -> bytes | None:
        entry = self._inflight.get(frame.request_id)
        if entry is not None:
            original_fp, task = entry
            if original_fp != fingerprint:
                return self._reused_id_error(frame)
            self.log.info(
                "request %s (%s) already in flight; awaiting its result",
                frame.request_id,
                frame.message_type,
            )
        else:
            task = asyncio.create_task(self._execute_frame(frame, fingerprint))
            self._inflight[frame.request_id] = (fingerprint, task)
            task.add_done_callback(
                lambda _t, rid=frame.request_id: self._inflight.pop(rid, None)
            )
        return await asyncio.shield(task)

    async def _execute_frame(
        self, frame: RpcFrame, fingerprint: bytes
    ) -> bytes | None:
        try:
            response = await self.dispatch(frame)
        except WsError as exc:
            self.log.error(
                "rpc server %s request failed [%s]: %s",
                frame.message_type,
                exc.code.value,
                exc.message,
                exc_info=exc.__cause__ is not None,
            )
            response = self.error_reply(frame, exc.code, exc.message, exc.details)
        except Exception as exc:
            self.log.exception("rpc server %s request failed", frame.message_type)
            response = self.error_reply(frame, ErrorCode.INTERNAL, str(exc))

        if response is None:
            return None

        try:
            encoded = encode_frame(response)
        except Exception as exc:
            self.log.exception("rpc server response is not serializable")
            response = self.error_reply(
                frame,
                ErrorCode.INTERNAL,
                f"response is not msgpack-serializable: {exc}",
            )
            encoded = encode_frame(response)

        self._cache_response_bytes(frame.request_id, fingerprint, encoded)
        return encoded

    async def _handle_connection(self, websocket: ServerConnection) -> None:
        send_lock = asyncio.Lock()
        pending: set[asyncio.Task[None]] = set()

        async def respond(frame: RpcFrame) -> None:
            try:
                encoded = await self.process_frame_bytes(frame, websocket)
                if encoded is None:
                    await websocket.close()
                    return
                async with send_lock:
                    await websocket.send(encoded)
            except asyncio.CancelledError:
                raise
            except ConnectionClosed as exc:
                self.log.warning("response undeliverable, client gone: %s", exc)
            except Exception:
                self.log.exception("failed to send rpc server response")

        try:
            async for raw in websocket:
                if not isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    frame = decode_rpc_frame(bytes(raw))
                except WsError as exc:
                    self.log.error("invalid request frame: %s", exc)
                    await self._reject_invalid_frame(
                        websocket, send_lock, bytes(raw), exc
                    )
                    continue
                if len(pending) >= self.config.max_inflight_responses:
                    await respond(frame)
                    continue
                task = asyncio.create_task(respond(frame))
                pending.add(task)
                task.add_done_callback(pending.discard)
        except ConnectionClosed:
            self.log.debug("rpc client disconnected")
        finally:
            if self.on_disconnect is not None:
                try:
                    self.on_disconnect(websocket)
                except Exception:
                    self.log.exception("on_disconnect hook failed")
            if pending:
                _done, still_running = await asyncio.wait(
                    pending, timeout=self.config.shutdown_drain_timeout_s
                )
                for task in still_running:
                    task.cancel()

    async def _reject_invalid_frame(
        self,
        websocket: ServerConnection,
        send_lock: asyncio.Lock,
        raw: bytes,
        exc: WsError,
    ) -> None:
        try:
            wire = decode_frame(raw)
            message_id = wire.get("message_id")
            if message_id is None:
                return
            error = RpcFrame(
                message_type="error",
                request_id=str(message_id),
                session_id=(
                    str(wire["session_id"])
                    if wire.get("session_id") is not None
                    else None
                ),
                payload={
                    "code": exc.code.value,
                    "message": exc.message,
                    "details": exc.details,
                },
            )
            data = encode_frame(error)
        except Exception:
            return
        try:
            async with send_lock:
                await websocket.send(data)
        except Exception:
            self.log.debug("failed to send invalid-frame error reply", exc_info=True)
