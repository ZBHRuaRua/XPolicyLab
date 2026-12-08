"""Generic async WebSocket RPC client with reconnect, dedupe retry, and instance pinning."""

from __future__ import annotations

import asyncio
import logging
import math
import sys
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol
from uuid import uuid4

import websockets

from client_server.ws.core.codec import decode_rpc_frame, encode_frame
from client_server.ws.core.exceptions import (
    ErrorCode,
    ServerRestartedError,
    WsError,
)
from client_server.ws.core.frame import RpcFrame, message_type_str
from client_server.ws.core.keepalive import normalize_ws_ping

logger = logging.getLogger(__name__)

_RED = "\033[31m"
_GREEN = "\033[32m"
_BLUE = "\033[34m"
_YELLOW = "\033[33m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def default_status_printer(level: str, color: str, message: str) -> None:
    print(f"{color}{_BOLD}[{level}]{_RESET} {message}", flush=True)


class ClosedDuringConnect(ConnectionError):
    """close() completed while a connect attempt was mid-flight."""


def compact_exception(exc: BaseException, max_len: int = 180) -> str:
    text = str(exc).replace("\n", " ").strip()
    if not text:
        text = exc.__class__.__name__
    else:
        text = f"{exc.__class__.__name__}: {text}"
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return text


class WebSocketConnection(Protocol):
    async def send(self, message: Any, text: bool | None = None) -> None: ...

    async def close(self) -> None: ...

    def __aiter__(self) -> AsyncIterator[bytes | str]: ...


@dataclass
class WsRpcClientConfig:
    url: str
    connect_timeout_s: float = 30.0
    request_timeout_s: float = 120.0
    handshake_timeout_s: float = 60.0
    max_connect_attempts: int = 60
    connect_retry_delay_s: float = 2.0
    max_connect_seconds: float = 300.0
    close_timeout_s: float = 10.0
    ws_ping_interval_s: float | None = 20.0
    ws_ping_timeout_s: float | None = 20.0
    proxy: str | Literal[True] | None = None
    service_label: str = "websocket rpc server"

    def __post_init__(self) -> None:
        self.ws_ping_interval_s = normalize_ws_ping(
            self.ws_ping_interval_s, field_name="ws_ping_interval_s"
        )
        self.ws_ping_timeout_s = normalize_ws_ping(
            self.ws_ping_timeout_s, field_name="ws_ping_timeout_s"
        )
        for name in (
            "connect_timeout_s",
            "request_timeout_s",
            "handshake_timeout_s",
            "connect_retry_delay_s",
            "max_connect_seconds",
            "close_timeout_s",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"{name} must be a non-negative finite number, got {value!r}"
                )
        if self.max_connect_attempts < 1:
            raise ValueError(
                f"max_connect_attempts must be >= 1, got {self.max_connect_attempts!r}"
            )


@dataclass
class WsRpcClient:
    """Async RPC client over WebSocket using :class:`RpcFrame`.

    Provides connection retry, ``server_instance_id`` restart detection,
    keepalive ping/pong, and dedupe-safe single-retry on mid-flight drop.
    """

    config: WsRpcClientConfig
    request_response_pairs: Mapping[str, str] = field(default_factory=dict)
    hello_type: str = "hello"
    close_type: str = "close"
    error_type: str = "error"
    status_fn: Callable[[str, str, str], None] = default_status_printer
    _ws: WebSocketConnection | None = field(default=None, init=False)
    _recv_task: asyncio.Task[None] | None = field(default=None, init=False)
    _pending: dict[str, asyncio.Future[RpcFrame]] = field(
        default_factory=dict, init=False
    )
    _closed: bool = field(default=False, init=False)
    _hello_payload: dict[str, Any] = field(default_factory=dict, init=False)
    _server_instance_id: str | None = field(default=None, init=False)

    @property
    def server_instance_id(self) -> str | None:
        return self._server_instance_id

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and not self._closed

    async def _sleep_with_countdown(self, seconds: float, label: str) -> None:
        if seconds <= 0:
            return
        interactive = sys.stdout.isatty()
        if not interactive:
            self.status_fn("RECONNECT", _YELLOW, f"{label}; retry in {seconds:g}s")
        remaining = seconds
        while remaining > 0 and not self._closed:
            if interactive:
                print(
                    f"\r{_YELLOW}{_BOLD}[RECONNECT]{_RESET} {label}; retry in {remaining:4.1f}s",
                    end="",
                    flush=True,
                )
            step = min(1.0, remaining)
            await asyncio.sleep(step)
            remaining -= step
        if interactive:
            print("\r" + " " * 96 + "\r", end="", flush=True)

    async def _close_ws(self, ws: WebSocketConnection) -> None:
        try:
            await asyncio.wait_for(ws.close(), timeout=self.config.close_timeout_s)
        except asyncio.TimeoutError:
            logger.warning(
                "websocket close timed out after %ss; abandoning the connection",
                self.config.close_timeout_s,
            )
        except Exception:
            pass

    async def _reset_connection_state(self) -> None:
        ws, recv_task = self._ws, self._recv_task
        self._ws = None
        self._recv_task = None
        if ws is not None:
            self._fail_pending(WsError(ErrorCode.INTERNAL, "connection reset"))
        if recv_task is not None:
            recv_task.cancel()
        if ws is not None:
            await self._close_ws(ws)
        if recv_task is not None:
            try:
                await recv_task
            except BaseException:
                pass

    def _raise_if_closed_during_connect(self) -> None:
        if self._closed:
            raise ClosedDuringConnect(
                "client closed while a connect attempt was in flight"
            )

    async def connect(
        self,
        *,
        handshake: bool = True,
        hello_payload: Mapping[str, Any] | None = None,
    ) -> RpcFrame | None:
        if self._ws is not None:
            return None
        if hello_payload is not None:
            self._hello_payload = dict(hello_payload)
        connect_kwargs: dict[str, Any] = {
            "max_size": None,
            "compression": None,
            "ping_interval": self.config.ws_ping_interval_s,
            "ping_timeout": self.config.ws_ping_timeout_s,
        }
        if self.config.proxy is not None:
            connect_kwargs["proxy"] = self.config.proxy
        last_err: Exception | None = None
        deadline = (
            asyncio.get_running_loop().time() + self.config.max_connect_seconds
            if self.config.max_connect_seconds > 0
            else None
        )
        attempt = 0
        while attempt < self.config.max_connect_attempts:
            attempt += 1
            if self._closed:
                raise ConnectionError("client closed; aborting connect retries")
            self.status_fn(
                "CONNECTING",
                _BLUE,
                f"{self.config.service_label} {self.config.url} "
                f"(attempt {attempt}/{self.config.max_connect_attempts}, "
                f"timeout={self.config.connect_timeout_s:g}s)",
            )
            try:
                self._ws = await asyncio.wait_for(
                    websockets.connect(self.config.url, **connect_kwargs),
                    timeout=self.config.connect_timeout_s,
                )
                self._recv_task = asyncio.create_task(self._recv_loop(self._ws))
                self._raise_if_closed_during_connect()
                logger.info("websocket connected: %s", self.config.url)
                self.status_fn(
                    "CONNECTED",
                    _GREEN,
                    f"{self.config.service_label} connected: {self.config.url}",
                )
                if handshake:
                    ack = await self.hello(payload=self._hello_payload)
                    self._check_server_identity(ack)
                    self._raise_if_closed_during_connect()
                    return ack
                return None
            except (ServerRestartedError, ClosedDuringConnect):
                await self._reset_connection_state()
                raise
            except Exception as exc:
                last_err = exc
                await self._reset_connection_state()
                if (
                    isinstance(exc, WsError)
                    and exc.code in {ErrorCode.INVALID_FRAME, ErrorCode.UNAUTHORIZED}
                    and not exc.details.get("retryable")
                ):
                    raise
                out_of_time = (
                    deadline is not None
                    and asyncio.get_running_loop().time() >= deadline
                )
                if attempt >= self.config.max_connect_attempts or out_of_time:
                    logger.warning(
                        "final connect attempt %s/%s failed: %s",
                        attempt,
                        self.config.max_connect_attempts,
                        compact_exception(exc),
                    )
                    break
                logger.debug("connect attempt %s failed", attempt, exc_info=True)
                self.status_fn(
                    "WAITING",
                    _YELLOW,
                    f"{self.config.service_label} not ready "
                    f"(attempt {attempt}/{self.config.max_connect_attempts}): "
                    f"{compact_exception(exc)}",
                )
                await self._sleep_with_countdown(
                    self.config.connect_retry_delay_s,
                    f"reconnecting to {self.config.url}",
                )
        give_up = f"after {attempt} attempts"
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            give_up += f" / {self.config.max_connect_seconds:g}s"
        self.status_fn(
            "ERROR", _RED, f"failed to connect to {self.config.url} {give_up}"
        )
        raise ConnectionError(f"failed to connect {give_up}: {last_err}") from last_err

    def _check_server_identity(self, ack: RpcFrame) -> None:
        server_id = ack.payload.get("server_instance_id")
        if not isinstance(server_id, str) or not server_id:
            return
        if self._server_instance_id is None:
            self._server_instance_id = server_id
        elif self._server_instance_id != server_id:
            raise ServerRestartedError(
                f"{self.config.service_label} restarted mid-session; the fresh "
                "server lost all in-memory state, so continuing would corrupt results"
            )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ws is not None:
            try:
                await asyncio.wait_for(
                    self.send_close(reason="client closing"), timeout=2.0
                )
            except Exception:
                pass
        self._fail_pending(WsError(ErrorCode.INTERNAL, "client closed"))
        await self._reset_connection_state()

    def _fail_pending(self, exc: BaseException) -> None:
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()

    async def _recv_loop(self, ws: WebSocketConnection) -> None:
        close_exc: BaseException | None = None
        try:
            async for raw in ws:
                if not isinstance(raw, (bytes, bytearray)):
                    continue
                try:
                    frame = decode_rpc_frame(bytes(raw))
                except WsError as exc:
                    logger.error("invalid frame: %s", exc)
                    continue
                self._dispatch_incoming(frame)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.error("recv loop ended: %s", exc)
            close_exc = exc
        finally:
            if self._ws is ws and not self._closed:
                self._ws = None
                self._fail_pending(
                    close_exc or WsError(ErrorCode.INTERNAL, "connection closed")
                )
                await self._close_ws(ws)

    def _dispatch_incoming(self, frame: RpcFrame) -> None:
        if frame.message_type == self.error_type:
            err = frame.payload
            raw_code = err.get("code", ErrorCode.INTERNAL.value)
            details = dict(err.get("details") or {})
            try:
                code = ErrorCode(raw_code)
            except ValueError:
                code = ErrorCode.INTERNAL
                details.setdefault("raw_code", raw_code)
            exc = WsError(
                code,
                str(err.get("message", f"{self.config.service_label} error")),
                details=details,
            )
            fut = self._pending.pop(frame.request_id, None)
            if fut is not None and not fut.done():
                fut.set_exception(exc)
            return

        fut = self._pending.pop(frame.request_id, None)
        if fut is not None and not fut.done():
            fut.set_result(frame)

    async def request(
        self,
        msg_type: str,
        payload: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
        step: int = 0,
        timeout_s: float | None = None,
        _reconnect_attempted: bool = False,
        _request_id: str | None = None,
    ) -> RpcFrame:
        msg_type_val = message_type_str(msg_type)
        expected = self.request_response_pairs.get(msg_type_val)
        if expected is None and msg_type_val != self.close_type:
            raise ValueError(f"no response pairing for {msg_type_val!r}")
        if self._ws is None:
            if self._closed:
                raise RuntimeError("not connected; client is closed")
            if msg_type_val == self.hello_type:
                raise RuntimeError("not connected; call connect() first")
            if msg_type_val == self.close_type:
                raise RuntimeError("not connected; nothing to close")
            self.status_fn(
                "RECONNECT",
                _YELLOW,
                f"connection to {self.config.url} is closed; reconnecting before {msg_type_val}",
            )
            await self.connect(handshake=True)

        request_id = _request_id or str(uuid4())
        frame = RpcFrame(
            message_type=msg_type_val,
            request_id=request_id,
            session_id=session_id,
            batch_id=batch_id,
            step=step,
            payload=dict(payload or {}),
        )
        data = encode_frame(frame)
        if expected is None:
            assert self._ws is not None
            await self._ws.send(data)
            return frame

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[RpcFrame] = loop.create_future()
        self._pending[request_id] = fut
        try:
            assert self._ws is not None
            await self._ws.send(data)
        except Exception:
            self._pending.pop(request_id, None)
            if (
                not _reconnect_attempted
                and not self._closed
                and msg_type_val != self.hello_type
            ):
                self.status_fn(
                    "RECONNECT",
                    _YELLOW,
                    f"send failed for {msg_type_val}; reconnecting to {self.config.url}",
                )
                await self._reset_connection_state()
                await self.connect(handshake=True)
                return await self.request(
                    msg_type_val,
                    payload,
                    session_id=session_id,
                    batch_id=batch_id,
                    step=step,
                    timeout_s=timeout_s,
                    _reconnect_attempted=True,
                    _request_id=request_id,
                )
            raise

        timeout = timeout_s if timeout_s is not None else self.config.request_timeout_s
        try:
            response = await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError as exc:
            self._pending.pop(request_id, None)
            raise WsError(
                ErrorCode.TIMEOUT, f"timeout waiting for {expected}"
            ) from exc
        except asyncio.CancelledError:
            self._pending.pop(request_id, None)
            raise
        except Exception:
            self._pending.pop(request_id, None)
            if (
                self._ws is None
                and not _reconnect_attempted
                and not self._closed
                and msg_type_val != self.hello_type
            ):
                self.status_fn(
                    "RECONNECT",
                    _YELLOW,
                    f"connection dropped while waiting for {msg_type_val}; "
                    f"reconnecting to {self.config.url}",
                )
                await self.connect(handshake=True)
                return await self.request(
                    msg_type_val,
                    payload,
                    session_id=session_id,
                    batch_id=batch_id,
                    step=step,
                    timeout_s=timeout_s,
                    _reconnect_attempted=True,
                    _request_id=request_id,
                )
            raise

        if response.message_type != expected:
            raise WsError(
                ErrorCode.INVALID_FRAME,
                f"expected {expected}, got {response.message_type}",
            )
        return response

    async def hello(self, *, payload: Mapping[str, Any] | None = None) -> RpcFrame:
        return await self.request(
            self.hello_type,
            dict(payload or {}),
            timeout_s=self.config.handshake_timeout_s,
        )

    async def send_close(self, reason: str = "") -> RpcFrame:
        return await self.request(self.close_type, {"reason": reason})
