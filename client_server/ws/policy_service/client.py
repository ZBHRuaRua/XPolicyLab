"""Async and synchronous WebSocket policy clients (env -> policy server)."""

from __future__ import annotations

import asyncio
import logging
import math
import sys
from collections.abc import Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import uuid4

import websockets

from client_server.ws.core.codec import encode_frame
from client_server.ws.core.exceptions import (
    ErrorCode,
    ServerRestartedError,
    WsError,
)
from client_server.ws.core.keepalive import normalize_ws_ping
from client_server.ws.core.rpc_client import (
    ClosedDuringConnect as _ClosedDuringConnect,
    WebSocketConnection,
    _BLUE,
    _BOLD,
    _GREEN,
    _RED,
    _RESET,
    _YELLOW,
    compact_exception as _compact_exception,
    default_status_printer,
)
from client_server.ws.core.sync_client import SyncWsLoopRunner
from client_server.ws.policy_service.messages import (
    REQUEST_RESPONSE_PAIRS,
    MessageType,
)
from client_server.ws.policy_service.schemas import Frame, decode_policy_envelope

logger = logging.getLogger(__name__)


def _status(level: str, color: str, message: str) -> None:
    default_status_printer(level, color, message)


def _emit_status(level: str, color: str, message: str) -> None:
    legacy_mod = sys.modules.get("client_server.ws.protocol.client")
    if legacy_mod is not None:
        legacy_fn = getattr(legacy_mod, "_status", None)
        if callable(legacy_fn) and legacy_fn is not _status:
            legacy_fn(level, color, message)
            return
    _status(level, color, message)


def _body_with(
    field_name: str, value: str, extra: Mapping[str, Any] | None
) -> dict[str, Any]:
    body = dict(extra or {})
    if body.get(field_name, value) != value:
        raise ValueError(
            f"payload key {field_name!r}={body[field_name]!r} conflicts with the "
            f"request's {field_name}={value!r}"
        )
    body[field_name] = value
    return body


@dataclass
class PolicyEvalClientConfig:
    url: str
    evaluation_id: str
    connect_timeout_s: float = 30.0
    request_timeout_s: float = 120.0
    handshake_timeout_s: float = 60.0
    max_connect_attempts: int = 180
    connect_retry_delay_s: float = 5.0
    max_connect_seconds: float = 900.0
    close_timeout_s: float = 10.0
    ws_ping_interval_s: float | None = 20.0
    ws_ping_timeout_s: float | None = 20.0
    proxy: str | Literal[True] | None = None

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
class PolicyEvalClient:
    config: PolicyEvalClientConfig
    _ws: WebSocketConnection | None = field(default=None, init=False)
    _recv_task: asyncio.Task[None] | None = field(default=None, init=False)
    _pending: dict[str, asyncio.Future[Frame]] = field(
        default_factory=dict, init=False
    )
    _closed: bool = field(default=False, init=False)
    _evaluation_plan: dict[str, Any] | None = field(default=None, init=False)
    _server_instance_id: str | None = field(default=None, init=False)

    async def _sleep_with_countdown(self, seconds: float, label: str) -> None:
        if seconds <= 0:
            return
        interactive = sys.stdout.isatty()
        if not interactive:
            _emit_status("RECONNECT", _YELLOW, f"{label}; retry in {seconds:g}s")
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
            raise _ClosedDuringConnect(
                "client closed while a connect attempt was in flight"
            )

    async def connect(
        self,
        *,
        handshake: bool = True,
        evaluation_plan: Mapping[str, Any] | dict[str, Any] | None = None,
    ) -> Frame | None:
        if self._ws is not None:
            return None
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
            _emit_status(
                "CONNECTING",
                _BLUE,
                f"websocket policy server {self.config.url} "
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
                _emit_status(
                    "CONNECTED",
                    _GREEN,
                    f"websocket policy server connected: {self.config.url}",
                )
                if handshake:
                    ack = await self.hello(evaluation_plan=evaluation_plan)
                    self._check_server_identity(ack)
                    self._raise_if_closed_during_connect()
                    return ack
                return None
            except (ServerRestartedError, _ClosedDuringConnect):
                await self._reset_connection_state()
                raise
            except Exception as exc:
                last_err = exc
                await self._reset_connection_state()
                if (
                    isinstance(exc, WsError)
                    and exc.code == ErrorCode.INVALID_FRAME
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
                        _compact_exception(exc),
                    )
                    break
                logger.debug("connect attempt %s failed", attempt, exc_info=True)
                _emit_status(
                    "WAITING",
                    _YELLOW,
                    "policy server not ready "
                    f"(attempt {attempt}/{self.config.max_connect_attempts}): "
                    f"{_compact_exception(exc)}",
                )
                await self._sleep_with_countdown(
                    self.config.connect_retry_delay_s,
                    f"reconnecting to {self.config.url}",
                )
        give_up = f"after {attempt} attempts"
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            give_up += f" / {self.config.max_connect_seconds:g}s"
        _emit_status("ERROR", _RED, f"failed to connect to {self.config.url} {give_up}")
        raise ConnectionError(f"failed to connect {give_up}: {last_err}") from last_err

    def _check_server_identity(self, ack: Frame) -> None:
        server_id = ack.payload.get("server_instance_id")
        if not isinstance(server_id, str) or not server_id:
            return
        if self._server_instance_id is None:
            self._server_instance_id = server_id
        elif self._server_instance_id != server_id:
            raise ServerRestartedError(
                "policy server restarted mid-evaluation; the fresh server "
                "lost all model state, so continuing would corrupt results"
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
                    frame = decode_policy_envelope(bytes(raw))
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

    def _dispatch_incoming(self, frame: Frame) -> None:
        if frame.message_type == MessageType.ERROR:
            err = frame.payload
            try:
                code = ErrorCode(err.get("code", ErrorCode.INTERNAL.value))
            except ValueError:
                code = ErrorCode.INTERNAL
            exc = WsError(
                code,
                str(err.get("message", "policy server error")),
                details=err.get("details"),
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
        msg_type: MessageType,
        payload: dict[str, Any],
        *,
        action_case_id: str | None = None,
        trial_id: str | None = None,
        repeat_index: int | None = None,
        step: int = 0,
        timeout_s: float | None = None,
        _reconnect_attempted: bool = False,
        _request_id: str | None = None,
    ) -> Frame:
        expected = REQUEST_RESPONSE_PAIRS.get(msg_type)
        if expected is None and msg_type != MessageType.CLOSE:
            raise ValueError(f"no response pairing for {msg_type}")
        if self._ws is None:
            if self._closed:
                raise RuntimeError("not connected; client is closed")
            if msg_type == MessageType.HELLO:
                raise RuntimeError("not connected; call connect() first")
            if msg_type == MessageType.CLOSE:
                raise RuntimeError("not connected; nothing to close")
            _emit_status(
                "RECONNECT",
                _YELLOW,
                f"connection to {self.config.url} is closed; reconnecting before {msg_type.value}",
            )
            await self.connect(handshake=True, evaluation_plan=self._evaluation_plan)

        request_id = _request_id or str(uuid4())
        frame = Frame(
            message_type=msg_type,
            request_id=request_id,
            evaluation_id=self.config.evaluation_id,
            action_case_id=action_case_id,
            trial_id=trial_id,
            repeat_index=repeat_index,
            step=step,
            payload=payload,
        )
        data = encode_frame(frame)
        if expected is None:
            assert self._ws is not None
            await self._ws.send(data)
            return frame

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Frame] = loop.create_future()
        self._pending[request_id] = fut
        try:
            assert self._ws is not None
            await self._ws.send(data)
        except Exception:
            self._pending.pop(request_id, None)
            if (
                not _reconnect_attempted
                and not self._closed
                and msg_type != MessageType.HELLO
            ):
                _emit_status(
                    "RECONNECT",
                    _YELLOW,
                    f"send failed for {msg_type.value}; reconnecting to {self.config.url}",
                )
                await self._reset_connection_state()
                await self.connect(
                    handshake=True, evaluation_plan=self._evaluation_plan
                )
                return await self.request(
                    msg_type,
                    payload,
                    action_case_id=action_case_id,
                    trial_id=trial_id,
                    repeat_index=repeat_index,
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
            raise WsError(ErrorCode.TIMEOUT, f"timeout waiting for {expected}") from exc
        except asyncio.CancelledError:
            self._pending.pop(request_id, None)
            raise
        except Exception:
            self._pending.pop(request_id, None)
            if (
                self._ws is None
                and not _reconnect_attempted
                and not self._closed
                and msg_type != MessageType.HELLO
            ):
                _emit_status(
                    "RECONNECT",
                    _YELLOW,
                    f"connection dropped while waiting for {msg_type.value}; "
                    f"reconnecting to {self.config.url}",
                )
                await self.connect(
                    handshake=True, evaluation_plan=self._evaluation_plan
                )
                return await self.request(
                    msg_type,
                    payload,
                    action_case_id=action_case_id,
                    trial_id=trial_id,
                    repeat_index=repeat_index,
                    step=step,
                    timeout_s=timeout_s,
                    _reconnect_attempted=True,
                    _request_id=request_id,
                )
            raise
        if expected is not None and response.message_type != expected:
            raise WsError(
                ErrorCode.INVALID_FRAME,
                f"expected {expected.value}, got {response.message_type.value}",
            )
        return response

    async def hello(
        self,
        *,
        evaluation_plan: Mapping[str, Any] | dict[str, Any] | None = None,
    ) -> Frame:
        payload: dict[str, Any] = {}
        if evaluation_plan is not None:
            self._evaluation_plan = dict(evaluation_plan)
            payload["evaluation_plan"] = self._evaluation_plan
        return await self.request(
            MessageType.HELLO, payload, timeout_s=self.config.handshake_timeout_s
        )

    async def prepare_case(
        self,
        action_case_id: str,
        case_meta: dict[str, Any] | None = None,
        *,
        repeat_index: int | None = None,
    ) -> Frame:
        body = _body_with("action_case_id", action_case_id, case_meta)
        return await self.request(
            MessageType.PREPARE_CASE,
            body,
            action_case_id=action_case_id,
            repeat_index=repeat_index,
        )

    async def reset(
        self,
        *,
        trial_id: str,
        action_case_id: str | None = None,
        repeat_index: int | None = None,
    ) -> Frame:
        return await self.request(
            MessageType.RESET,
            {"trial_id": trial_id},
            action_case_id=action_case_id,
            trial_id=trial_id,
            repeat_index=repeat_index,
        )

    async def call(
        self,
        func_name: str,
        obs: Any = None,
        *,
        trial_id: str | None = None,
        action_case_id: str | None = None,
        repeat_index: int | None = None,
        step: int = 0,
    ) -> Frame:
        payload: dict[str, Any] = {"func_name": func_name}
        if obs is not None:
            payload["obs"] = obs
        return await self.request(
            MessageType.CALL,
            payload,
            trial_id=trial_id,
            action_case_id=action_case_id,
            repeat_index=repeat_index,
            step=step,
        )

    async def infer(
        self,
        observation: dict[str, Any],
        *,
        trial_id: str | None = None,
        action_case_id: str | None = None,
        repeat_index: int | None = None,
        step: int = 0,
    ) -> Frame:
        return await self.request(
            MessageType.INFER,
            {"observation": observation},
            trial_id=trial_id,
            action_case_id=action_case_id,
            repeat_index=repeat_index,
            step=step,
        )

    async def trial_end(
        self,
        *,
        trial_id: str,
        result: dict[str, Any] | None = None,
        action_case_id: str | None = None,
        repeat_index: int | None = None,
    ) -> Frame:
        body = _body_with("trial_id", trial_id, result)
        return await self.request(
            MessageType.TRIAL_END,
            body,
            trial_id=trial_id,
            action_case_id=action_case_id,
            repeat_index=repeat_index,
        )

    async def send_close(self, reason: str = "") -> Frame:
        return await self.request(MessageType.CLOSE, {"reason": reason})


class WsModelClient:
    """Synchronous env-side client for the websocket policy protocol."""

    def __init__(
        self,
        *,
        url: str,
        evaluation_id: str,
        trial_id: str,
        action_case_id: str | None = None,
        repeat_index: int | None = None,
        ws_ping_interval_s: float | None = 20.0,
        ws_ping_timeout_s: float | None = 20.0,
        connect_timeout_s: float | None = None,
        handshake_timeout_s: float | None = None,
        request_timeout_s: float | None = None,
        max_connect_attempts: int | None = None,
        connect_retry_delay_s: float | None = None,
        max_connect_seconds: float | None = None,
        close_timeout_s: float | None = None,
        client: Any | None = None,
    ):
        self.action_case_id = action_case_id
        self.trial_id = trial_id
        self.repeat_index = repeat_index
        self._step = 0
        tuning = {
            "connect_timeout_s": connect_timeout_s,
            "handshake_timeout_s": handshake_timeout_s,
            "request_timeout_s": request_timeout_s,
            "max_connect_attempts": max_connect_attempts,
            "connect_retry_delay_s": connect_retry_delay_s,
            "max_connect_seconds": max_connect_seconds,
            "close_timeout_s": close_timeout_s,
        }
        self._client = client or PolicyEvalClient(
            PolicyEvalClientConfig(
                url=url,
                evaluation_id=evaluation_id,
                ws_ping_interval_s=ws_ping_interval_s,
                ws_ping_timeout_s=ws_ping_timeout_s,
                **{k: v for k, v in tuning.items() if v is not None},
            )
        )
        self._runner = SyncWsLoopRunner(thread_name="ws-model-client")
        self._loop = self._runner.loop
        try:
            self._run(self._client.connect(handshake=True))
        except BaseException:
            self._runner.shutdown()
            raise

    def _run(self, coro: Coroutine[Any, Any, Any]) -> Any:
        return self._runner.run(coro)

    def _shutdown_loop(self) -> None:
        self._runner.shutdown()

    def call(self, func_name: str | None = None, obs: Any = None, **kwargs: Any) -> Any:
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(
                f"WsModelClient.call() only accepts func_name and obs; "
                f"unsupported keyword argument(s): {unexpected}. "
                f"For get_action_batch, pass env indices as obs=env_idx_list."
            )

        if func_name == "prepare_case":
            if self.action_case_id is None:
                raise ValueError("prepare_case requires action_case_id")
            response = self._run(
                self._client.prepare_case(
                    self.action_case_id,
                    case_meta=self._dict_payload(func_name, obs),
                    repeat_index=self.repeat_index,
                )
            )
            return response.payload.get("result")

        if func_name == "reset":
            if obs is not None:
                raise TypeError("reset takes no obs payload")
            self._step = 0
            response = self._run(
                self._client.reset(
                    trial_id=self.trial_id,
                    action_case_id=self.action_case_id,
                    repeat_index=self.repeat_index,
                )
            )
            return response.payload.get("result")

        if func_name == "trial_end":
            response = self._run(
                self._client.trial_end(
                    trial_id=self.trial_id,
                    action_case_id=self.action_case_id,
                    result=self._dict_payload(func_name, obs),
                    repeat_index=self.repeat_index,
                )
            )
            return response.payload.get("result")

        if not isinstance(func_name, str) or not func_name or func_name.startswith("_"):
            raise NotImplementedError(f"unsupported websocket model call: {func_name!r}")

        if func_name in {"get_action", "get_action_batch"}:
            self._step += 1

        response = self._run(
            self._client.call(
                func_name,
                obs,
                trial_id=self.trial_id,
                action_case_id=self.action_case_id,
                repeat_index=self.repeat_index,
                step=self._step,
            )
        )
        return response.payload.get("result")

    @staticmethod
    def _dict_payload(func_name: str, obs: Any) -> dict[str, Any]:
        if obs is None:
            return {}
        if not isinstance(obs, dict):
            raise TypeError(
                f"{func_name} payload must be a dict or None, got {type(obs).__name__}"
            )
        return obs

    def close(self) -> None:
        try:
            self._run(self._client.close())
        finally:
            self._runner.shutdown()
