"""WebSocket simulation server (runs inside the simulator container)."""

from __future__ import annotations

import asyncio
import hmac
import inspect
import logging
import signal
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from websockets.asyncio.server import ServerConnection
from websockets.datastructures import Headers
from websockets.http11 import Request, Response

from client_server.ws.core.exceptions import ErrorCode, WsError
from client_server.ws.core.frame import RpcFrame, message_type_str
from client_server.ws.core.keepalive import normalize_ws_ping
from client_server.ws.core.rpc_server import (
    WsRpcServer,
    WsRpcServerConfig,
    json_http_response,
)
from client_server.ws.sim_service.dispatcher import MainThreadDispatcher
from client_server.ws.sim_service.messages import (
    SIM_PROTOCOL_VERSION,
    VALID_SESSION_MODES,
    SimMessageType,
)
from client_server.ws.sim_service.protocol import SimEnvHandler

logger = logging.getLogger(__name__)

_ALWAYS_ALLOWED_METHODS = frozenset(
    {
        SimMessageType.HELLO.value,
        SimMessageType.HEARTBEAT.value,
        SimMessageType.HEALTH.value,
        SimMessageType.CLOSE.value,
    }
)
_PRE_AUTH_METHODS = frozenset(
    {
        SimMessageType.HELLO.value,
        SimMessageType.HEARTBEAT.value,
        SimMessageType.CLOSE.value,
    }
)


def _sanitize_eval_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a step/observe payload with reward signals removed."""
    cleaned = {
        k: v
        for k, v in payload.items()
        if k not in ("rewards", "chunk_rewards", "reward_breakdown")
    }
    infos = cleaned.get("infos")
    if isinstance(infos, list):
        cleaned["infos"] = [
            {
                ik: iv
                for ik, iv in info.items()
                if ik not in ("final_reward_breakdown", "reward_breakdown")
            }
            if isinstance(info, dict)
            else info
            for info in infos
        ]
    return cleaned


@dataclass
class SimServerConfig:
    host: str = "0.0.0.0"
    port: int = 19100
    ws_ping_interval_s: float | None = 20.0
    ws_ping_timeout_s: float | None = 20.0
    # Sim responses carry multi-MB camera observations; keep a small replay
    # window capped by both entry count and memory budget (always >= 1 entry).
    response_cache_size: int = 4
    response_cache_max_bytes: int | None = 256 * 1024 * 1024
    max_inflight_responses: int = 64
    shutdown_drain_timeout_s: float = 30.0
    server_name: str = "xpolicylab_sim_server"
    # Unified train/eval controls:
    # - In ``eval`` sessions, strip reward signals from step/step_chunk/observe
    #   responses so candidates cannot probe rewards mid-episode.
    # - Optional bearer auth_token checked on HELLO (and per-frame when no socket).
    # - Optional method allowlist for restricted Exam Gateway deployments.
    strip_rewards_in_eval: bool = True
    auth_token: str | None = None
    allowed_methods: tuple[str, ...] | None = None
    max_tracked_session_modes: int = 4096

    def __post_init__(self) -> None:
        self.ws_ping_interval_s = normalize_ws_ping(
            self.ws_ping_interval_s, field_name="ws_ping_interval_s"
        )
        self.ws_ping_timeout_s = normalize_ws_ping(
            self.ws_ping_timeout_s, field_name="ws_ping_timeout_s"
        )
        if self.allowed_methods is not None:
            self.allowed_methods = tuple(
                message_type_str(m) for m in self.allowed_methods
            )
        if self.max_tracked_session_modes < 1:
            raise ValueError(
                "max_tracked_session_modes must be >= 1, "
                f"got {self.max_tracked_session_modes!r}"
            )


@dataclass
class SimWsServer:
    """WebSocket + same-port HTTP probe server wrapping a :class:`SimEnvHandler`.

    Supports two execution modes:
    - Production main-thread mode (``serve_forever_main_thread``): asyncio WS
      server runs in a background daemon thread while all simulator calls execute
      strictly on the Python main thread via :class:`MainThreadDispatcher`.
    - Async mode (``start`` / ``stop`` / ``serve_forever``): runs directly on
      the caller's asyncio loop (useful for tests or non-thread-affine engines).
    """

    handler: SimEnvHandler
    config: SimServerConfig = field(default_factory=SimServerConfig)
    dispatcher: MainThreadDispatcher | None = None
    auth_hook: Callable[[RpcFrame, ServerConnection | None], None] | None = None
    _rpc: WsRpcServer = field(init=False, repr=False)
    _sim_lock: asyncio.Lock | None = field(default=None, init=False, repr=False)
    _session_modes: OrderedDict[str, str] = field(
        default_factory=OrderedDict, init=False, repr=False
    )
    _authed_connections: set[int] = field(default_factory=set, init=False, repr=False)
    _started_at: float = field(default_factory=time.monotonic, init=False)
    _bg_loop: asyncio.AbstractEventLoop | None = field(
        default=None, init=False, repr=False
    )
    _bg_thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _bg_stop_event: asyncio.Event | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rpc = WsRpcServer(
            dispatch=self._dispatch_frame,
            config=WsRpcServerConfig(
                host=self.config.host,
                port=self.config.port,
                ws_ping_interval_s=self.config.ws_ping_interval_s,
                ws_ping_timeout_s=self.config.ws_ping_timeout_s,
                response_cache_size=self.config.response_cache_size,
                response_cache_max_bytes=self.config.response_cache_max_bytes,
                max_inflight_responses=self.config.max_inflight_responses,
                shutdown_drain_timeout_s=self.config.shutdown_drain_timeout_s,
            ),
            http_handler=self._handle_http_request,
            on_frame_validate=self._validate_incoming_frame,
            on_disconnect=self._on_disconnect,
            log=logger,
        )

    def _check_static_token(self, token: Any) -> bool:
        expected = self.config.auth_token
        if expected is None:
            return True
        return isinstance(token, str) and hmac.compare_digest(token, expected)

    def _validate_incoming_frame(
        self, frame: RpcFrame, websocket: ServerConnection | None
    ) -> None:
        mtype = frame.message_type
        if self.config.auth_token is not None:
            if mtype == SimMessageType.HELLO.value:
                if not self._check_static_token(frame.payload.get("auth_token")):
                    raise WsError(
                        ErrorCode.UNAUTHORIZED, "invalid or missing auth_token"
                    )
                if websocket is not None:
                    self._authed_connections.add(id(websocket))
            elif mtype not in _PRE_AUTH_METHODS:
                conn_authed = (
                    websocket is not None and id(websocket) in self._authed_connections
                )
                if not conn_authed and not self._check_static_token(
                    frame.payload.get("auth_token")
                ):
                    raise WsError(
                        ErrorCode.UNAUTHORIZED,
                        "connection not authenticated; send HELLO with valid auth_token",
                    )

        if self.auth_hook is not None:
            self.auth_hook(frame, websocket)

        if self.config.allowed_methods is not None:
            permitted = _ALWAYS_ALLOWED_METHODS | set(self.config.allowed_methods)
            if mtype not in permitted:
                raise WsError(
                    ErrorCode.UNAUTHORIZED,
                    f"method {mtype!r} is not permitted on this endpoint",
                )

    def _on_disconnect(self, websocket: ServerConnection) -> None:
        self._authed_connections.discard(id(websocket))

    def _touch_session(self, session_id: str) -> None:
        if session_id in self._session_modes:
            self._session_modes.move_to_end(session_id)

    def _record_session_mode(
        self,
        session_id: str,
        mode: str,
        create_result: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(create_result, Mapping):
            for key in ("closed_session_id", "replaced_session_id"):
                closed_sid = create_result.get(key)
                if isinstance(closed_sid, str) and closed_sid != session_id:
                    self._session_modes.pop(closed_sid, None)
            closed_many = create_result.get("closed_session_ids")
            if isinstance(closed_many, (list, tuple, set)):
                for closed_sid in closed_many:
                    if isinstance(closed_sid, str) and closed_sid != session_id:
                        self._session_modes.pop(closed_sid, None)

        if hasattr(self.handler, "get_health"):
            try:
                health = self.handler.get_health() or {}
            except Exception:
                health = {}
            active_many = health.get("active_session_ids")
            if isinstance(active_many, (list, tuple, set)):
                alive = {str(s) for s in active_many} | {session_id}
                for stale_sid in [s for s in self._session_modes if s not in alive]:
                    self._session_modes.pop(stale_sid, None)

        self._session_modes[session_id] = mode
        self._session_modes.move_to_end(session_id)
        while len(self._session_modes) > self.config.max_tracked_session_modes:
            self._session_modes.popitem(last=False)

    def _is_eval_session(self, session_id: str) -> bool:
        get_mode = getattr(self.handler, "get_session_mode", None)
        if callable(get_mode):
            handler_mode = get_mode(session_id)
            if handler_mode is not None:
                return str(handler_mode) == "eval"
        self._touch_session(session_id)
        return self._session_modes.get(session_id) == "eval"

    @property
    def instance_id(self) -> str:
        return self._rpc.instance_id

    @property
    def url(self) -> str:
        return self._rpc.url

    @property
    def http_base_url(self) -> str:
        return self._rpc.http_base_url

    def _get_sim_lock(self) -> asyncio.Lock:
        if self._sim_lock is None:
            self._sim_lock = asyncio.Lock()
        return self._sim_lock

    def _build_health_payload(self) -> dict[str, Any]:
        raw = self.handler.get_health() if hasattr(self.handler, "get_health") else {}
        payload = dict(raw or {})
        status = str(payload.get("status", "ready"))
        ok = bool(payload.get("ok", status != "crashed"))
        ready = bool(payload.get("ready", ok and status in {"ready", "busy"}))
        payload["ok"] = ok
        payload["ready"] = ready
        payload["status"] = status
        payload["server_instance_id"] = self.instance_id
        payload["protocol_version"] = SIM_PROTOCOL_VERSION
        payload["uptime_s"] = round(time.monotonic() - self._started_at, 3)
        return payload

    def _handle_http_request(
        self, _connection: ServerConnection, request: Request
    ) -> Response | None:
        """Serve ``/healthz``, ``/readyz``, and plain HTTP browser hits on the I/O thread."""
        path = urlsplit(request.path).path
        if path == "/healthz":
            health = self._build_health_payload()
            status = 200 if health["ok"] else 503
            return json_http_response(status, health)
        if path == "/readyz":
            health = self._build_health_payload()
            status = 200 if (health["ok"] and health["ready"]) else 503
            return json_http_response(status, health)
        if path == "/favicon.ico":
            return Response(204, "No Content", Headers([]), b"")
        upgrade = (request.headers.get("Upgrade") or "").lower()
        if upgrade != "websocket":
            if path in ("", "/"):
                return json_http_response(
                    200,
                    {
                        "service": self.config.server_name,
                        "protocol_version": SIM_PROTOCOL_VERSION,
                        "ws_url": self.url,
                        "endpoints": {
                            "healthz": "/healthz",
                            "readyz": "/readyz",
                        },
                        "health": self._build_health_payload(),
                    },
                )
            return json_http_response(
                404,
                {
                    "error": "not_found",
                    "path": path,
                    "hint": "Connect with a WebSocket client (SimClient) or query /healthz and /readyz.",
                },
            )
        return None

    async def _call_sim(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Invoke a stateful handler method serialized on the sim owner thread."""
        async with self._get_sim_lock():
            if self.dispatcher is not None:
                return await self.dispatcher.run_async(fn, *args, **kwargs)
            if inspect.iscoroutinefunction(fn):
                return await fn(*args, **kwargs)
            result = fn(*args, **kwargs)
            if inspect.isawaitable(result):
                return await result
            return result

    @staticmethod
    def _require_session_id(frame: RpcFrame) -> str:
        sid = frame.payload.get("session_id") or frame.session_id
        if not isinstance(sid, str) or not sid.strip():
            raise WsError(
                ErrorCode.SESSION_NOT_FOUND,
                f"{frame.message_type} requires a non-empty session_id",
            )
        return sid

    @staticmethod
    def _optional_batch_id(frame: RpcFrame) -> str | None:
        bid = frame.payload.get("batch_id")
        if bid is None:
            bid = frame.batch_id
        return str(bid) if bid is not None else None

    async def _dispatch_frame(self, frame: RpcFrame) -> RpcFrame | None:
        mtype = frame.message_type

        if mtype == SimMessageType.HELLO.value:
            return self._rpc.reply(
                frame,
                SimMessageType.HELLO_ACK.value,
                {
                    "ok": True,
                    "server": self.config.server_name,
                    "protocol_version": SIM_PROTOCOL_VERSION,
                    "server_instance_id": self.instance_id,
                },
            )

        if mtype == SimMessageType.HEARTBEAT.value:
            return self._rpc.reply(
                frame, SimMessageType.HEARTBEAT_ACK.value, {"ok": True}
            )

        if mtype == SimMessageType.HEALTH.value:
            return self._rpc.reply(
                frame,
                SimMessageType.HEALTH_RESULT.value,
                self._build_health_payload(),
            )

        if mtype == SimMessageType.CAPABILITIES.value:
            caps = dict(self.handler.get_capabilities() or {})
            caps.setdefault("protocol_version", SIM_PROTOCOL_VERSION)
            caps.setdefault(
                "supports_observe", callable(getattr(self.handler, "observe", None))
            )
            caps.setdefault("supported_session_modes", list(VALID_SESSION_MODES))
            caps["server_instance_id"] = self.instance_id
            return self._rpc.reply(
                frame, SimMessageType.CAPABILITIES_RESULT.value, caps
            )

        if mtype == SimMessageType.DESCRIBE_TASK.value:
            task_name = frame.payload.get("task_name")
            if not isinstance(task_name, str) or not task_name.strip():
                raise WsError(
                    ErrorCode.INVALID_FRAME,
                    "describe_task requires a non-empty task_name",
                )
            env_cfg_type = frame.payload.get("env_cfg_type")
            if getattr(self.handler, "describe_task_on_main_thread", False):
                info = await self._call_sim(
                    self.handler.describe_task, task_name, env_cfg_type
                )
            else:
                info = await asyncio.to_thread(
                    self.handler.describe_task, task_name, env_cfg_type
                )
            return self._rpc.reply(
                frame, SimMessageType.DESCRIBE_TASK_RESULT.value, dict(info)
            )

        if mtype == SimMessageType.CREATE_SESSION.value:
            params = dict(frame.payload)
            mode = str(params.get("mode", "train"))
            if mode not in VALID_SESSION_MODES:
                raise WsError(
                    ErrorCode.INVALID_FRAME,
                    f"unsupported session mode {mode!r}; expected one of {VALID_SESSION_MODES}",
                )
            params["mode"] = mode
            start = time.perf_counter()
            res = dict(await self._call_sim(self.handler.create_session, params))
            res.setdefault("mode", mode)
            res.setdefault("latency_ms", (time.perf_counter() - start) * 1000.0)
            reply = self._rpc.reply(
                frame, SimMessageType.CREATE_SESSION_RESULT.value, res
            )
            if "session_id" in res:
                sid = str(res["session_id"])
                reply.session_id = sid
                self._record_session_mode(sid, str(res["mode"]), res)
            return reply

        if mtype == SimMessageType.CLOSE_SESSION.value:
            sid = self._require_session_id(frame)
            res = dict(await self._call_sim(self.handler.close_session, sid))
            self._session_modes.pop(sid, None)
            res.setdefault("ok", True)
            res.setdefault("session_id", sid)
            return self._rpc.reply(
                frame, SimMessageType.CLOSE_SESSION_RESULT.value, res
            )

        if mtype == SimMessageType.RESET.value:
            sid = self._require_session_id(frame)
            self._touch_session(sid)
            params = dict(frame.payload)
            params.pop("session_id", None)
            start = time.perf_counter()
            res = dict(await self._call_sim(self.handler.reset, sid, params))
            res.setdefault("latency_ms", (time.perf_counter() - start) * 1000.0)
            reply = self._rpc.reply(frame, SimMessageType.RESET_RESULT.value, res)
            reply.session_id = sid
            if "batch_id" in res and res["batch_id"] is not None:
                reply.batch_id = str(res["batch_id"])
            return reply

        if mtype == SimMessageType.STEP.value:
            sid = self._require_session_id(frame)
            if "actions" not in frame.payload:
                raise WsError(ErrorCode.INVALID_ACTION, "step payload missing 'actions'")
            batch_id = self._optional_batch_id(frame)
            start = time.perf_counter()
            res = dict(
                await self._call_sim(
                    self.handler.step,
                    sid,
                    frame.payload["actions"],
                    batch_id=batch_id,
                )
            )
            if self.config.strip_rewards_in_eval and self._is_eval_session(sid):
                res = _sanitize_eval_payload(res)
            res.setdefault("latency_ms", (time.perf_counter() - start) * 1000.0)
            reply = self._rpc.reply(frame, SimMessageType.STEP_RESULT.value, res)
            reply.session_id = sid
            if "batch_id" in res and res["batch_id"] is not None:
                reply.batch_id = str(res["batch_id"])
            return reply

        if mtype == SimMessageType.STEP_CHUNK.value:
            sid = self._require_session_id(frame)
            if "action_chunks" not in frame.payload:
                raise WsError(
                    ErrorCode.INVALID_ACTION,
                    "step_chunk payload missing 'action_chunks'",
                )
            batch_id = self._optional_batch_id(frame)
            return_intermediate_obs = bool(
                frame.payload.get("return_intermediate_obs", False)
            )
            start = time.perf_counter()
            res = dict(
                await self._call_sim(
                    self.handler.step_chunk,
                    sid,
                    frame.payload["action_chunks"],
                    batch_id=batch_id,
                    return_intermediate_obs=return_intermediate_obs,
                )
            )
            if self.config.strip_rewards_in_eval and self._is_eval_session(sid):
                res = _sanitize_eval_payload(res)
            res.setdefault("latency_ms", (time.perf_counter() - start) * 1000.0)
            reply = self._rpc.reply(
                frame, SimMessageType.STEP_CHUNK_RESULT.value, res
            )
            reply.session_id = sid
            if "batch_id" in res and res["batch_id"] is not None:
                reply.batch_id = str(res["batch_id"])
            return reply

        if mtype == SimMessageType.OBSERVE.value:
            observe_fn = getattr(self.handler, "observe", None)
            if not callable(observe_fn):
                raise WsError(
                    ErrorCode.UNSUPPORTED_OPERATION,
                    "this simulation server does not implement observe()",
                )
            sid = self._require_session_id(frame)
            batch_id = self._optional_batch_id(frame)
            raw_env_ids = frame.payload.get("env_ids")
            env_ids: list[int] | None = None
            if raw_env_ids is not None:
                if not isinstance(raw_env_ids, (list, tuple)) or any(
                    isinstance(i, bool) or not isinstance(i, int) for i in raw_env_ids
                ):
                    raise WsError(
                        ErrorCode.INVALID_FRAME,
                        f"observe env_ids must be a list of ints, got {raw_env_ids!r}",
                    )
                env_ids = [int(i) for i in raw_env_ids]
            start = time.perf_counter()
            if inspect.iscoroutinefunction(observe_fn):
                raw_res = await observe_fn(sid, batch_id=batch_id, env_ids=env_ids)
            elif getattr(self.handler, "observe_in_thread", True):
                raw_res = await asyncio.to_thread(
                    observe_fn, sid, batch_id=batch_id, env_ids=env_ids
                )
            else:
                raw_res = observe_fn(sid, batch_id=batch_id, env_ids=env_ids)
                if inspect.isawaitable(raw_res):
                    raw_res = await raw_res
            res = dict(raw_res)
            if self.config.strip_rewards_in_eval and self._is_eval_session(sid):
                res = _sanitize_eval_payload(res)
            res.setdefault("session_id", sid)
            res.setdefault("latency_ms", (time.perf_counter() - start) * 1000.0)
            reply = self._rpc.reply(frame, SimMessageType.OBSERVE_RESULT.value, res)
            reply.session_id = sid
            if "batch_id" in res and res["batch_id"] is not None:
                reply.batch_id = str(res["batch_id"])
            return reply

        if mtype == SimMessageType.SCORE.value:
            sid = self._require_session_id(frame)
            batch_id = self._optional_batch_id(frame)
            final_check = bool(frame.payload.get("final_check", False))
            res = dict(
                await self._call_sim(
                    self.handler.score,
                    sid,
                    batch_id=batch_id,
                    final_check=final_check,
                )
            )
            return self._rpc.reply(frame, SimMessageType.SCORE_RESULT.value, res)

        if mtype == SimMessageType.FINISH.value:
            sid = self._require_session_id(frame)
            batch_id = self._optional_batch_id(frame)
            res = dict(
                await self._call_sim(
                    self.handler.finish,
                    sid,
                    batch_id=batch_id,
                )
            )
            return self._rpc.reply(frame, SimMessageType.FINISH_RESULT.value, res)

        if mtype == SimMessageType.ABORT.value:
            sid = self._require_session_id(frame)
            batch_id = self._optional_batch_id(frame)
            reason = str(frame.payload.get("reason", ""))
            res = dict(
                await self._call_sim(
                    self.handler.abort,
                    sid,
                    batch_id=batch_id,
                    reason=reason,
                )
            )
            return self._rpc.reply(frame, SimMessageType.ABORT_RESULT.value, res)

        if mtype == SimMessageType.CLOSE.value:
            return None

        raise WsError(
            ErrorCode.UNKNOWN_MESSAGE_TYPE,
            f"unsupported sim request type: {mtype!r}",
        )

    async def process_frame(self, frame: RpcFrame) -> RpcFrame | None:
        return await self._rpc.process_frame(frame)

    async def start(self) -> None:
        self._sim_lock = asyncio.Lock()
        await self._rpc.start()

    async def stop(self) -> None:
        await self._rpc.stop()

    async def serve_forever(self) -> None:
        self._sim_lock = asyncio.Lock()
        await self._rpc.serve_forever()

    def request_stop(self) -> None:
        """Thread-safe trigger to shut down ``serve_forever_main_thread``."""
        if self._bg_loop is not None and self._bg_stop_event is not None:
            try:
                self._bg_loop.call_soon_threadsafe(self._bg_stop_event.set)
            except RuntimeError:
                pass
        if self.dispatcher is not None:
            self.dispatcher.stop()

    def serve_forever_main_thread(
        self,
        *,
        install_signal_handlers: bool = True,
        on_ready: Any | None = None,
    ) -> None:
        """Start WS I/O on a background thread and run simulator work on THIS thread.

        Call this from the Python main thread after initializing Isaac Sim / OVRTX.
        """
        if self.dispatcher is None:
            self.dispatcher = MainThreadDispatcher()

        started_evt = threading.Event()
        startup_error: list[BaseException] = []

        def _io_thread_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._bg_loop = loop
            self._sim_lock = asyncio.Lock()
            stop_evt = asyncio.Event()
            self._bg_stop_event = stop_evt

            async def _runner() -> None:
                try:
                    await self._rpc.start()
                except BaseException as exc:
                    startup_error.append(exc)
                    started_evt.set()
                    return
                started_evt.set()
                try:
                    await stop_evt.wait()
                finally:
                    await self._rpc.stop()

            try:
                loop.run_until_complete(_runner())
            finally:
                loop.close()
                self._bg_loop = None
                self._bg_stop_event = None

        self._bg_thread = threading.Thread(
            target=_io_thread_main,
            name="sim-ws-io",
            daemon=True,
        )
        self._bg_thread.start()
        started_evt.wait()
        if startup_error:
            self._bg_thread.join(timeout=5.0)
            raise startup_error[0]

        prev_handlers: dict[int, Any] = {}
        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            def _handle_sig(_signum: int, _frame: Any) -> None:
                logger.info("received shutdown signal; stopping sim server")
                self.request_stop()

            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _handle_sig)
                except (ValueError, OSError):
                    pass

        if callable(on_ready):
            on_ready(self)

        try:
            self.dispatcher.run_forever()
        except KeyboardInterrupt:
            logger.info("sim server interrupted; shutting down cleanly")
        finally:
            self.request_stop()
            if self._bg_thread is not None:
                self._bg_thread.join(timeout=self.config.shutdown_drain_timeout_s + 5.0)
                self._bg_thread = None
            for sig, prev in prev_handlers.items():
                try:
                    signal.signal(sig, prev)
                except (ValueError, OSError):
                    pass
            shutdown = getattr(self.handler, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    logger.exception("sim handler shutdown raised an error")
