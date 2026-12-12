"""Async and synchronous WebSocket simulation clients (RL trainer -> sim server)."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from client_server.ws.core.rpc_client import (
    WsRpcClient,
    WsRpcClientConfig,
    default_status_printer,
)
from client_server.ws.core.sync_client import SyncWsLoopRunner
from client_server.ws.sim_service.messages import (
    SIM_REQUEST_RESPONSE_PAIRS,
    VALID_SESSION_MODES,
    SimMessageType,
)
from XPolicyLab.utils.process_data import decode_obs_images


def _decode_step_or_reset_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Decode any JPEG-compressed RGB frames in observations in place.

    Raw uint8 ``(H, W, 3)`` arrays pass through untouched with zero copy.
    """
    obs = payload.get("observations")
    if obs is not None:
        decode_obs_images(obs)
    inter = payload.get("intermediate_observations")
    if inter is not None:
        for step_obs in inter:
            decode_obs_images(step_obs)
    infos = payload.get("infos")
    if isinstance(infos, list):
        for info in infos:
            if isinstance(info, dict) and info.get("final_observation") is not None:
                decode_obs_images(info["final_observation"])
    return payload


def _serialize_tasks_arg(
    tasks: str | Sequence[str] | Mapping[str, int],
) -> str | list[str] | dict[str, int]:
    if isinstance(tasks, str):
        return tasks
    if isinstance(tasks, Mapping):
        return {str(k): int(v) for k, v in tasks.items()}
    if isinstance(tasks, Sequence):
        return [str(t) for t in tasks]
    raise TypeError(
        f"tasks must be str, sequence of str, or mapping[str, int], got {type(tasks).__name__}"
    )


def _serialize_max_steps_arg(
    max_steps: int | Sequence[int] | Mapping[str, int],
) -> int | list[int] | dict[str, int]:
    if isinstance(max_steps, bool):
        raise TypeError("max_steps must not be bool")
    if isinstance(max_steps, int):
        return int(max_steps)
    if isinstance(max_steps, Mapping):
        return {str(k): int(v) for k, v in max_steps.items()}
    if isinstance(max_steps, Sequence) and not isinstance(max_steps, (str, bytes)):
        return [int(v) for v in max_steps]
    raise TypeError(
        "max_steps must be int, sequence of int, or mapping[str, int], "
        f"got {type(max_steps).__name__}"
    )


@dataclass
class SimClientConfig:
    url: str
    connect_timeout_s: float = 30.0
    request_timeout_s: float = 600.0
    handshake_timeout_s: float = 30.0
    max_connect_attempts: int = 60
    connect_retry_delay_s: float = 2.0
    max_connect_seconds: float = 300.0
    close_timeout_s: float = 10.0
    ws_ping_interval_s: float | None = 20.0
    ws_ping_timeout_s: float | None = 20.0
    proxy: str | Literal[True] | None = None
    auto_decode_images: bool = True
    auth_token: str | None = None

    def to_rpc_config(self) -> WsRpcClientConfig:
        return WsRpcClientConfig(
            url=self.url,
            connect_timeout_s=self.connect_timeout_s,
            request_timeout_s=self.request_timeout_s,
            handshake_timeout_s=self.handshake_timeout_s,
            max_connect_attempts=self.max_connect_attempts,
            connect_retry_delay_s=self.connect_retry_delay_s,
            max_connect_seconds=self.max_connect_seconds,
            close_timeout_s=self.close_timeout_s,
            ws_ping_interval_s=self.ws_ping_interval_s,
            ws_ping_timeout_s=self.ws_ping_timeout_s,
            proxy=self.proxy,
            service_label="websocket sim server",
        )


class AsyncSimClient:
    """Async client for ``SimWsServer``."""

    def __init__(
        self,
        config: SimClientConfig,
        *,
        status_fn: Any = default_status_printer,
    ) -> None:
        self.config = config
        self._rpc = WsRpcClient(
            config=config.to_rpc_config(),
            request_response_pairs=SIM_REQUEST_RESPONSE_PAIRS,
            hello_type=SimMessageType.HELLO.value,
            close_type=SimMessageType.CLOSE.value,
            error_type=SimMessageType.ERROR.value,
            status_fn=status_fn,
        )
        self.session_id: str | None = None
        self.session_mode: str | None = None
        self.batch_id: str | None = None
        self._step_counter: int = 0

    @property
    def server_instance_id(self) -> str | None:
        return self._rpc.server_instance_id

    @property
    def is_connected(self) -> bool:
        return self._rpc.is_connected

    async def connect(self, *, handshake: bool = True) -> dict[str, Any]:
        hello_payload = (
            {"auth_token": self.config.auth_token}
            if self.config.auth_token is not None
            else None
        )
        ack = await self._rpc.connect(
            handshake=handshake, hello_payload=hello_payload
        )
        return dict(ack.payload) if ack is not None else {}

    async def close(self) -> None:
        await self._rpc.close()

    async def __aenter__(self) -> AsyncSimClient:
        if not self.is_connected:
            await self.connect(handshake=True)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def capabilities(self) -> dict[str, Any]:
        resp = await self._rpc.request(SimMessageType.CAPABILITIES.value, {})
        return dict(resp.payload)

    async def describe_task(
        self, task_name: str, *, env_cfg_type: str | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"task_name": task_name}
        if env_cfg_type is not None:
            payload["env_cfg_type"] = env_cfg_type
        resp = await self._rpc.request(SimMessageType.DESCRIBE_TASK.value, payload)
        return dict(resp.payload)

    async def health(self) -> dict[str, Any]:
        resp = await self._rpc.request(SimMessageType.HEALTH.value, {})
        return dict(resp.payload)

    async def create_session(
        self,
        *,
        tasks: str | Sequence[str] | Mapping[str, int] | None = None,
        task_name: str | None = None,
        env_cfg_type: str | None = None,
        num_envs: int | None = None,
        mode: Literal["train", "eval"] = "train",
        action_type: str = "joint",
        reward_mode: str = "progress_delta",
        image_encoding: str = "raw",
        jpeg_quality: int = 95,
        max_steps: int | Sequence[int] | Mapping[str, int] | None = None,
        auto_reset: bool = False,
        output_subdir: str | None = None,
        force: bool = False,
        extra: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        if mode not in VALID_SESSION_MODES:
            raise ValueError(
                f"unsupported session mode {mode!r}; expected one of {VALID_SESSION_MODES}"
            )
        payload: dict[str, Any] = {
            "mode": mode,
            "action_type": action_type,
            "reward_mode": reward_mode,
            "image_encoding": image_encoding,
            "jpeg_quality": int(jpeg_quality),
            "auto_reset": bool(auto_reset),
            "force": bool(force),
        }
        if tasks is not None:
            payload["tasks"] = _serialize_tasks_arg(tasks)
        if task_name is not None:
            payload["task_name"] = task_name
        if env_cfg_type is not None:
            payload["env_cfg_type"] = env_cfg_type
        if num_envs is not None:
            payload["num_envs"] = int(num_envs)
        if max_steps is not None:
            payload["max_steps"] = _serialize_max_steps_arg(max_steps)
        if output_subdir is not None:
            payload["output_subdir"] = output_subdir
        if extra is not None:
            payload["extra"] = dict(extra)
        resp = await self._rpc.request(
            SimMessageType.CREATE_SESSION.value,
            payload,
            timeout_s=timeout_s,
        )
        result = dict(resp.payload)
        self.session_id = str(result["session_id"])
        self.session_mode = str(result.get("mode", mode))
        self.batch_id = None
        self._step_counter = 0
        return result

    def _resolve_session_id(self, session_id: str | None) -> str:
        sid = session_id or self.session_id
        if not sid:
            raise RuntimeError(
                "no active session_id; call create_session() first or pass session_id explicitly"
            )
        return sid

    async def close_session(self, session_id: str | None = None) -> dict[str, Any]:
        sid = self._resolve_session_id(session_id)
        resp = await self._rpc.request(
            SimMessageType.CLOSE_SESSION.value,
            {"session_id": sid},
            session_id=sid,
        )
        if sid == self.session_id:
            self.session_id = None
            self.session_mode = None
            self.batch_id = None
            self._step_counter = 0
        return dict(resp.payload)

    async def reset(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        seeds: Sequence[int] | None = None,
        layout_ids: Sequence[str | None] | None = None,
        max_steps: int | Sequence[int] | Mapping[str, int] | None = None,
        record_video: bool | None = None,
        hard_reset: bool = False,
        video_tag: str | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        sid = self._resolve_session_id(session_id)
        is_partial = env_ids is not None
        payload: dict[str, Any] = {"session_id": sid}
        if record_video is not None:
            payload["record_video"] = bool(record_video)
        elif not is_partial:
            payload["record_video"] = False
        if is_partial:
            payload["env_ids"] = [int(i) for i in env_ids]
            bid = batch_id if batch_id is not None else self.batch_id
            if bid is not None:
                payload["batch_id"] = bid
        if hard_reset:
            payload["hard_reset"] = True
        if seeds is not None:
            payload["seeds"] = [int(s) for s in seeds]
        if layout_ids is not None:
            payload["layout_ids"] = list(layout_ids)
        if max_steps is not None:
            payload["max_steps"] = _serialize_max_steps_arg(max_steps)
        if video_tag is not None:
            payload["video_tag"] = video_tag
        resp = await self._rpc.request(
            SimMessageType.RESET.value,
            payload,
            session_id=sid,
            batch_id=payload.get("batch_id"),
            step=self._step_counter if is_partial else 0,
            timeout_s=timeout_s,
        )
        result = dict(resp.payload)
        if not is_partial:
            self.batch_id = result.get("batch_id")
            self._step_counter = 0
        elif result.get("batch_id") is not None:
            self.batch_id = result.get("batch_id")
        if self.config.auto_decode_images:
            await asyncio.to_thread(_decode_step_or_reset_payload, result)
        return result

    async def step(
        self,
        actions: Any,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        self._step_counter += 1
        payload: dict[str, Any] = {"session_id": sid, "actions": actions}
        if bid is not None:
            payload["batch_id"] = bid
        resp = await self._rpc.request(
            SimMessageType.STEP.value,
            payload,
            session_id=sid,
            batch_id=bid,
            step=self._step_counter,
            timeout_s=timeout_s,
        )
        result = dict(resp.payload)
        if self.config.auto_decode_images:
            await asyncio.to_thread(_decode_step_or_reset_payload, result)
        return result

    async def step_chunk(
        self,
        action_chunks: Any,
        *,
        return_intermediate_obs: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        self._step_counter += 1
        payload: dict[str, Any] = {
            "session_id": sid,
            "action_chunks": action_chunks,
            "return_intermediate_obs": bool(return_intermediate_obs),
        }
        if bid is not None:
            payload["batch_id"] = bid
        resp = await self._rpc.request(
            SimMessageType.STEP_CHUNK.value,
            payload,
            session_id=sid,
            batch_id=bid,
            step=self._step_counter,
            timeout_s=timeout_s,
        )
        result = dict(resp.payload)
        if self.config.auto_decode_images:
            await asyncio.to_thread(_decode_step_or_reset_payload, result)
        return result

    async def observe(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Read-only, lock-free snapshot of the latest observations.

        Safe to call concurrently with ``step()`` / ``step_chunk()`` (e.g. from
        a secondary System 2 observer coroutine or thread); never mutates client
        step/batch counters.
        """
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload: dict[str, Any] = {"session_id": sid}
        if bid is not None:
            payload["batch_id"] = bid
        if env_ids is not None:
            payload["env_ids"] = [int(i) for i in env_ids]
        resp = await self._rpc.request(
            SimMessageType.OBSERVE.value,
            payload,
            session_id=sid,
            batch_id=bid,
            step=self._step_counter,
            timeout_s=timeout_s,
        )
        result = dict(resp.payload)
        if self.config.auto_decode_images:
            await asyncio.to_thread(_decode_step_or_reset_payload, result)
        return result

    async def score(
        self,
        *,
        final_check: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload: dict[str, Any] = {
            "session_id": sid,
            "final_check": bool(final_check),
        }
        if bid is not None:
            payload["batch_id"] = bid
        resp = await self._rpc.request(
            SimMessageType.SCORE.value,
            payload,
            session_id=sid,
            batch_id=bid,
        )
        return dict(resp.payload)

    async def finish(
        self,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload: dict[str, Any] = {"session_id": sid}
        if bid is not None:
            payload["batch_id"] = bid
        resp = await self._rpc.request(
            SimMessageType.FINISH.value,
            payload,
            session_id=sid,
            batch_id=bid,
        )
        if bid == self.batch_id:
            self.batch_id = None
        return dict(resp.payload)

    async def abort(
        self,
        *,
        reason: str = "",
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        sid = self._resolve_session_id(session_id)
        bid = batch_id if batch_id is not None else self.batch_id
        payload: dict[str, Any] = {"session_id": sid, "reason": reason}
        if bid is not None:
            payload["batch_id"] = bid
        resp = await self._rpc.request(
            SimMessageType.ABORT.value,
            payload,
            session_id=sid,
            batch_id=bid,
        )
        if bid == self.batch_id:
            self.batch_id = None
        return dict(resp.payload)


class SimClient:
    """Synchronous RL training client for ``SimWsServer``.

    Runs the WebSocket event loop on a dedicated daemon thread so keepalive
    pings remain responsive during long GPU policy updates between rollouts.
    """

    def __init__(
        self,
        url: str,
        *,
        connect_timeout_s: float = 30.0,
        request_timeout_s: float = 600.0,
        handshake_timeout_s: float = 30.0,
        max_connect_attempts: int = 60,
        connect_retry_delay_s: float = 2.0,
        max_connect_seconds: float = 300.0,
        close_timeout_s: float = 10.0,
        ws_ping_interval_s: float | None = 20.0,
        ws_ping_timeout_s: float | None = 20.0,
        proxy: str | Literal[True] | None = None,
        auto_decode_images: bool = True,
        auth_token: str | None = None,
        auto_connect: bool = True,
        status_fn: Any = default_status_printer,
    ) -> None:
        self.config = SimClientConfig(
            url=url,
            connect_timeout_s=connect_timeout_s,
            request_timeout_s=request_timeout_s,
            handshake_timeout_s=handshake_timeout_s,
            max_connect_attempts=max_connect_attempts,
            connect_retry_delay_s=connect_retry_delay_s,
            max_connect_seconds=max_connect_seconds,
            close_timeout_s=close_timeout_s,
            ws_ping_interval_s=ws_ping_interval_s,
            ws_ping_timeout_s=ws_ping_timeout_s,
            proxy=proxy,
            auto_decode_images=auto_decode_images,
            auth_token=auth_token,
        )
        self._client = AsyncSimClient(self.config, status_fn=status_fn)
        self._runner = SyncWsLoopRunner(thread_name="ws-sim-client")
        if auto_connect:
            try:
                self._run(self._client.connect(handshake=True))
            except BaseException:
                self._runner.shutdown()
                raise

    def _run(self, coro: Coroutine[Any, Any, Any]) -> Any:
        return self._runner.run(coro)

    @property
    def session_id(self) -> str | None:
        return self._client.session_id

    @property
    def session_mode(self) -> str | None:
        return self._client.session_mode

    @property
    def batch_id(self) -> str | None:
        return self._client.batch_id

    @property
    def server_instance_id(self) -> str | None:
        return self._client.server_instance_id

    def connect(self, *, handshake: bool = True) -> dict[str, Any]:
        return self._run(self._client.connect(handshake=handshake))

    def capabilities(self) -> dict[str, Any]:
        return self._run(self._client.capabilities())

    def describe_task(
        self, task_name: str, *, env_cfg_type: str | None = None
    ) -> dict[str, Any]:
        return self._run(
            self._client.describe_task(task_name, env_cfg_type=env_cfg_type)
        )

    def health(self) -> dict[str, Any]:
        return self._run(self._client.health())

    def create_session(self, **kwargs: Any) -> dict[str, Any]:
        return self._run(self._client.create_session(**kwargs))

    def close_session(self, session_id: str | None = None) -> dict[str, Any]:
        return self._run(self._client.close_session(session_id=session_id))

    def reset(self, **kwargs: Any) -> dict[str, Any]:
        return self._run(self._client.reset(**kwargs))

    def step(
        self,
        actions: Any,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return self._run(
            self._client.step(
                actions,
                session_id=session_id,
                batch_id=batch_id,
                timeout_s=timeout_s,
            )
        )

    def step_chunk(
        self,
        action_chunks: Any,
        *,
        return_intermediate_obs: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return self._run(
            self._client.step_chunk(
                action_chunks,
                return_intermediate_obs=return_intermediate_obs,
                session_id=session_id,
                batch_id=batch_id,
                timeout_s=timeout_s,
            )
        )

    def observe(
        self,
        *,
        env_ids: Sequence[int] | None = None,
        session_id: str | None = None,
        batch_id: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return self._run(
            self._client.observe(
                env_ids=env_ids,
                session_id=session_id,
                batch_id=batch_id,
                timeout_s=timeout_s,
            )
        )

    def score(
        self,
        *,
        final_check: bool = False,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        return self._run(
            self._client.score(
                final_check=final_check,
                session_id=session_id,
                batch_id=batch_id,
            )
        )

    def finish(
        self,
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        return self._run(
            self._client.finish(session_id=session_id, batch_id=batch_id)
        )

    def abort(
        self,
        *,
        reason: str = "",
        session_id: str | None = None,
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        return self._run(
            self._client.abort(
                reason=reason, session_id=session_id, batch_id=batch_id
            )
        )

    def close(self) -> None:
        try:
            if self._runner.is_running:
                self._run(self._client.close())
        finally:
            self._runner.shutdown()

    def __enter__(self) -> SimClient:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
