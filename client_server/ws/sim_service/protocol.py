"""Simulator-agnostic handler protocol for ``SimWsServer``."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class SimEnvHandler(Protocol):
    """Contract implemented by a simulator backend (e.g. Isaac Sim, MuJoCo, mock).

    Threading contract:
    - ``get_health`` and ``get_capabilities`` are invoked directly on the
      asyncio I/O thread (including by HTTP ``/healthz`` and ``/readyz``) so
      probes remain responsive during long simulation steps. Implementations
      must be lightweight and thread-safe.
    - All stateful simulation methods (``create_session``, ``close_session``,
      ``reset``, ``step``, ``step_chunk``, ``score``, ``finish``, ``abort``,
      ``shutdown``) are serialized and dispatched onto the simulator's owner
      thread (Python main thread when using ``SimWsServer.serve_forever_main_thread``).
    - ``describe_task`` should be read-only metadata lookup; set attribute
      ``describe_task_on_main_thread = True`` if it must touch simulator state.
    - Handlers may optionally implement ``observe(session_id, *, batch_id=None,
      env_ids=None)`` to expose lock-free latest-frame snapshots while
      ``step``/``step_chunk`` runs on the main thread (invoked off the main
      thread, without acquiring ``_sim_lock``).
    """

    def get_health(self) -> dict[str, Any]: ...

    def get_capabilities(self) -> dict[str, Any]: ...

    def describe_task(
        self, task_name: str, env_cfg_type: str | None = None
    ) -> dict[str, Any]: ...

    def create_session(self, params: dict[str, Any]) -> dict[str, Any]: ...

    def close_session(self, session_id: str) -> dict[str, Any]: ...

    def reset(
        self, session_id: str, params: dict[str, Any]
    ) -> dict[str, Any]: ...

    def step(
        self,
        session_id: str,
        actions: Any,
        *,
        batch_id: str | None = None,
    ) -> dict[str, Any]: ...

    def step_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        return_intermediate_obs: bool = False,
    ) -> dict[str, Any]: ...

    def score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
    ) -> dict[str, Any]: ...

    def finish(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
    ) -> dict[str, Any]: ...

    def abort(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        reason: str = "",
    ) -> dict[str, Any]: ...

    def shutdown(self) -> None: ...


@runtime_checkable
class ObservableSimEnvHandler(SimEnvHandler, Protocol):
    """Optional extension for handlers supporting lock-free live ``observe()``."""

    def observe(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]: ...
