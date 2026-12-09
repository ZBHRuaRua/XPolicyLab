"""Restricted single-episode environment shell (``RemoteTaskEnv``) for evaluation.

Passed as ``TASK_ENV`` to both new ``eval_policy.py`` policies and legacy ``deploy.py``
loops. Hides session/reset/scoring/finish controls and underlying client handles,
serves cached observations with zero extra network round-trips, and maps active
slot subsets onto batch ``SimClient.step()`` / ``step_chunk()`` calls.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from client_server.ws.core.exceptions import ErrorCode, WsError


def clone_obs_data(value: Any) -> Any:
    """Fast recursive clone for observation/action containers and numpy arrays."""
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {k: clone_obs_data(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clone_obs_data(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clone_obs_data(v) for v in value)
    return value


def _extract_robot_action_dim_info(
    task_spec: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Derive ``robot_action_dim_info`` expected by ``action_chunks.py``."""
    if not isinstance(task_spec, Mapping):
        return None
    direct = task_spec.get("robot_action_dim_info")
    if isinstance(direct, Mapping) and "arm_dim" in direct and "ee_dim" in direct:
        return {
            "arm_dim": list(direct["arm_dim"]),
            "ee_dim": list(direct["ee_dim"]),
        }
    action_space = task_spec.get("action_space")
    if (
        isinstance(action_space, Mapping)
        and "arm_dim" in action_space
        and "ee_dim" in action_space
    ):
        return {
            "arm_dim": list(action_space["arm_dim"]),
            "ee_dim": list(action_space["ee_dim"]),
        }
    return None


def _normalize_per_env_chunk(chunk: Any) -> list[Any]:
    if isinstance(chunk, np.ndarray):
        if chunk.ndim != 2 or chunk.shape[0] < 1:
            raise ValueError(
                f"per-env ndarray chunk must have shape (chunk_len>=1, action_dim), got {chunk.shape}"
            )
        return [chunk[k] for k in range(chunk.shape[0])]
    if isinstance(chunk, (list, tuple)):
        if len(chunk) < 1:
            raise ValueError("action chunk must contain at least one step")
        return list(chunk)
    raise TypeError(
        f"per-env action chunk must be a sequence or 2D ndarray, got {type(chunk).__name__}"
    )


class RemoteTaskEnv:
    """Single-episode restricted ``TASK_ENV`` facade over a remote ``SimWsServer``.

    Security & isolation properties:
    - Exposes only episode-scoped query/action operations; does NOT expose
      ``create_session``, ``close_session``, ``reset``, ``score``, ``finish``,
      ``abort``, or the raw ``SimClient`` instance.
    - ``get_obs()`` / ``get_obs_batch()`` / ``is_episode_end()`` /
      ``get_running_env_idx_list()`` read from thread-safe local cache with
      zero network overhead and return cloned copies to prevent cache mutation.
    - ``observe()`` / ``observe_batch()`` query the server's lock-free live
      snapshot RPC (for multi-system concurrent observation during
      ``take_action_chunk``), optionally falling back to local cache when the
      backend does not implement ``observe()``.
    """

    def __init__(
        self,
        *,
        step_fn: Callable[[list[Any]], Mapping[str, Any]],
        initial_observations: Sequence[dict[str, Any]],
        step_chunk_fn: Callable[..., Mapping[str, Any]] | None = None,
        observe_fn: Callable[..., Mapping[str, Any]] | None = None,
        initial_dones: Sequence[bool] | None = None,
        initial_step_counts: Sequence[int] | None = None,
        task_names: Sequence[str] | None = None,
        instructions: Sequence[str] | None = None,
        action_type: str = "joint",
        robot_action_dim_info: Mapping[str, Any] | None = None,
        deploy_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        n = len(initial_observations)
        if n < 1:
            raise ValueError("initial_observations must be non-empty")
        if initial_dones is not None and len(initial_dones) != n:
            raise ValueError(
                f"initial_dones length {len(initial_dones)} != num_envs {n}"
            )
        if initial_step_counts is not None and len(initial_step_counts) != n:
            raise ValueError(
                f"initial_step_counts length {len(initial_step_counts)} != num_envs {n}"
            )

        self._step_fn = step_fn
        self._step_chunk_fn = step_chunk_fn
        self._observe_fn = observe_fn
        self._num_envs = n
        self._action_type = str(action_type)
        self._task_names = (
            tuple(str(t) for t in task_names)
            if task_names is not None
            else ("unknown",) * n
        )
        self._instructions = (
            tuple(str(s) for s in instructions)
            if instructions is not None
            else tuple(str(o.get("instruction", "")) for o in initial_observations)
        )
        self._robot_action_dim_info = (
            clone_obs_data(dict(robot_action_dim_info))
            if isinstance(robot_action_dim_info, Mapping)
            else None
        )
        self._deploy_cfg = (
            clone_obs_data(dict(deploy_cfg))
            if isinstance(deploy_cfg, Mapping)
            else {}
        )
        self._deploy_cfg.setdefault("action_type", self._action_type)

        self._cache_lock = threading.Lock()
        self._observations: list[dict[str, Any]] = [
            clone_obs_data(obs) for obs in initial_observations
        ]
        self._dones: list[bool] = (
            [bool(d) for d in initial_dones]
            if initial_dones is not None
            else [False] * n
        )
        self._step_counts: list[int] = (
            [int(c) for c in initial_step_counts]
            if initial_step_counts is not None
            else [0] * n
        )

    @classmethod
    def from_reset_result(
        cls,
        sim_client: Any,
        reset_result: Mapping[str, Any],
        *,
        session_id: str | None = None,
        batch_id: str | None = None,
        action_type: str = "joint",
        task_spec: Mapping[str, Any] | None = None,
        robot_action_dim_info: Mapping[str, Any] | None = None,
        deploy_cfg: Mapping[str, Any] | None = None,
    ) -> RemoteTaskEnv:
        """Create a restricted shell bound strictly to one reset batch.

        Closures capture only ``step`` / ``step_chunk`` / ``observe`` scoped to
        this ``(session_id, batch_id)``, so the ``SimClient`` reference is never
        stored as an attribute on ``RemoteTaskEnv``.
        """
        bound_sid = session_id or reset_result.get("session_id") or sim_client.session_id
        bound_bid = batch_id or reset_result.get("batch_id") or sim_client.batch_id

        def _step(actions: list[Any]) -> Mapping[str, Any]:
            return sim_client.step(actions, session_id=bound_sid, batch_id=bound_bid)

        def _step_chunk(
            action_chunks: Any, *, return_intermediate_obs: bool = False
        ) -> Mapping[str, Any]:
            return sim_client.step_chunk(
                action_chunks,
                return_intermediate_obs=return_intermediate_obs,
                session_id=bound_sid,
                batch_id=bound_bid,
            )

        def _observe(*, env_ids: Sequence[int] | None = None) -> Mapping[str, Any]:
            return sim_client.observe(
                env_ids=env_ids, session_id=bound_sid, batch_id=bound_bid
            )

        obs_list = list(reset_result.get("observations") or [])
        infos = reset_result.get("infos") or []
        initial_dones: list[bool] = []
        for idx in range(len(obs_list)):
            info = infos[idx] if idx < len(infos) and isinstance(infos[idx], Mapping) else {}
            initial_dones.append(bool(info.get("unstable", False)))

        dims = robot_action_dim_info or _extract_robot_action_dim_info(task_spec)
        task_names = reset_result.get("task_names")
        if task_names is None and isinstance(task_spec, Mapping) and task_spec.get("task_name"):
            task_names = [str(task_spec["task_name"])] * len(obs_list)

        return cls(
            step_fn=_step,
            step_chunk_fn=_step_chunk,
            observe_fn=_observe,
            initial_observations=obs_list,
            initial_dones=initial_dones,
            task_names=task_names,
            instructions=reset_result.get("instructions"),
            action_type=action_type,
            robot_action_dim_info=dims,
            deploy_cfg=deploy_cfg,
        )

    # ------------------------------------------------------------------
    # Read-only metadata properties (compatible with action_chunks.py)
    # ------------------------------------------------------------------
    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def task_name(self) -> str:
        return self._task_names[0]

    @property
    def task_names(self) -> tuple[str, ...]:
        return self._task_names

    @property
    def action_type(self) -> str:
        return self._action_type

    @property
    def robot_action_dim_info(self) -> dict[str, Any] | None:
        if self._robot_action_dim_info is None:
            return None
        return clone_obs_data(self._robot_action_dim_info)

    @property
    def deploy_cfg(self) -> dict[str, Any]:
        return clone_obs_data(self._deploy_cfg)

    @property
    def step_counts(self) -> tuple[int, ...]:
        with self._cache_lock:
            return tuple(self._step_counts)

    @property
    def instructions(self) -> tuple[str, ...]:
        return self._instructions

    def get_instruction(self, env_idx: int = 0) -> str:
        idx = self._validate_single_index(env_idx)
        return self._instructions[idx]

    # ------------------------------------------------------------------
    # Cached queries (zero network round-trips)
    # ------------------------------------------------------------------
    def _validate_single_index(self, idx: Any) -> int:
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise TypeError(f"env index must be int, got {type(idx).__name__}")
        i = int(idx)
        if not 0 <= i < self._num_envs:
            raise IndexError(f"env index {i} out of range [0, {self._num_envs})")
        return i

    def _resolve_env_indices(
        self, env_idx_list: Sequence[int] | None, *, require_unique: bool = False
    ) -> list[int]:
        if env_idx_list is None:
            return list(range(self._num_envs))
        ids = [self._validate_single_index(i) for i in env_idx_list]
        if require_unique and len(set(ids)) != len(ids):
            raise ValueError(f"duplicate env indices in env_idx_list: {ids}")
        return ids

    def is_episode_end(self) -> bool:
        with self._cache_lock:
            return all(self._dones)

    def get_running_env_idx_list(self) -> list[int]:
        with self._cache_lock:
            return [i for i, done in enumerate(self._dones) if not done]

    def get_obs(self) -> dict[str, Any]:
        with self._cache_lock:
            return clone_obs_data(self._observations[0])

    def get_obs_batch(
        self, env_idx_list: Sequence[int] | None = None
    ) -> list[dict[str, Any]]:
        ids = self._resolve_env_indices(env_idx_list)
        with self._cache_lock:
            return [clone_obs_data(self._observations[i]) for i in ids]

    # ------------------------------------------------------------------
    # Lock-free live observation (concurrent multi-system support)
    # ------------------------------------------------------------------
    def observe_batch(
        self,
        env_idx_list: Sequence[int] | None = None,
        *,
        fallback_to_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Query the latest server snapshot without blocking behind ``step_chunk``."""
        ids = self._resolve_env_indices(env_idx_list)
        if not ids:
            return []
        if self._observe_fn is None:
            if fallback_to_cache:
                return self.get_obs_batch(ids)
            raise WsError(
                ErrorCode.UNSUPPORTED_OPERATION,
                "live observe() is not configured on this RemoteTaskEnv",
            )
        try:
            res = self._observe_fn(env_ids=ids)
        except WsError as exc:
            if exc.code == ErrorCode.UNSUPPORTED_OPERATION and fallback_to_cache:
                return self.get_obs_batch(ids)
            raise

        raw_obs = list(res.get("observations") or [])
        resp_ids = res.get("env_ids")
        if resp_ids is not None and len(resp_ids) == len(raw_obs):
            by_id = {int(eid): obs for eid, obs in zip(resp_ids, raw_obs)}
            return [clone_obs_data(by_id[i]) for i in ids]
        if len(raw_obs) == len(ids):
            return [clone_obs_data(obs) for obs in raw_obs]
        if len(raw_obs) == self._num_envs:
            return [clone_obs_data(raw_obs[i]) for i in ids]
        raise ValueError(
            f"unexpected observe() observations length {len(raw_obs)} for env_ids={ids}"
        )

    def observe(self, *, fallback_to_cache: bool = True) -> dict[str, Any]:
        """Single-env live observation snapshot for env 0."""
        return self.observe_batch([0], fallback_to_cache=fallback_to_cache)[0]

    # ------------------------------------------------------------------
    # Action execution (network RPC + atomic local cache refresh)
    # ------------------------------------------------------------------
    def _refresh_cache_from_step(self, res: Mapping[str, Any]) -> tuple[list[bool], list[int]]:
        obs_list = res.get("observations")
        dones = res.get("dones")
        step_counts = res.get("step_counts")
        with self._cache_lock:
            if obs_list is not None:
                if len(obs_list) != self._num_envs:
                    raise ValueError(
                        f"server returned {len(obs_list)} observations, expected {self._num_envs}"
                    )
                self._observations = [clone_obs_data(o) for o in obs_list]
            if dones is not None:
                if len(dones) != self._num_envs:
                    raise ValueError(
                        f"server returned {len(dones)} dones, expected {self._num_envs}"
                    )
                self._dones = [bool(d) for d in dones]
            if step_counts is not None:
                if len(step_counts) != self._num_envs:
                    raise ValueError(
                        f"server returned {len(step_counts)} step_counts, expected {self._num_envs}"
                    )
                self._step_counts = [int(c) for c in step_counts]
            return list(self._dones), list(self._step_counts)

    def take_action(self, action: Any) -> None:
        with self._cache_lock:
            if all(self._dones):
                return
            other_active = [i for i in range(1, self._num_envs) if not self._dones[i]]
        if other_active:
            raise ValueError(
                f"take_action() is for single-env episodes; active sibling env(s) "
                f"{other_active} require take_action_batch()"
            )
        self.take_action_batch([action], env_idx_list=[0])

    def take_action_batch(
        self,
        actions_list: Sequence[Any],
        env_idx_list: Sequence[int] | None = None,
    ) -> None:
        ids = self._resolve_env_indices(env_idx_list, require_unique=True)
        if len(actions_list) != len(ids):
            raise ValueError(
                f"actions_list length {len(actions_list)} does not match "
                f"env_idx_list length {len(ids)}"
            )

        with self._cache_lock:
            if all(self._dones):
                return
            if not ids:
                return
            id_set = set(ids)
            missing_active = [
                i for i in range(self._num_envs) if not self._dones[i] and i not in id_set
            ]
            if missing_active:
                raise ValueError(
                    f"active env(s) {missing_active} missing from env_idx_list={ids}"
                )
            full_actions: list[Any] = [None] * self._num_envs
            has_any_active = False
            for act, env_idx in zip(actions_list, ids):
                if not self._dones[env_idx]:
                    full_actions[env_idx] = act
                    has_any_active = True
            if not has_any_active:
                return

        res = self._step_fn(full_actions)
        self._refresh_cache_from_step(res)

    def take_action_chunk(
        self,
        actions: Sequence[Any] | np.ndarray,
        *,
        return_intermediate_obs: bool = False,
    ) -> dict[str, Any]:
        """Execute a multi-step action chunk on env 0 via ``step_chunk``."""
        with self._cache_lock:
            if all(self._dones):
                return {
                    "executed_steps": 0,
                    "done": True,
                    "step_count": self._step_counts[0],
                }
            other_active = [i for i in range(1, self._num_envs) if not self._dones[i]]
        if other_active:
            raise ValueError(
                f"take_action_chunk() is for single-env episodes; active sibling env(s) "
                f"{other_active} require take_action_chunk_batch()"
            )
        batch_res = self.take_action_chunk_batch(
            [actions],
            env_idx_list=[0],
            return_intermediate_obs=return_intermediate_obs,
        )
        out: dict[str, Any] = {
            "executed_steps": int(batch_res["executed_steps"][0]),
            "done": bool(batch_res["dones"][0]),
            "step_count": int(batch_res["step_counts"][0]),
        }
        if return_intermediate_obs and "intermediate_observations" in batch_res:
            out["intermediate_observations"] = [
                step_obs[0] for step_obs in batch_res["intermediate_observations"]
            ]
        return out

    def take_action_chunk_batch(
        self,
        action_chunks: Sequence[Any] | np.ndarray,
        env_idx_list: Sequence[int] | None = None,
        *,
        return_intermediate_obs: bool = False,
    ) -> dict[str, Any]:
        """Execute batched multi-step action chunks via ``step_chunk``."""
        ids = self._resolve_env_indices(env_idx_list, require_unique=True)
        if isinstance(action_chunks, np.ndarray):
            if action_chunks.ndim != 3 or action_chunks.shape[0] != len(ids):
                raise ValueError(
                    f"3D action_chunks must have shape ({len(ids)}, chunk_len, action_dim), "
                    f"got {action_chunks.shape}"
                )
            per_env_chunks = [
                _normalize_per_env_chunk(action_chunks[pos]) for pos in range(len(ids))
            ]
        else:
            if len(action_chunks) != len(ids):
                raise ValueError(
                    f"action_chunks length {len(action_chunks)} does not match "
                    f"env_idx_list length {len(ids)}"
                )
            per_env_chunks = [_normalize_per_env_chunk(c) for c in action_chunks]

        with self._cache_lock:
            if all(self._dones) or not ids:
                return {
                    "executed_steps": [0] * self._num_envs,
                    "dones": list(self._dones),
                    "step_counts": list(self._step_counts),
                }
            id_set = set(ids)
            missing_active = [
                i for i in range(self._num_envs) if not self._dones[i] and i not in id_set
            ]
            if missing_active:
                raise ValueError(
                    f"active env(s) {missing_active} missing from env_idx_list={ids}"
                )
            active_lengths = [
                len(chunk)
                for chunk, env_idx in zip(per_env_chunks, ids)
                if not self._dones[env_idx]
            ]
            if not active_lengths:
                return {
                    "executed_steps": [0] * self._num_envs,
                    "dones": list(self._dones),
                    "step_counts": list(self._step_counts),
                }
            if len(set(active_lengths)) != 1:
                raise ValueError(
                    f"all active environments must supply equal chunk lengths, got {active_lengths}"
                )
            chunk_len = active_lengths[0]
            full_chunks: list[list[Any]] = [
                [None] * chunk_len for _ in range(self._num_envs)
            ]
            for chunk, env_idx in zip(per_env_chunks, ids):
                if not self._dones[env_idx]:
                    full_chunks[env_idx] = chunk

        if self._step_chunk_fn is not None:
            res = self._step_chunk_fn(
                full_chunks, return_intermediate_obs=return_intermediate_obs
            )
            dones, step_counts = self._refresh_cache_from_step(res)
            executed = [
                int(v)
                for v in (res.get("executed_steps") or [chunk_len] * self._num_envs)
            ]
            out: dict[str, Any] = {
                "executed_steps": executed,
                "dones": dones,
                "step_counts": step_counts,
            }
            if return_intermediate_obs and res.get("intermediate_observations") is not None:
                out["intermediate_observations"] = [
                    [clone_obs_data(o) for o in step_obs]
                    for step_obs in res["intermediate_observations"]
                ]
            return out

        # Fallback if only single-step callback was injected: execute step-by-step.
        executed = [0] * self._num_envs
        inter_obs: list[list[dict[str, Any]]] | None = (
            [] if return_intermediate_obs else None
        )
        for k in range(chunk_len):
            with self._cache_lock:
                if all(self._dones):
                    break
                active_before = [not d for d in self._dones]
                step_actions = [
                    full_chunks[i][k] if active_before[i] else None
                    for i in range(self._num_envs)
                ]
            res = self._step_fn(step_actions)
            dones, step_counts = self._refresh_cache_from_step(res)
            for i in range(self._num_envs):
                if active_before[i]:
                    executed[i] += 1
            if inter_obs is not None:
                inter_obs.append(self.get_obs_batch())
            if all(dones):
                break
        with self._cache_lock:
            dones = list(self._dones)
            step_counts = list(self._step_counts)
        out = {
            "executed_steps": executed,
            "dones": dones,
            "step_counts": step_counts,
        }
        if inter_obs is not None:
            out["intermediate_observations"] = inter_obs
        return out
