"""End-to-end and unit tests for ``client_server.ws.sim_service``.

Run from the checkout with:
    python -m unittest discover -s tests -p 'test_ws_sim_service.py' -v
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from client_server.ws.core.exceptions import (
    ErrorCode,
    ServerRestartedError,
    WsError,
)
from client_server.ws.core.frame import RpcFrame
from client_server.ws.sim_service import (
    AsyncSimClient,
    EvalRunConfig,
    EvalRunner,
    LocalModelClient,
    MainThreadDispatcher,
    ObservableSimEnvHandler,
    RemoteTaskEnv,
    SimClient,
    SimClientConfig,
    SimEnvHandler,
    SimMessageType,
    SimServerConfig,
    SimWsServer,
    load_policy,
    policy_from_functions,
)
from XPolicyLab.utils.action_chunks import validate_action_batch, validate_action_chunk
from XPolicyLab.utils.process_data import encode_image_bit


def _http_get_json(url: str) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class FakeSimHandler:
    """In-memory deterministic simulator implementing ``SimEnvHandler``."""

    def __init__(self) -> None:
        self.owner_thread_id: int | None = None
        self.call_threads: list[tuple[str, int]] = []
        self.shutdown_called = False
        self.status = "ready"
        self.ready = True
        self.step_calls = 0
        self.block_step_entered = threading.Event()
        self.block_step_release: threading.Event | None = None

        self.session: dict[str, Any] | None = None
        self.batch_id: str | None = None
        self.episode_ids: list[str] = []
        self.step_counts: list[int] = []
        self.dones: list[bool] = []
        self.progress: list[float] = []
        self.seeds: list[int] = []

    def _record_thread(self, name: str) -> None:
        tid = threading.get_ident()
        self.call_threads.append((name, tid))
        if self.owner_thread_id is not None and tid != self.owner_thread_id:
            raise AssertionError(
                f"{name} ran on thread {tid}, expected owner thread {self.owner_thread_id}"
            )

    def get_health(self) -> dict[str, Any]:
        return {
            "ok": self.status != "crashed",
            "ready": self.ready and self.status != "crashed",
            "status": self.status,
            "active_session_id": self.session["session_id"] if self.session else None,
        }

    def get_capabilities(self) -> dict[str, Any]:
        return {
            "service": "fake_sim",
            "num_envs_max": 8,
            "supports_independent_reset": False,
            "supports_partial_score": True,
            "supports_action_chunk": True,
            "supported_reward_modes": ["progress_delta", "progress", "sparse"],
            "supported_image_encodings": ["raw", "jpeg"],
        }

    def describe_task(
        self, task_name: str, env_cfg_type: str | None = None
    ) -> dict[str, Any]:
        if task_name == "missing_task":
            raise WsError(ErrorCode.TASK_NOT_FOUND, f"unknown task: {task_name}")
        return {
            "task_name": task_name,
            "env_cfg_type": env_cfg_type or "default_cfg",
            "action_dim": 4,
            "cameras": ["head_cam"],
            "has_process_score": True,
        }

    def create_session(self, params: dict[str, Any]) -> dict[str, Any]:
        self._record_thread("create_session")
        raw_tasks = params.get("tasks")
        task_name = params.get("task_name", "")
        if raw_tasks is not None:
            if isinstance(raw_tasks, str):
                n_req = int(params.get("num_envs") or 2)
                task_names = [raw_tasks] * n_req
            elif isinstance(raw_tasks, dict):
                task_names = []
                for k, cnt in raw_tasks.items():
                    task_names.extend([str(k)] * int(cnt))
            else:
                task_names = [str(t) for t in raw_tasks]
            task_name = task_names[0]
            num_envs = len(task_names)
        else:
            num_envs = int(params.get("num_envs") or 2)
            task_names = [task_name] * num_envs
        if any(t == "missing_task" for t in task_names):
            raise WsError(ErrorCode.TASK_NOT_FOUND, f"unknown task: {task_names}")
        if num_envs > 8:
            raise WsError(
                ErrorCode.CAPACITY_EXCEEDED, f"num_envs={num_envs} exceeds max 8"
            )
        if self.session is not None and not params.get("force", False):
            raise WsError(ErrorCode.SLOT_BUSY, "session already active")
        raw_max = params.get("max_steps")
        if raw_max is None:
            max_steps_per_env = [5] * num_envs
        elif isinstance(raw_max, int):
            max_steps_per_env = [raw_max] * num_envs
        elif isinstance(raw_max, dict):
            max_steps_per_env = [int(raw_max.get(t, 5)) for t in task_names]
        else:
            max_steps_per_env = [int(v) for v in raw_max]
        sid = f"sess-{uuid4().hex[:8]}"
        self.session = {
            "session_id": sid,
            "task_name": task_name,
            "task_names": task_names,
            "is_heterogeneous": len(set(task_names)) > 1,
            "env_cfg_type": params.get("env_cfg_type") or "default_cfg",
            "num_envs": num_envs,
            "action_type": params.get("action_type", "joint"),
            "reward_mode": params.get("reward_mode", "progress_delta"),
            "image_encoding": params.get("image_encoding", "raw"),
            "jpeg_quality": int(params.get("jpeg_quality", 95)),
            "max_steps": max(max_steps_per_env),
            "max_steps_per_env": max_steps_per_env,
            "auto_reset": bool(params.get("auto_reset", False)),
        }
        self.batch_id = None
        return dict(self.session)

    def _require_session(self, session_id: str) -> dict[str, Any]:
        if self.session is None or self.session["session_id"] != session_id:
            raise WsError(
                ErrorCode.SESSION_NOT_FOUND, f"unknown session_id: {session_id}"
            )
        return self.session

    def _require_batch(self, batch_id: str | None) -> str:
        if self.batch_id is None:
            raise WsError(ErrorCode.STALE_EPISODE, "no active batch; call reset first")
        if batch_id is not None and batch_id != self.batch_id:
            raise WsError(
                ErrorCode.STALE_EPISODE,
                f"batch_id mismatch: expected {self.batch_id}, got {batch_id}",
            )
        return self.batch_id

    def _make_obs(self, env_idx: int, step_count: int) -> dict[str, Any]:
        # Asymmetric RGB color (R=220, G=40, B=15) detects any RGB/BGR inversion.
        img = np.zeros((16, 20, 3), dtype=np.uint8)
        img[:, :, 0] = 220
        img[:, :, 1] = 40
        img[:, :, 2] = 15
        assert self.session is not None
        color: Any = img
        if self.session["image_encoding"] == "jpeg":
            color = encode_image_bit(img, quality=self.session["jpeg_quality"])
        return {
            "env_idx": env_idx,
            "vision": {"head_cam": {"color": color}},
            "robot": {"qpos": np.full((4,), float(step_count), dtype=np.float32)},
        }

    def close_session(self, session_id: str) -> dict[str, Any]:
        self._record_thread("close_session")
        self._require_session(session_id)
        self.session = None
        self.batch_id = None
        return {"ok": True, "session_id": session_id}

    def reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
        self._record_thread("reset")
        sess = self._require_session(session_id)
        n = sess["num_envs"]
        env_ids = params.get("env_ids")
        if env_ids is not None:
            bid = self._require_batch(params.get("batch_id"))
            ids = [int(i) for i in env_ids]
            seeds = params.get("seeds") or [500 + i for i in ids]
            if len(seeds) != len(ids):
                raise WsError(ErrorCode.INVALID_FRAME, "seeds length mismatch")
            new_ep_ids = []
            for idx, seed in zip(ids, seeds):
                self.seeds[idx] = int(seed)
                self.step_counts[idx] = 0
                self.dones[idx] = False
                self.progress[idx] = 0.0
                ep_id = f"ep-{idx}-{uuid4().hex[:6]}"
                self.episode_ids[idx] = ep_id
                new_ep_ids.append(ep_id)
            return {
                "session_id": session_id,
                "batch_id": bid,
                "is_partial": True,
                "env_ids": ids,
                "episode_ids": new_ep_ids,
                "all_episode_ids": list(self.episode_ids),
                "task_names": [sess["task_names"][i] for i in ids],
                "seeds": [int(s) for s in seeds],
                "layout_ids": [None] * len(ids),
                "observations": [self._make_obs(i, 0) for i in ids],
                "state_digests": [f"digest-{s}" for s in seeds],
                "instructions": [f"do {sess['task_names'][i]}" for i in ids],
                "infos": [{"env_idx": i, "seed": int(s)} for i, s in zip(ids, seeds)],
            }
        seeds = params.get("seeds") or list(range(100, 100 + n))
        if len(seeds) != n:
            raise WsError(ErrorCode.INVALID_FRAME, "seeds length mismatch")
        self.seeds = [int(s) for s in seeds]
        self.batch_id = f"batch-{uuid4().hex[:8]}"
        self.episode_ids = [f"ep-{i}-{self.batch_id}" for i in range(n)]
        self.step_counts = [0] * n
        self.dones = [False] * n
        self.progress = [0.0] * n
        return {
            "session_id": session_id,
            "batch_id": self.batch_id,
            "is_partial": False,
            "env_ids": list(range(n)),
            "episode_ids": list(self.episode_ids),
            "all_episode_ids": list(self.episode_ids),
            "task_names": list(sess["task_names"]),
            "seeds": list(self.seeds),
            "layout_ids": [None] * n,
            "observations": [self._make_obs(i, 0) for i in range(n)],
            "state_digests": [f"digest-{s}" for s in self.seeds],
            "instructions": [f"do {t}" for t in sess["task_names"]],
            "infos": [{"seed": s} for s in self.seeds],
        }

    def _step_one_inner(self, actions: Any) -> dict[str, Any]:
        assert self.session is not None and self.batch_id is not None
        n = self.session["num_envs"]
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim != 2 or arr.shape != (n, 4) or not np.all(np.isfinite(arr)):
            raise WsError(
                ErrorCode.INVALID_ACTION,
                f"expected finite actions of shape ({n}, 4), got {arr.shape}",
            )
        max_steps_per_env = self.session["max_steps_per_env"]
        mode = self.session["reward_mode"]
        auto_reset = bool(self.session.get("auto_reset", False))
        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []
        breakdowns: list[dict[str, Any]] = []
        infos: list[dict[str, Any]] = []
        observations: list[dict[str, Any]] = []
        for i in range(n):
            if self.dones[i]:
                rewards.append(0.0)
                terminated.append(self.progress[i] >= 1.0)
                truncated.append(self.progress[i] < 1.0)
                breakdowns.append(
                    {
                        "mode": mode,
                        "goal_success": self.progress[i] >= 1.0,
                        "progress": self.progress[i],
                        "delta_progress": 0.0,
                        "raw_score": self.progress[i] * 100.0,
                        "max_score": 100.0,
                        "penalty": 0.0,
                        "delta_penalty": 0.0,
                    }
                )
                observations.append(self._make_obs(i, self.step_counts[i]))
                infos.append({})
                continue
            self.step_counts[i] += 1
            prev_p = self.progress[i]
            delta = float(np.clip(arr[i, 0], 0.0, 0.5))
            new_p = min(1.0, prev_p + delta)
            self.progress[i] = new_p
            dp = new_p - prev_p
            goal_ok = new_p >= 1.0 - 1e-6
            trunc = (not goal_ok) and (self.step_counts[i] >= max_steps_per_env[i])
            self.dones[i] = goal_ok or trunc
            if mode == "progress_delta":
                r = dp
            elif mode == "progress":
                r = new_p
            else:
                r = 1.0 if goal_ok else 0.0
            rewards.append(r)
            terminated.append(goal_ok)
            truncated.append(trunc)
            breakdowns.append(
                {
                    "mode": mode,
                    "goal_success": goal_ok,
                    "progress": new_p,
                    "delta_progress": dp,
                    "raw_score": new_p * 100.0,
                    "max_score": 100.0,
                    "penalty": 0.0,
                    "delta_penalty": 0.0,
                }
            )
            obs_i = self._make_obs(i, self.step_counts[i])
            info_i: dict[str, Any] = {}
            if self.dones[i] and auto_reset:
                info_i["final_observation"] = obs_i
                info_i["auto_reset"] = True
                self.step_counts[i] = 0
                self.progress[i] = 0.0
                self.dones[i] = False
                self.episode_ids[i] = f"ep-{i}-auto-{uuid4().hex[:6]}"
                obs_i = self._make_obs(i, 0)
            observations.append(obs_i)
            infos.append(info_i)
        return {
            "session_id": self.session["session_id"],
            "batch_id": self.batch_id,
            "episode_ids": list(self.episode_ids),
            "step_counts": list(self.step_counts),
            "observations": observations,
            "rewards": rewards,
            "terminated": terminated,
            "truncated": truncated,
            "dones": [t or tr for t, tr in zip(terminated, truncated)],
            "reward_breakdown": breakdowns,
            "infos": infos,
        }

    def step(
        self, session_id: str, actions: Any, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        self._record_thread("step")
        self._require_session(session_id)
        self._require_batch(batch_id)
        self.step_calls += 1
        if self.block_step_release is not None:
            self.block_step_entered.set()
            self.block_step_release.wait(timeout=5.0)
        return self._step_one_inner(actions)

    def step_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        return_intermediate_obs: bool = False,
    ) -> dict[str, Any]:
        self._record_thread("step_chunk")
        sess = self._require_session(session_id)
        self._require_batch(batch_id)
        arr = np.asarray(action_chunks, dtype=np.float32)
        n = sess["num_envs"]
        if arr.ndim != 3 or arr.shape[0] != n or arr.shape[1] < 1:
            raise WsError(
                ErrorCode.INVALID_ACTION, f"invalid chunk shape: {arr.shape}"
            )
        chunk_len = arr.shape[1]
        executed = [0] * n
        chunk_rewards: list[list[float]] = [[] for _ in range(n)]
        inter_obs: list[list[dict[str, Any]]] | None = (
            [] if return_intermediate_obs else None
        )
        last: dict[str, Any] | None = None
        for k in range(chunk_len):
            active_before = [not d for d in self.dones]
            last = self._step_one_inner(arr[:, k, :])
            for i in range(n):
                if active_before[i]:
                    executed[i] += 1
                    chunk_rewards[i].append(last["rewards"][i])
            if inter_obs is not None:
                inter_obs.append(last["observations"])
            if all(last["dones"]):
                break
        assert last is not None
        if sess["reward_mode"] == "progress":
            agg_rewards = [b["progress"] for b in last["reward_breakdown"]]
        else:
            agg_rewards = [float(sum(rs)) for rs in chunk_rewards]
        last["rewards"] = agg_rewards
        last["executed_steps"] = executed
        last["chunk_rewards"] = chunk_rewards
        if inter_obs is not None:
            last["intermediate_observations"] = inter_obs
        return last

    def score(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        final_check: bool = False,
    ) -> dict[str, Any]:
        self._record_thread("score")
        self._require_session(session_id)
        bid = self._require_batch(batch_id)
        return {
            "session_id": session_id,
            "batch_id": bid,
            "episode_ids": list(self.episode_ids),
            "scores": list(self.progress),
            "goal_success": [p >= 1.0 - 1e-6 for p in self.progress],
            "reward_breakdown": [
                {"progress": p, "goal_success": p >= 1.0 - 1e-6} for p in self.progress
            ],
            "dones": list(self.dones),
            "step_counts": list(self.step_counts),
            "final_check": final_check,
        }

    def finish(
        self, session_id: str, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        self._record_thread("finish")
        res = self.score(session_id, batch_id=batch_id, final_check=True)
        res["video_paths"] = [None] * len(self.episode_ids)
        res["summary"] = {
            "success_rate": sum(res["goal_success"]) / max(1, len(res["goal_success"])),
            "mean_score": sum(res["scores"]) / max(1, len(res["scores"])),
        }
        self.batch_id = None
        return res

    def abort(
        self, session_id: str, *, batch_id: str | None = None, reason: str = ""
    ) -> dict[str, Any]:
        self._record_thread("abort")
        self._require_session(session_id)
        if batch_id is not None and self.batch_id is not None and batch_id != self.batch_id:
            raise WsError(ErrorCode.STALE_EPISODE, "stale batch_id on abort")
        aborted = self.batch_id
        self.batch_id = None
        return {
            "ok": True,
            "session_id": session_id,
            "aborted_batch_id": aborted,
            "reason": reason,
        }

    def shutdown(self) -> None:
        self._record_thread("shutdown")
        self.shutdown_called = True


class SimServiceMainThreadTests(unittest.TestCase):
    """Tests ``SimWsServer.serve_forever_main_thread`` thread-affinity & HTTP probes."""

    def setUp(self) -> None:
        self.handler = FakeSimHandler()
        self.dispatcher = MainThreadDispatcher()
        self.server = SimWsServer(
            self.handler,
            SimServerConfig(host="127.0.0.1", port=0),
            dispatcher=self.dispatcher,
        )
        self.ready_evt = threading.Event()
        self.server_exc: list[BaseException] = []

        def _owner_thread() -> None:
            self.handler.owner_thread_id = threading.get_ident()
            try:
                self.server.serve_forever_main_thread(
                    install_signal_handlers=False,
                    on_ready=lambda _s: self.ready_evt.set(),
                )
            except BaseException as exc:
                self.server_exc.append(exc)
                self.ready_evt.set()

        self.owner_thread = threading.Thread(target=_owner_thread, name="fake-main")
        self.owner_thread.start()
        self.assertTrue(self.ready_evt.wait(timeout=5.0))
        if self.server_exc:
            raise self.server_exc[0]

    def tearDown(self) -> None:
        self.server.request_stop()
        self.owner_thread.join(timeout=5.0)
        self.assertFalse(self.owner_thread.is_alive())
        self.assertTrue(self.handler.shutdown_called)

    def _make_client(self, **kwargs: Any) -> SimClient:
        return SimClient(
            self.server.url,
            connect_timeout_s=2.0,
            handshake_timeout_s=2.0,
            request_timeout_s=5.0,
            max_connect_attempts=2,
            connect_retry_delay_s=0.05,
            status_fn=lambda *_args: None,
            **kwargs,
        )

    def test_full_lifecycle_raw_and_jpeg_and_thread_affinity(self) -> None:
        for encoding in ("raw", "jpeg"):
            with self.subTest(image_encoding=encoding):
                with self._make_client() as client:
                    caps = client.capabilities()
                    self.assertFalse(caps["supports_independent_reset"])
                    self.assertTrue(caps["supports_partial_score"])

                    spec = client.describe_task("pick_cube", env_cfg_type="franka")
                    self.assertEqual(spec["task_name"], "pick_cube")

                    sess = client.create_session(
                        task_name="pick_cube",
                        num_envs=2,
                        reward_mode="progress_delta",
                        image_encoding=encoding,
                        max_steps=4,
                    )
                    self.assertEqual(sess["num_envs"], 2)

                    rst = client.reset(seeds=[11, 22])
                    self.assertEqual(rst["seeds"], [11, 22])
                    self.assertEqual(rst["state_digests"], ["digest-11", "digest-22"])
                    for obs in rst["observations"]:
                        img = obs["vision"]["head_cam"]["color"]
                        self.assertIsInstance(img, np.ndarray)
                        self.assertEqual(img.shape, (16, 20, 3))
                        self.assertEqual(img.dtype, np.uint8)
                        np.testing.assert_allclose(img[0, 0], [220, 40, 15], atol=5)

                    # Single step
                    s1 = client.step(np.array([[0.25, 0, 0, 0], [0.5, 0, 0, 0]]))
                    self.assertAlmostEqual(s1["rewards"][0], 0.25, places=5)
                    self.assertAlmostEqual(s1["rewards"][1], 0.5, places=5)
                    self.assertEqual(s1["dones"], [False, False])

                    # Action chunk (len=3): env 1 finishes on chunk step 1, env 0 on step 3
                    chunks = np.zeros((2, 3, 4), dtype=np.float32)
                    chunks[0, :, 0] = 0.25  # +0.75 -> reaches 1.0 on 3rd step
                    chunks[1, :, 0] = 0.50  # +0.50 -> reaches 1.0 on 1st step
                    sc = client.step_chunk(chunks, return_intermediate_obs=True)
                    self.assertEqual(sc["executed_steps"], [3, 1])
                    self.assertAlmostEqual(sc["rewards"][0], 0.75, places=5)
                    self.assertAlmostEqual(sc["rewards"][1], 0.50, places=5)
                    self.assertEqual(sc["dones"], [True, True])
                    self.assertEqual(len(sc["intermediate_observations"]), 3)

                    fin = client.finish()
                    self.assertEqual(fin["goal_success"], [True, True])
                    self.assertAlmostEqual(fin["summary"]["success_rate"], 1.0)

                    # Reset + abort path
                    client.reset(seeds=[33, 44])
                    ab = client.abort(reason="trainer cancelled")
                    self.assertTrue(ab["ok"])

                    client.close_session()

        # Verify every stateful call executed on the dedicated owner thread.
        owner_tid = self.handler.owner_thread_id
        self.assertIsNotNone(owner_tid)
        self.assertTrue(len(self.handler.call_threads) > 0)
        for name, tid in self.handler.call_threads:
            self.assertEqual(tid, owner_tid, f"{name} ran on wrong thread")

    def test_http_healthz_and_readyz_never_block_during_long_step(self) -> None:
        release = threading.Event()
        self.handler.block_step_release = release

        with self._make_client() as client:
            client.create_session(task_name="pick_cube", num_envs=2)
            client.reset(seeds=[1, 2])

            step_result: list[dict[str, Any]] = []
            step_thread = threading.Thread(
                target=lambda: step_result.append(
                    client.step(np.zeros((2, 4), dtype=np.float32))
                )
            )
            step_thread.start()
            try:
                # Wait until the simulator owner thread is actively blocked in step()
                self.assertTrue(self.handler.block_step_entered.wait(timeout=2.0))

                # HTTP /healthz and /readyz must return immediately while step() is blocked!
                code_h, body_h = _http_get_json(f"{self.server.http_base_url}/healthz")
                self.assertEqual(code_h, 200)
                self.assertTrue(body_h["ok"])
                self.assertEqual(body_h["server_instance_id"], self.server.instance_id)

                code_r, body_r = _http_get_json(f"{self.server.http_base_url}/readyz")
                self.assertEqual(code_r, 200)
                self.assertTrue(body_r["ready"])

                # Browser root / favicon / unknown plain HTTP hits return clean status codes
                code_root, body_root = _http_get_json(f"{self.server.http_base_url}/")
                self.assertEqual(code_root, 200)
                self.assertIn("health", body_root)
                with urllib.request.urlopen(
                    f"{self.server.http_base_url}/favicon.ico", timeout=2.0
                ) as fav_resp:
                    self.assertEqual(fav_resp.status, 204)
                code_404, _ = _http_get_json(f"{self.server.http_base_url}/nope")
                self.assertEqual(code_404, 404)

                # Readiness flips to 503 when not ready, healthz flips to 503 when crashed
                self.handler.ready = False
                code_r2, _ = _http_get_json(f"{self.server.http_base_url}/readyz")
                self.assertEqual(code_r2, 503)

                self.handler.status = "crashed"
                code_h2, _ = _http_get_json(f"{self.server.http_base_url}/healthz")
                self.assertEqual(code_h2, 503)
            finally:
                self.handler.status = "ready"
                self.handler.ready = True
                release.set()
                step_thread.join(timeout=5.0)
                client.close_session()

        self.assertEqual(len(step_result), 1)

    def test_domain_error_codes(self) -> None:
        with self._make_client() as client:
            with self.assertRaises(WsError) as ctx:
                client.describe_task("missing_task")
            self.assertEqual(ctx.exception.code, ErrorCode.TASK_NOT_FOUND)

            with self.assertRaises(WsError) as ctx:
                client.create_session(task_name="pick_cube", num_envs=99)
            self.assertEqual(ctx.exception.code, ErrorCode.CAPACITY_EXCEEDED)

            sess = client.create_session(task_name="pick_cube", num_envs=2)
            with self.assertRaises(WsError) as ctx:
                client.create_session(task_name="pick_cube", num_envs=2)
            self.assertEqual(ctx.exception.code, ErrorCode.SLOT_BUSY)

            # Invalid action shape
            rst = client.reset(seeds=[1, 2])
            with self.assertRaises(WsError) as ctx:
                client.step(np.zeros((2, 99), dtype=np.float32))
            self.assertEqual(ctx.exception.code, ErrorCode.INVALID_ACTION)

            # Stale batch_id rejected
            with self.assertRaises(WsError) as ctx:
                client.step(
                    np.zeros((2, 4), dtype=np.float32),
                    batch_id="stale-batch-id",
                )
            self.assertEqual(ctx.exception.code, ErrorCode.STALE_EPISODE)

            # Wrong session_id rejected
            with self.assertRaises(WsError) as ctx:
                client.score(session_id="non-existent", batch_id=rst["batch_id"])
            self.assertEqual(ctx.exception.code, ErrorCode.SESSION_NOT_FOUND)

            client.close_session(sess["session_id"])


class SimServiceAsyncProtocolTests(unittest.IsolatedAsyncioTestCase):
    """Tests replay deduplication, cache byte cap, and ServerRestartedError."""

    async def test_duplicate_request_replays_without_double_stepping(self) -> None:
        handler = FakeSimHandler()
        server = SimWsServer(
            handler,
            SimServerConfig(
                host="127.0.0.1",
                port=0,
                response_cache_size=4,
                response_cache_max_bytes=4096,  # small byte cap: retains >= 1 entry
            ),
        )
        await server.start()
        try:
            sess_resp = await server.process_frame(
                RpcFrame(
                    message_type=SimMessageType.CREATE_SESSION.value,
                    request_id="req-create",
                    payload={"task_name": "pick_cube", "num_envs": 2},
                )
            )
            assert sess_resp is not None
            sid = sess_resp.payload["session_id"]

            rst_resp = await server.process_frame(
                RpcFrame(
                    message_type=SimMessageType.RESET.value,
                    request_id="req-reset",
                    session_id=sid,
                    payload={"session_id": sid, "seeds": [1, 2]},
                )
            )
            assert rst_resp is not None
            bid = rst_resp.payload["batch_id"]

            step_frame = RpcFrame(
                message_type=SimMessageType.STEP.value,
                request_id="req-step-1",
                session_id=sid,
                batch_id=bid,
                payload={
                    "session_id": sid,
                    "batch_id": bid,
                    "actions": [[0.25, 0.0, 0.0, 0.0], [0.25, 0.0, 0.0, 0.0]],
                },
            )
            first = await server.process_frame(step_frame)
            replay = await server.process_frame(step_frame)
            assert first is not None and replay is not None
            self.assertEqual(handler.step_calls, 1)
            self.assertEqual(first.payload["step_counts"], [1, 1])
            self.assertEqual(replay.payload["step_counts"], [1, 1])
            # Byte cap evicted older entries but always retained the most recent one
            self.assertEqual(len(server._rpc._response_cache), 1)
        finally:
            await server.stop()

    async def test_server_restart_raises_server_restarted_error(self) -> None:
        handler1 = FakeSimHandler()
        server1 = SimWsServer(handler1, SimServerConfig(host="127.0.0.1", port=0))
        await server1.start()
        port = int(server1.url.rsplit(":", 1)[1])

        client = AsyncSimClient(
            SimClientConfig(
                url=f"ws://127.0.0.1:{port}",
                connect_timeout_s=2.0,
                handshake_timeout_s=2.0,
                request_timeout_s=2.0,
                max_connect_attempts=3,
                connect_retry_delay_s=0.05,
            ),
            status_fn=lambda *_args: None,
        )
        await client.connect()
        first_instance = client.server_instance_id
        self.assertIsNotNone(first_instance)

        # Simulate server crash + fresh process restart on same port
        await server1.stop()
        handler2 = FakeSimHandler()
        server2 = SimWsServer(handler2, SimServerConfig(host="127.0.0.1", port=port))
        await server2.start()
        try:
            with self.assertRaises(ServerRestartedError):
                await client.health()
        finally:
            await client.close()
            await server2.stop()

    async def test_heterogeneous_tasks_partial_reset_and_auto_reset_jpeg_decode(
        self,
    ) -> None:
        handler = FakeSimHandler()
        server = SimWsServer(handler, SimServerConfig(host="127.0.0.1", port=0))
        await server.start()
        client = AsyncSimClient(
            SimClientConfig(url=server.url, request_timeout_s=5.0),
            status_fn=lambda *_args: None,
        )
        await client.connect()
        try:
            # Quota dict + per-task max_steps + JPEG + auto_reset=False
            sess = await client.create_session(
                tasks={"task_a": 2, "task_b": 1},
                max_steps={"task_a": 2, "task_b": 5},
                image_encoding="jpeg",
            )
            self.assertEqual(sess["num_envs"], 3)
            self.assertEqual(sess["task_names"], ["task_a", "task_a", "task_b"])
            self.assertEqual(sess["max_steps_per_env"], [2, 2, 5])
            self.assertTrue(sess["is_heterogeneous"])

            rst = await client.reset(seeds=[10, 11, 12])
            orig_batch = rst["batch_id"]
            orig_eps = list(rst["episode_ids"])
            self.assertEqual(client.batch_id, orig_batch)

            # Step once, then partial reset slot 0 ONLY
            await client.step(np.full((3, 4), 0.25, dtype=np.float32))
            prst = await client.reset(env_ids=[0], seeds=[999])
            self.assertEqual(client.batch_id, orig_batch)
            self.assertTrue(prst["is_partial"])
            self.assertEqual(prst["env_ids"], [0])
            self.assertEqual(len(prst["observations"]), 1)
            self.assertIsInstance(
                prst["observations"][0]["vision"]["head_cam"]["color"], np.ndarray
            )
            self.assertNotEqual(prst["all_episode_ids"][0], orig_eps[0])
            self.assertEqual(prst["all_episode_ids"][1], orig_eps[1])
            self.assertEqual(prst["all_episode_ids"][2], orig_eps[2])

            # Test auto_reset=True decodes JPEG final_observation in infos
            await client.create_session(
                tasks=["task_a", "task_b"],
                max_steps=[1, 5],
                image_encoding="jpeg",
                auto_reset=True,
                force=True,
            )
            await client.reset(seeds=[1, 2])
            step_res = await client.step(np.full((2, 4), 0.1, dtype=np.float32))
            self.assertTrue(step_res["truncated"][0])
            self.assertFalse(step_res["truncated"][1])
            self.assertTrue(step_res["infos"][0].get("auto_reset"))
            final_obs = step_res["infos"][0]["final_observation"]
            final_img = final_obs["vision"]["head_cam"]["color"]
            self.assertIsInstance(final_img, np.ndarray)
            self.assertEqual(final_img.shape, (16, 20, 3))
            self.assertGreater(int(final_img[0, 0, 0]), 200)
        finally:
            await client.close()
            await server.stop()


class ObservableFakeSimHandler(FakeSimHandler):
    """FakeSimHandler extended with lock-free live ``observe()`` and eval layouts."""

    def __init__(self, *, eval_layout_ids: list[int] | None = None) -> None:
        super().__init__()
        self._obs_lock = threading.Lock()
        self._latest_snapshot: dict[str, Any] | None = None
        self.observe_calls = 0
        self.eval_layout_ids = eval_layout_ids
        self.last_reset_layout_ids: list[Any] = []
        self.recorded_actions: list[Any] = []

    def describe_task(
        self, task_name: str, env_cfg_type: str | None = None
    ) -> dict[str, Any]:
        spec = super().describe_task(task_name, env_cfg_type)
        spec["action_space"] = {
            "arm_count": 1,
            "arm_dim": [3],
            "ee_dim": [1],
            "flat_joint_dim": 4,
            "joint_keys": ["arm_joint_state", "ee_joint_state"],
        }
        if self.eval_layout_ids is not None:
            spec["eval_layout_ids"] = list(self.eval_layout_ids)
        return spec

    def _publish_snapshot(self, obs_list: list[dict[str, Any]]) -> None:
        assert self.session is not None
        with self._obs_lock:
            self._latest_snapshot = {
                "session_id": self.session["session_id"],
                "batch_id": self.batch_id,
                "step_counts": list(self.step_counts),
                "dones": list(self.dones),
                "observations": list(obs_list),
                "rewards": [0.5] * len(obs_list),
                "reward_breakdown": [{"progress": 0.5}] * len(obs_list),
            }

    def reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
        res = super().reset(session_id, params)
        if params.get("layout_ids") is not None:
            self.last_reset_layout_ids.append(list(params["layout_ids"]))
            res["layout_ids"] = list(params["layout_ids"])
        if not res.get("is_partial"):
            self._publish_snapshot(res["observations"])
        return res

    def _coerce_single_action(self, act: Any) -> np.ndarray:
        if act is None:
            return np.zeros(4, dtype=np.float32)
        if isinstance(act, dict):
            parts = [
                np.asarray(act[k], dtype=np.float32).reshape(-1)
                for k in ("arm_joint_state", "ee_joint_state")
                if k in act
            ]
            return np.concatenate(parts) if parts else np.zeros(4, dtype=np.float32)
        return np.asarray(act, dtype=np.float32)

    def step(
        self, session_id: str, actions: Any, *, batch_id: str | None = None
    ) -> dict[str, Any]:
        self.recorded_actions.append(actions)
        if isinstance(actions, list):
            actions = np.stack([self._coerce_single_action(a) for a in actions], axis=0)
        res = super().step(session_id, actions, batch_id=batch_id)
        self._publish_snapshot(res["observations"])
        return res

    def step_chunk(
        self,
        session_id: str,
        action_chunks: Any,
        *,
        batch_id: str | None = None,
        return_intermediate_obs: bool = False,
    ) -> dict[str, Any]:
        self._record_thread("step_chunk")
        sess = self._require_session(session_id)
        self._require_batch(batch_id)
        n = sess["num_envs"]
        if isinstance(action_chunks, list):
            arr = np.stack(
                [
                    np.stack([self._coerce_single_action(a) for a in env_c], axis=0)
                    for env_c in action_chunks
                ],
                axis=0,
            )
        else:
            arr = np.asarray(action_chunks, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[0] != n or arr.shape[1] < 1:
            raise WsError(
                ErrorCode.INVALID_ACTION, f"invalid chunk shape: {arr.shape}"
            )
        chunk_len = arr.shape[1]
        executed = [0] * n
        chunk_rewards: list[list[float]] = [[] for _ in range(n)]
        inter_obs: list[list[dict[str, Any]]] | None = (
            [] if return_intermediate_obs else None
        )
        last: dict[str, Any] | None = None
        for k in range(chunk_len):
            active_before = [not d for d in self.dones]
            last = self._step_one_inner(arr[:, k, :])
            self._publish_snapshot(last["observations"])
            for i in range(n):
                if active_before[i]:
                    executed[i] += 1
                    chunk_rewards[i].append(last["rewards"][i])
            if inter_obs is not None:
                inter_obs.append(last["observations"])
            # Pause after step 0 when requested so tests can prove lock-free
            # observe() reads the freshly stepped mid-chunk frame live.
            if k == 0 and self.block_step_release is not None:
                self.block_step_entered.set()
                self.block_step_release.wait(timeout=5.0)
            if all(last["dones"]):
                break
        assert last is not None
        if sess["reward_mode"] == "progress":
            agg_rewards = [b["progress"] for b in last["reward_breakdown"]]
        else:
            agg_rewards = [float(sum(rs)) for rs in chunk_rewards]
        last["rewards"] = agg_rewards
        last["executed_steps"] = executed
        last["chunk_rewards"] = chunk_rewards
        if inter_obs is not None:
            last["intermediate_observations"] = inter_obs
        return last

    def observe(
        self,
        session_id: str,
        *,
        batch_id: str | None = None,
        env_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        self.observe_calls += 1
        with self._obs_lock:
            snap = self._latest_snapshot
        if snap is None or snap["session_id"] != session_id:
            raise WsError(ErrorCode.STALE_EPISODE, "no active observations yet")
        if batch_id is not None and snap["batch_id"] != batch_id:
            raise WsError(ErrorCode.STALE_EPISODE, "batch_id mismatch")
        obs_all = snap["observations"]
        if env_ids is not None:
            obs_sel = [obs_all[i] for i in env_ids]
            return {
                **snap,
                "env_ids": list(env_ids),
                "observations": obs_sel,
            }
        return {**snap, "env_ids": list(range(len(obs_all)))}


class TestUnifiedTrainEvalAndObserve(unittest.IsolatedAsyncioTestCase):
    async def test_eval_mode_strips_rewards_while_finish_keeps_scores(self) -> None:
        handler = ObservableFakeSimHandler()
        self.assertIsInstance(handler, SimEnvHandler)
        self.assertIsInstance(handler, ObservableSimEnvHandler)
        server = SimWsServer(handler, SimServerConfig(host="127.0.0.1", port=0))
        await server.start()
        client = AsyncSimClient(
            SimClientConfig(url=server.url, request_timeout_s=5.0),
            status_fn=lambda *_args: None,
        )
        await client.connect()
        try:
            caps = await client.capabilities()
            self.assertTrue(caps["supports_observe"])
            self.assertEqual(caps["supported_session_modes"], ["train", "eval"])

            # Train mode keeps rewards
            sess_tr = await client.create_session(
                task_name="align_blocks", num_envs=2, mode="train"
            )
            self.assertEqual(sess_tr["mode"], "train")
            self.assertEqual(client.session_mode, "train")
            await client.reset(seeds=[1, 2])
            step_tr = await client.step(np.full((2, 4), 0.5, dtype=np.float32))
            self.assertIn("rewards", step_tr)
            self.assertIn("reward_breakdown", step_tr)
            await client.close_session()

            # Eval mode strips rewards from step, step_chunk, and observe
            sess_ev = await client.create_session(
                task_name="align_blocks",
                num_envs=2,
                mode="eval",
                image_encoding="jpeg",
            )
            self.assertEqual(sess_ev["mode"], "eval")
            self.assertEqual(client.session_mode, "eval")
            await client.reset(seeds=[10, 11])

            step_ev = await client.step(np.full((2, 4), 0.5, dtype=np.float32))
            self.assertNotIn("rewards", step_ev)
            self.assertNotIn("reward_breakdown", step_ev)
            self.assertIn("observations", step_ev)
            self.assertIn("dones", step_ev)

            chunk_ev = await client.step_chunk(
                np.full((2, 2, 4), 0.5, dtype=np.float32)
            )
            self.assertNotIn("rewards", chunk_ev)
            self.assertNotIn("chunk_rewards", chunk_ev)
            self.assertNotIn("reward_breakdown", chunk_ev)

            obs_ev = await client.observe(env_ids=[0])
            self.assertNotIn("rewards", obs_ev)
            self.assertNotIn("reward_breakdown", obs_ev)
            self.assertEqual(obs_ev["env_ids"], [0])
            img = obs_ev["observations"][0]["vision"]["head_cam"]["color"]
            self.assertIsInstance(img, np.ndarray)
            self.assertGreater(int(img[0, 0, 0]), 200)

            # Examiner still receives full scores on finish()
            fin = await client.finish()
            self.assertEqual(len(fin["scores"]), 2)
            self.assertEqual(len(fin["goal_success"]), 2)
        finally:
            await client.close()
            await server.stop()

    async def test_auth_token_and_allowed_methods(self) -> None:
        handler = ObservableFakeSimHandler()
        server = SimWsServer(
            handler,
            SimServerConfig(
                host="127.0.0.1",
                port=0,
                auth_token="secret-exam-token",
                allowed_methods=(
                    SimMessageType.CAPABILITIES.value,
                    SimMessageType.OBSERVE.value,
                ),
            ),
        )
        await server.start()
        try:
            # Bad token fails fast without waiting out connect retries
            bad_client = AsyncSimClient(
                SimClientConfig(
                    url=server.url,
                    auth_token="wrong-token",
                    max_connect_attempts=5,
                    connect_retry_delay_s=5.0,
                ),
                status_fn=lambda *_args: None,
            )
            t0 = time.monotonic()
            with self.assertRaises(WsError) as ctx:
                await bad_client.connect()
            self.assertEqual(ctx.exception.code, ErrorCode.UNAUTHORIZED)
            self.assertLess(time.monotonic() - t0, 2.0)
            await bad_client.close()

            # Good token succeeds on allowed methods, rejected on disallowed ones
            good_client = AsyncSimClient(
                SimClientConfig(url=server.url, auth_token="secret-exam-token"),
                status_fn=lambda *_args: None,
            )
            await good_client.connect()
            try:
                caps = await good_client.capabilities()
                self.assertEqual(caps["service"], "fake_sim")
                with self.assertRaises(WsError) as ctx2:
                    await good_client.create_session(task_name="align_blocks", num_envs=1)
                self.assertEqual(ctx2.exception.code, ErrorCode.UNAUTHORIZED)
            finally:
                await good_client.close()
        finally:
            await server.stop()

    async def test_observe_unsupported_on_legacy_handler(self) -> None:
        handler = FakeSimHandler()  # does NOT implement observe()
        server = SimWsServer(handler, SimServerConfig(host="127.0.0.1", port=0))
        await server.start()
        client = AsyncSimClient(
            SimClientConfig(url=server.url, request_timeout_s=5.0),
            status_fn=lambda *_args: None,
        )
        await client.connect()
        try:
            caps = await client.capabilities()
            self.assertFalse(caps["supports_observe"])
            await client.create_session(task_name="align_blocks", num_envs=1)
            await client.reset(seeds=[1])
            with self.assertRaises(WsError) as ctx:
                await client.observe()
            self.assertEqual(ctx.exception.code, ErrorCode.UNSUPPORTED_OPERATION)
        finally:
            await client.close()
            await server.stop()

    async def test_session_mode_tracking_preserves_active_eval_across_many_sessions(
        self,
    ) -> None:
        class _MultiSessionHandler(ObservableFakeSimHandler):
            def __init__(self) -> None:
                super().__init__()
                self.sessions: dict[str, dict[str, Any]] = {}

            def create_session(self, params: dict[str, Any]) -> dict[str, Any]:
                sid = f"multi-{len(self.sessions) + 1}"
                sess = {
                    "session_id": sid,
                    "task_name": params.get("task_name", "align_blocks"),
                    "task_names": [params.get("task_name", "align_blocks")],
                    "num_envs": 1,
                    "mode": params.get("mode", "train"),
                }
                self.sessions[sid] = sess
                return dict(sess)

            def close_session(self, session_id: str) -> dict[str, Any]:
                self.sessions.pop(session_id, None)
                return {"ok": True, "session_id": session_id}

            def reset(self, session_id: str, params: dict[str, Any]) -> dict[str, Any]:
                return {
                    "session_id": session_id,
                    "batch_id": f"b-{session_id}",
                    "is_partial": False,
                    "env_ids": [0],
                    "episode_ids": [f"ep-{session_id}"],
                    "all_episode_ids": [f"ep-{session_id}"],
                    "task_names": ["align_blocks"],
                    "seeds": [1],
                    "layout_ids": [None],
                    "observations": [{"env_idx": 0}],
                    "state_digests": ["d"],
                    "instructions": ["do"],
                    "infos": [{"env_idx": 0}],
                }

            def step(
                self, session_id: str, actions: Any, *, batch_id: str | None = None
            ) -> dict[str, Any]:
                return {
                    "session_id": session_id,
                    "batch_id": batch_id or f"b-{session_id}",
                    "episode_ids": [f"ep-{session_id}"],
                    "step_counts": [1],
                    "observations": [{"env_idx": 0}],
                    "rewards": [0.9],
                    "terminated": [False],
                    "truncated": [False],
                    "dones": [False],
                    "reward_breakdown": [{"progress": 0.9}],
                    "infos": [{"env_idx": 0}],
                }

        # 1) Active eval session survives >64 subsequent train session creations without clear()
        handler = _MultiSessionHandler()
        server = SimWsServer(handler, SimServerConfig(host="127.0.0.1", port=0))
        await server.start()
        client = AsyncSimClient(
            SimClientConfig(url=server.url, request_timeout_s=5.0),
            status_fn=lambda *_args: None,
        )
        await client.connect()
        try:
            eval_sess = await client.create_session(
                task_name="align_blocks", num_envs=1, mode="eval"
            )
            eval_sid = eval_sess["session_id"]
            await client.reset(session_id=eval_sid, seeds=[1])

            for _ in range(70):
                await client.create_session(
                    task_name="align_blocks", num_envs=1, mode="train"
                )

            step_eval = await client.step(
                np.zeros((1, 4), dtype=np.float32), session_id=eval_sid
            )
            self.assertNotIn("rewards", step_eval)
            self.assertNotIn("reward_breakdown", step_eval)
        finally:
            await client.close()
            await server.stop()

        # 2) LRU keeps touched active eval session alive even when cap is small
        handler2 = _MultiSessionHandler()
        server2 = SimWsServer(
            handler2,
            SimServerConfig(host="127.0.0.1", port=0, max_tracked_session_modes=3),
        )
        await server2.start()
        client2 = AsyncSimClient(
            SimClientConfig(url=server2.url, request_timeout_s=5.0),
            status_fn=lambda *_args: None,
        )
        await client2.connect()
        try:
            eval_sid2 = (
                await client2.create_session(
                    task_name="align_blocks", num_envs=1, mode="eval"
                )
            )["session_id"]
            await client2.reset(session_id=eval_sid2, seeds=[1])

            for _ in range(5):
                # Touch active eval session as new short sessions arrive
                step_eval2 = await client2.step(
                    np.zeros((1, 4), dtype=np.float32), session_id=eval_sid2
                )
                self.assertNotIn("rewards", step_eval2)
                await client2.create_session(
                    task_name="align_blocks", num_envs=1, mode="train"
                )

            step_final = await client2.step(
                np.zeros((1, 4), dtype=np.float32), session_id=eval_sid2
            )
            self.assertNotIn("rewards", step_final)
            self.assertLessEqual(len(server2._session_modes), 3)
        finally:
            await client2.close()
            await server2.stop()


class TestLockFreeObserveAndEvalRunner(unittest.TestCase):
    def _start_main_thread_server(
        self, handler: FakeSimHandler
    ) -> tuple[SimWsServer, threading.Thread]:
        dispatcher = MainThreadDispatcher()
        server = SimWsServer(
            handler,
            SimServerConfig(host="127.0.0.1", port=0),
            dispatcher=dispatcher,
        )
        ready = threading.Event()

        def _owner_thread() -> None:
            handler.owner_thread_id = threading.get_ident()
            server.serve_forever_main_thread(
                install_signal_handlers=False,
                on_ready=lambda _srv: ready.set(),
            )

        t = threading.Thread(target=_owner_thread, daemon=True)
        t.start()
        self.assertTrue(ready.wait(timeout=5.0))
        return server, t

    def test_concurrent_observe_does_not_block_during_step_chunk(self) -> None:
        handler = ObservableFakeSimHandler()
        handler.block_step_release = threading.Event()
        server, owner_thread = self._start_main_thread_server(handler)
        try:
            with SimClient(
                server.url, request_timeout_s=10.0, status_fn=lambda *_a: None
            ) as client:
                client.create_session(
                    task_name="align_blocks", num_envs=2, mode="eval", image_encoding="jpeg"
                )
                client.reset(seeds=[7, 8])

                step_result: dict[str, Any] = {}
                step_errors: list[BaseException] = []

                def _run_chunk() -> None:
                    try:
                        step_result["res"] = client.step_chunk(
                            np.full((2, 3, 4), 0.5, dtype=np.float32)
                        )
                    except BaseException as exc:
                        step_errors.append(exc)

                chunk_thread = threading.Thread(target=_run_chunk, daemon=True)
                chunk_thread.start()
                self.assertTrue(handler.block_step_entered.wait(timeout=5.0))

                # While step_chunk is blocked mid-chunk on owner thread (after step 1 of 3),
                # System 2 observe() returns immediately with the live mid-chunk frame!
                t0 = time.monotonic()
                obs_snap = client.observe()
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 1.0)
                self.assertEqual(obs_snap["step_counts"], [1, 1])
                self.assertEqual(len(obs_snap["observations"]), 2)
                self.assertNotIn("rewards", obs_snap)
                self.assertGreater(
                    int(obs_snap["observations"][0]["vision"]["head_cam"]["color"][0, 0, 0]),
                    200,
                )

                handler.block_step_release.set()
                chunk_thread.join(timeout=5.0)
                self.assertFalse(step_errors)
                self.assertIn("res", step_result)
        finally:
            server.request_stop()
            owner_thread.join(timeout=5.0)

    def test_remote_task_env_isolation_subset_batching_and_validation(self) -> None:
        handler = ObservableFakeSimHandler()
        server, owner_thread = self._start_main_thread_server(handler)
        try:
            with SimClient(
                server.url, request_timeout_s=5.0, status_fn=lambda *_a: None
            ) as client:
                spec = client.describe_task("align_blocks", env_cfg_type="single_arm")
                client.create_session(
                    task_name="align_blocks",
                    env_cfg_type="single_arm",
                    num_envs=2,
                    mode="eval",
                    max_steps=[1, 3],
                )
                rst = client.reset(seeds=[1, 2])
                task_env = RemoteTaskEnv.from_reset_result(
                    client,
                    rst,
                    action_type="joint",
                    task_spec=spec,
                    deploy_cfg={"env_cfg_type": "single_arm", "evaluation_id": "eval-1"},
                )

                # Restricted facade must NOT expose examiner controls or raw client
                for forbidden in (
                    "create_session",
                    "close_session",
                    "reset",
                    "score",
                    "finish",
                    "abort",
                    "client",
                    "_client",
                    "_sim_client",
                ):
                    self.assertFalse(hasattr(task_env, forbidden))

                # Cached get_obs returns cloned copies so mutation cannot poison cache
                obs0 = task_env.get_obs()
                obs0["vision"]["head_cam"]["color"][:] = 0
                obs0_again = task_env.get_obs()
                self.assertEqual(int(obs0_again["vision"]["head_cam"]["color"][0, 0, 0]), 220)

                # action_chunks validation reads robot_action_dim_info & action_type cleanly
                act_dict = {
                    "arm_joint_state": np.array([0.2, 0.2, 0.2], dtype=np.float32),
                    "ee_joint_state": np.array([0.5], dtype=np.float32),
                }
                validate_action_chunk([act_dict], task_env)
                validate_action_batch([[act_dict], [act_dict]], 2, task_env)

                # Step 1: both envs active; env 0 hits max_steps=1 and finishes
                task_env.take_action_batch([act_dict, act_dict], [0, 1])
                self.assertEqual(task_env.get_running_env_idx_list(), [1])
                self.assertFalse(task_env.is_episode_end())

                # Step 2: only active subset [1] passed; RemoteTaskEnv fills None for done env 0
                chunk_out = task_env.take_action_chunk_batch(
                    [[act_dict, act_dict]],
                    env_idx_list=[1],
                    return_intermediate_obs=True,
                )
                self.assertTrue(task_env.is_episode_end())
                self.assertEqual(task_env.get_running_env_idx_list(), [])
                self.assertEqual(chunk_out["executed_steps"][1], 2)
                self.assertEqual(len(chunk_out["intermediate_observations"]), 2)
                client.finish()
                client.close_session()
        finally:
            server.request_stop()
            owner_thread.join(timeout=5.0)

    def test_eval_runner_new_eval_policy_py_and_tail_batch_padding(self) -> None:
        handler = ObservableFakeSimHandler(eval_layout_ids=[10, 20, 30])
        server, owner_thread = self._start_main_thread_server(handler)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                policy_dir = Path(tmpdir) / "my_dual_sys_policy"
                policy_dir.mkdir(parents=True)
                (policy_dir / "deploy.yml").write_text(
                    "policy_name: my_dual_sys_policy\neval_batch: true\n",
                    encoding="utf-8",
                )
                # Minimal 2-function eval_policy.py (+ optional close_policy)
                (policy_dir / "eval_policy.py").write_text(
                    "import numpy as np\n"
                    "EVENTS = []\n"
                    "def init_policy(cfg):\n"
                    "    EVENTS.append(('init', cfg['task_name']))\n"
                    "    return {'episodes': 0, 'action_val': 1.0}\n"
                    "def eval_one_episode(TASK_ENV, ctx):\n"
                    "    ctx['episodes'] += 1\n"
                    "    live = TASK_ENV.observe()\n"
                    "    assert 'vision' in live\n"
                    "    while not TASK_ENV.is_episode_end():\n"
                    "        ids = TASK_ENV.get_running_env_idx_list()\n"
                    "        chunks = [np.full((2, 4), ctx['action_val'], dtype=np.float32) for _ in ids]\n"
                    "        TASK_ENV.take_action_chunk_batch(chunks, ids)\n"
                    "def close_policy(ctx):\n"
                    "    EVENTS.append(('close', ctx['episodes']))\n",
                    encoding="utf-8",
                )

                loaded = load_policy("my_dual_sys_policy", policy_root=tmpdir)
                self.assertEqual(loaded.kind, "eval_policy")
                self.assertTrue(loaded.supports_batch)

                result = EvalRunner().run(
                    loaded,
                    EvalRunConfig(
                        sim_url=server.url,
                        task_name="align_blocks",
                        env_cfg_type="single_arm",
                        num_envs=2,  # 3 layouts -> batches [10, 20] and [30 (+pad)]
                        policy_root=tmpdir,
                    ),
                )
                # Tail padding must NOT be double-counted!
                self.assertEqual(result.policy_kind, "eval_policy")
                self.assertEqual(result.num_episodes, 3)
                self.assertEqual([e["layout_id"] for e in result.episodes], [10, 20, 30])
                self.assertEqual(result.success_count, 3)
                self.assertAlmostEqual(result.success_rate, 1.0)
                self.assertEqual(handler.last_reset_layout_ids, [[10, 20], [30, 30]])
        finally:
            server.request_stop()
            owner_thread.join(timeout=5.0)

    def test_eval_runner_legacy_model_deploy_zero_code_change(self) -> None:
        handler = ObservableFakeSimHandler()
        server, owner_thread = self._start_main_thread_server(handler)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                policy_dir = Path(tmpdir) / "legacy_act_like"
                policy_dir.mkdir(parents=True)
                (policy_dir / "deploy.yml").write_text(
                    "policy_name: legacy_act_like\neval_batch: true\n",
                    encoding="utf-8",
                )
                (policy_dir / "model.py").write_text(
                    "import numpy as np\n"
                    "class Model:\n"
                    "    def __init__(self, cfg):\n"
                    "        self.cfg = cfg\n"
                    "        self.resets = 0\n"
                    "        self.trial_ends = []\n"
                    "        self.closed = False\n"
                    "        self._cached_act = {'arm_joint_state': np.array([1.0, 1.0, 1.0], dtype=np.float32), 'ee_joint_state': np.array([1.0], dtype=np.float32)}\n"
                    "    def reset(self):\n"
                    "        self.resets += 1\n"
                    "    def update_obs_batch(self, obs_list):\n"
                    "        assert len(obs_list) >= 1\n"
                    "    def get_action_batch(self, env_idx_list=None):\n"
                    "        n = len(env_idx_list) if env_idx_list is not None else 1\n"
                    "        return [[self._cached_act, self._cached_act] for _ in range(n)]\n"
                    "    def on_trial_end(self, payload):\n"
                    "        self.trial_ends.append(payload)\n"
                    "    def close(self):\n"
                    "        self.closed = True\n",
                    encoding="utf-8",
                )
                # Standard legacy ACT-style deploy.py with zero modifications
                (policy_dir / "deploy.py").write_text(
                    "from XPolicyLab.utils.action_chunks import validate_action_batch\n"
                    "def eval_one_episode(TASK_ENV, model_client):\n"
                    "    raise NotImplementedError\n"
                    "def eval_one_episode_batch(TASK_ENV, model_client):\n"
                    "    model_client.call(func_name='prepare_case', obs={'task': TASK_ENV.task_name})\n"
                    "    model_client.call(func_name='reset')\n"
                    "    while not TASK_ENV.is_episode_end():\n"
                    "        ids = TASK_ENV.get_running_env_idx_list()\n"
                    "        if not ids:\n"
                    "            break\n"
                    "        obs_list = TASK_ENV.get_obs_batch(ids)\n"
                    "        model_client.call(func_name='update_obs_batch', obs=obs_list)\n"
                    "        actions = model_client.call(func_name='get_action_batch', obs=ids)\n"
                    "        chunk_size = validate_action_batch(actions, len(ids), TASK_ENV)\n"
                    "        for k in range(chunk_size):\n"
                    "            step_acts = [env_a[k] for env_a in actions]\n"
                    "            TASK_ENV.take_action_batch(step_acts, ids)\n"
                    "            if TASK_ENV.is_episode_end() or k + 1 == chunk_size:\n"
                    "                break\n"
                    "            running = set(TASK_ENV.get_running_env_idx_list())\n"
                    "            active = [i for i, e in enumerate(ids) if e in running]\n"
                    "            actions = [actions[i] for i in active]\n"
                    "            ids = [ids[i] for i in active]\n"
                    "            if not ids:\n"
                    "                break\n"
                    "            model_client.call(func_name='update_obs_batch', obs=TASK_ENV.get_obs_batch(ids))\n"
                    "    model_client.call(func_name='trial_end', obs={'done': True})\n",
                    encoding="utf-8",
                )

                loaded = load_policy("legacy_act_like", policy_root=tmpdir)
                self.assertEqual(loaded.kind, "legacy")
                self.assertTrue(loaded.supports_batch)

                result = EvalRunner().run(
                    loaded,
                    EvalRunConfig(
                        sim_url=server.url,
                        task_name="align_blocks",
                        env_cfg_type="single_arm",
                        num_envs=2,
                        seeds=[101, 102],
                        policy_root=tmpdir,
                    ),
                )
                self.assertEqual(result.policy_kind, "legacy")
                self.assertEqual(result.num_episodes, 2)
                self.assertEqual(result.success_count, 2)
                self.assertAlmostEqual(result.success_rate, 1.0)
        finally:
            server.request_stop()
            owner_thread.join(timeout=5.0)

    def test_local_model_client_routes_trial_end_and_isolates_results(self) -> None:
        class _DummyModel:
            def __init__(self) -> None:
                self.arr = np.array([1.0, 2.0], dtype=np.float32)
                self.ended: list[dict[str, Any]] = []

            def reset(self) -> None:
                pass

            def get_action(self) -> list[dict[str, Any]]:
                return [{"a": self.arr}]

            def on_trial_end(self, payload: dict[str, Any]) -> str:
                self.ended.append(payload)
                return "ack"

        m = _DummyModel()
        mc = LocalModelClient(m)
        self.assertIsNone(mc.call(func_name="prepare_case", obs={"x": 1}))
        res = mc.call(func_name="get_action")
        res[0]["a"][:] = 99.0
        # Model's internal array must remain untouched
        np.testing.assert_allclose(m.arr, [1.0, 2.0])
        self.assertEqual(mc.call(func_name="trial_end", obs={"ok": True}), "ack")
        self.assertEqual(m.ended, [{"ok": True}])

    def test_policy_from_functions_single_env_fallback_observe(self) -> None:
        # Legacy handler WITHOUT observe(): RemoteTaskEnv.observe() falls back to cache
        handler = FakeSimHandler()
        server, owner_thread = self._start_main_thread_server(handler)
        try:
            init_calls = 0
            close_calls = 0

            def _init(cfg: dict[str, Any]) -> dict[str, Any]:
                nonlocal init_calls
                init_calls += 1
                return {"step_val": 1.0}

            def _run(env: RemoteTaskEnv, ctx: dict[str, Any]) -> None:
                obs = env.observe(fallback_to_cache=True)
                self.assertIn("vision", obs)
                while not env.is_episode_end():
                    env.take_action(np.full((4,), ctx["step_val"], dtype=np.float32))

            def _close(_ctx: dict[str, Any]) -> None:
                nonlocal close_calls
                close_calls += 1

            pol = policy_from_functions(
                "inline_agent",
                init_policy=_init,
                eval_one_episode=_run,
                close_policy=_close,
                supports_batch=False,
            )
            res = EvalRunner().run(
                pol,
                EvalRunConfig(
                    sim_url=server.url,
                    task_name="align_blocks",
                    num_envs=4,  # capped to 1 because supports_batch=False
                    seeds=[1, 2],
                ),
            )
            self.assertEqual(init_calls, 1)
            self.assertEqual(close_calls, 1)
            self.assertEqual(res.num_episodes, 2)
            self.assertEqual(res.success_count, 2)
        finally:
            server.request_stop()
            owner_thread.join(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
