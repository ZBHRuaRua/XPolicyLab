"""End-to-end and unit tests for ``client_server.ws.sim_service``.

Run from the checkout with:
    python -m unittest discover -s tests -p 'test_ws_sim_service.py' -v
"""

from __future__ import annotations

import asyncio
import json
import threading
import unittest
import urllib.error
import urllib.request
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
    MainThreadDispatcher,
    SimClient,
    SimClientConfig,
    SimMessageType,
    SimServerConfig,
    SimWsServer,
)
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


if __name__ == "__main__":
    unittest.main()
