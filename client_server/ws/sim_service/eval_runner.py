"""Environment-agnostic outer evaluation loop (``EvalRunner``) over ``SimClient``.

Drives any backend implementing ``SimWsServer`` (WonderSim, future RoboTwin,
mock servers, or real-robot servers) while keeping examiner authority
(``create_session`` / ``reset`` / ``finish`` / scoring) outside the policy.

Supports both:
- New ``eval_policy.py`` policies (``init_policy(cfg)`` + ``eval_one_episode(TASK_ENV, ctx)``)
- Legacy ``model.py`` + ``deploy.py`` adapters via :class:`LocalModelClient`
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from client_server.ws.sim_service.client import SimClient
from client_server.ws.sim_service.policy_loader import LoadedPolicy, load_policy
from client_server.ws.sim_service.task_env import RemoteTaskEnv

logger = logging.getLogger(__name__)


@dataclass
class EvalRunConfig:
    sim_url: str
    task_name: str
    env_cfg_type: str | None = None
    num_envs: int | None = None
    seeds: list[int] | None = None
    layout_ids: list[str | int] | None = None
    num_episodes: int | None = None
    seed_start: int = 0
    action_type: str = "joint"
    image_encoding: str = "raw"
    jpeg_quality: int = 95
    max_steps: int | None = None
    record_video: bool = False
    output_subdir: str | None = None
    auth_token: str | None = None
    request_timeout_s: float = 600.0
    force_session: bool = False
    evaluation_id: str | None = None
    eval_batch: bool | None = None
    policy_cfg: dict[str, Any] = field(default_factory=dict)
    policy_root: str | Path | None = None
    prefer_eval_policy: bool = True


@dataclass
class EvalRunResult:
    evaluation_id: str
    policy_name: str
    policy_kind: str
    task_name: str
    env_cfg_type: str | None
    num_episodes: int
    success_count: int
    success_rate: float
    mean_score: float
    mean_steps: float
    episodes: list[dict[str, Any]] = field(default_factory=list)
    raw_batches: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluation_id": self.evaluation_id,
            "policy_name": self.policy_name,
            "policy_kind": self.policy_kind,
            "task_name": self.task_name,
            "env_cfg_type": self.env_cfg_type,
            "num_episodes": self.num_episodes,
            "success_count": self.success_count,
            "success_rate": self.success_rate,
            "mean_score": self.mean_score,
            "mean_steps": self.mean_steps,
            "episodes": list(self.episodes),
        }


def _coerce_seed_from_layout(layout_id: str | int, fallback: int) -> int:
    if isinstance(layout_id, int) and not isinstance(layout_id, bool):
        return int(layout_id)
    try:
        return int(str(layout_id))
    except ValueError:
        return fallback


def _build_exam_schedule(
    config: EvalRunConfig, task_spec: Mapping[str, Any]
) -> list[tuple[int, str | int | None]]:
    """Return ordered list of ``(seed, layout_id)`` items to evaluate."""
    if config.layout_ids is not None:
        layouts = list(config.layout_ids)
        if not layouts:
            raise ValueError("layout_ids must be non-empty when provided")
        if config.seeds is not None:
            if len(config.seeds) != len(layouts):
                raise ValueError(
                    f"seeds length {len(config.seeds)} != layout_ids length {len(layouts)}"
                )
            seeds = [int(s) for s in config.seeds]
        else:
            seeds = [
                _coerce_seed_from_layout(lid, config.seed_start + idx)
                for idx, lid in enumerate(layouts)
            ]
        items = list(zip(seeds, layouts))
        if config.num_episodes is not None:
            items = items[: int(config.num_episodes)]
        return items

    if config.seeds is not None:
        if not config.seeds:
            raise ValueError("seeds must be non-empty when provided")
        seeds = [int(s) for s in config.seeds]
        if config.num_episodes is not None:
            seeds = seeds[: int(config.num_episodes)]
        return [(s, None) for s in seeds]

    # Auto-discover fixed eval layouts from describe_task() when advertised.
    discovered_layouts = task_spec.get("eval_layout_ids") or task_spec.get("layout_ids")
    if isinstance(discovered_layouts, Sequence) and not isinstance(
        discovered_layouts, (str, bytes)
    ):
        layouts = list(discovered_layouts)
        if layouts:
            if config.num_episodes is not None:
                layouts = layouts[: int(config.num_episodes)]
            return [
                (_coerce_seed_from_layout(lid, config.seed_start + idx), lid)
                for idx, lid in enumerate(layouts)
            ]

    count = int(config.num_episodes) if config.num_episodes is not None else 1
    if count < 1:
        raise ValueError(f"num_episodes must be >= 1, got {count}")
    return [(config.seed_start + idx, None) for idx in range(count)]


class EvalRunner:
    """Examiner-side evaluation driver over ``SimClient``."""

    def __init__(self, *, client: SimClient | None = None) -> None:
        self._external_client = client

    def run(
        self,
        policy: str | Path | LoadedPolicy,
        config: EvalRunConfig,
    ) -> EvalRunResult:
        loaded = load_policy(
            policy,
            deploy_cfg=config.policy_cfg,
            policy_root=config.policy_root,
            prefer_eval_policy=config.prefer_eval_policy,
        )
        evaluation_id = config.evaluation_id or f"eval-{uuid4().hex[:12]}"

        owns_client = self._external_client is None
        client = self._external_client or SimClient(
            config.sim_url,
            request_timeout_s=config.request_timeout_s,
            auth_token=config.auth_token,
            auto_connect=True,
        )

        session_opened = False
        ctx_initialized = False
        ctx: Any = None
        try:
            caps = client.capabilities()
            task_spec = client.describe_task(
                config.task_name, env_cfg_type=config.env_cfg_type
            )
            schedule = _build_exam_schedule(config, task_spec)
            if not schedule:
                raise ValueError("empty evaluation schedule")

            use_batch = (
                bool(config.eval_batch)
                if config.eval_batch is not None
                else bool(loaded.supports_batch)
            )
            if not use_batch:
                if config.num_envs is not None and int(config.num_envs) > 1:
                    logger.warning(
                        "policy %r has eval_batch=False; forcing num_envs %s -> 1",
                        loaded.name,
                        config.num_envs,
                    )
                batch_num_envs = 1
            else:
                requested = (
                    int(config.num_envs)
                    if config.num_envs is not None
                    else int(caps.get("default_num_envs") or 1)
                )
                batch_num_envs = max(1, min(requested, len(schedule)))

            resolved_env_cfg = config.env_cfg_type or task_spec.get("env_cfg_type")
            sess = client.create_session(
                task_name=config.task_name,
                env_cfg_type=resolved_env_cfg,
                num_envs=batch_num_envs,
                mode="eval",
                action_type=config.action_type,
                image_encoding=config.image_encoding,
                jpeg_quality=config.jpeg_quality,
                max_steps=config.max_steps,
                auto_reset=False,
                output_subdir=config.output_subdir,
                force=config.force_session,
            )
            session_opened = True
            active_num_envs = int(sess.get("num_envs", batch_num_envs))

            safe_deploy_cfg: dict[str, Any] = {
                "policy_name": loaded.name,
                "task_name": config.task_name,
                "env_cfg_type": sess.get("env_cfg_type", resolved_env_cfg),
                "action_type": config.action_type,
                "evaluation_id": evaluation_id,
                "eval_batch": use_batch,
                "num_envs": active_num_envs,
            }
            init_cfg = dict(safe_deploy_cfg)
            init_cfg.update(config.policy_cfg)

            ctx = loaded.init(init_cfg)
            ctx_initialized = True

            episodes: list[dict[str, Any]] = []
            raw_batches: list[dict[str, Any]] = []
            ep_global_idx = 0

            for offset in range(0, len(schedule), active_num_envs):
                batch_items = schedule[offset : offset + active_num_envs]
                real_count = len(batch_items)
                padded = list(batch_items)
                while len(padded) < active_num_envs:
                    padded.append(batch_items[-1])

                batch_seeds = [int(s) for s, _lid in padded]
                has_layouts = any(lid is not None for _s, lid in padded)
                batch_layouts = [lid for _s, lid in padded] if has_layouts else None

                rst = client.reset(
                    seeds=batch_seeds,
                    layout_ids=batch_layouts,
                    max_steps=config.max_steps,
                    record_video=config.record_video,
                )
                task_env = RemoteTaskEnv.from_reset_result(
                    client,
                    rst,
                    action_type=config.action_type,
                    task_spec=task_spec,
                    deploy_cfg=safe_deploy_cfg,
                )

                try:
                    loaded.run_episode(
                        task_env, ctx, use_batch=use_batch and active_num_envs > 1
                    )
                except BaseException as exc:
                    try:
                        client.abort(reason=f"policy raised {type(exc).__name__}: {exc}")
                    except Exception:
                        pass
                    raise

                fin = client.finish()
                raw_batches.append(fin)

                fin_success = list(fin.get("goal_success") or [False] * active_num_envs)
                fin_scores = list(fin.get("scores") or [0.0] * active_num_envs)
                fin_steps = list(fin.get("step_counts") or [0] * active_num_envs)
                fin_reasons = list(
                    fin.get("terminal_reasons") or [None] * active_num_envs
                )
                fin_digests = list(
                    fin.get("state_digests") or rst.get("state_digests") or [None] * active_num_envs
                )
                fin_ep_ids = list(
                    fin.get("episode_ids") or rst.get("episode_ids") or [None] * active_num_envs
                )
                fin_artifacts = fin.get("artifacts")
                fin_videos = fin.get("video_paths")

                for slot in range(real_count):
                    seed_val, layout_val = batch_items[slot]
                    videos: Any = None
                    if isinstance(fin_artifacts, list) and slot < len(fin_artifacts):
                        art = fin_artifacts[slot]
                        videos = art.get("videos") if isinstance(art, Mapping) else art
                    elif isinstance(fin_videos, list) and slot < len(fin_videos):
                        videos = fin_videos[slot]

                    episodes.append(
                        {
                            "index": ep_global_idx,
                            "seed": seed_val,
                            "layout_id": layout_val,
                            "episode_id": fin_ep_ids[slot] if slot < len(fin_ep_ids) else None,
                            "success": bool(fin_success[slot]) if slot < len(fin_success) else False,
                            "score": float(fin_scores[slot]) if slot < len(fin_scores) else 0.0,
                            "steps": int(fin_steps[slot]) if slot < len(fin_steps) else 0,
                            "terminal_reason": (
                                fin_reasons[slot] if slot < len(fin_reasons) else None
                            ),
                            "state_digest": (
                                fin_digests[slot] if slot < len(fin_digests) else None
                            ),
                            "videos": videos,
                        }
                    )
                    ep_global_idx += 1

            total = len(episodes)
            success_count = sum(1 for e in episodes if e["success"])
            mean_score = sum(e["score"] for e in episodes) / total if total else 0.0
            mean_steps = sum(e["steps"] for e in episodes) / total if total else 0.0
            return EvalRunResult(
                evaluation_id=evaluation_id,
                policy_name=loaded.name,
                policy_kind=loaded.kind,
                task_name=config.task_name,
                env_cfg_type=resolved_env_cfg,
                num_episodes=total,
                success_count=success_count,
                success_rate=(success_count / total) if total else 0.0,
                mean_score=mean_score,
                mean_steps=mean_steps,
                episodes=episodes,
                raw_batches=raw_batches,
            )
        finally:
            if ctx_initialized:
                try:
                    loaded.close(ctx)
                except Exception:
                    logger.exception("policy close_policy() failed")
            if session_opened:
                try:
                    client.close_session()
                except Exception:
                    logger.debug("close_session() during cleanup failed", exc_info=True)
            if owns_client:
                try:
                    client.close()
                except Exception:
                    logger.debug("SimClient.close() during cleanup failed", exc_info=True)


def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def _parse_str_or_int_list(raw: str | None) -> list[str | int] | None:
    if not raw:
        return None
    out: list[str | int] = []
    for item in raw.split(","):
        s = item.strip()
        if not s:
            continue
        try:
            out.append(int(s))
        except ValueError:
            out.append(s)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run unified ENV-as-Server evaluation via XPolicyLab SimClient."
    )
    parser.add_argument("--url", required=True, help="SimWsServer WebSocket URL")
    parser.add_argument(
        "--policy",
        required=True,
        help="Policy name under policy/ or path to an eval_policy.py file",
    )
    parser.add_argument("--task", required=True, help="Task name / selector")
    parser.add_argument("--env-cfg-type", dest="env_cfg_type", default=None)
    parser.add_argument("--num-envs", dest="num_envs", type=int, default=None)
    parser.add_argument("--num-episodes", dest="num_episodes", type=int, default=None)
    parser.add_argument("--seeds", default=None, help="Comma-separated integer seeds")
    parser.add_argument(
        "--layout-ids", dest="layout_ids", default=None, help="Comma-separated layout IDs"
    )
    parser.add_argument("--seed-start", dest="seed_start", type=int, default=0)
    parser.add_argument("--action-type", dest="action_type", default="joint")
    parser.add_argument("--image-encoding", dest="image_encoding", default="raw")
    parser.add_argument("--jpeg-quality", dest="jpeg_quality", type=int, default=95)
    parser.add_argument("--max-steps", dest="max_steps", type=int, default=None)
    parser.add_argument("--record-video", dest="record_video", action="store_true")
    parser.add_argument("--output-subdir", dest="output_subdir", default=None)
    parser.add_argument("--auth-token", dest="auth_token", default=None)
    parser.add_argument("--force-session", dest="force_session", action="store_true")
    parser.add_argument("--output-json", dest="output_json", default=None)
    args = parser.parse_args(argv)

    cfg = EvalRunConfig(
        sim_url=args.url,
        task_name=args.task,
        env_cfg_type=args.env_cfg_type,
        num_envs=args.num_envs,
        seeds=_parse_int_list(args.seeds),
        layout_ids=_parse_str_or_int_list(args.layout_ids),
        num_episodes=args.num_episodes,
        seed_start=args.seed_start,
        action_type=args.action_type,
        image_encoding=args.image_encoding,
        jpeg_quality=args.jpeg_quality,
        max_steps=args.max_steps,
        record_video=args.record_video,
        output_subdir=args.output_subdir,
        auth_token=args.auth_token,
        force_session=args.force_session,
    )
    result = EvalRunner().run(args.policy, cfg)
    summary_json = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    print(summary_json)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(summary_json + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
