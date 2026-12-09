"""Unified policy loading: new ``eval_policy.py`` contract + legacy ``model.py``/``deploy.py`` compatibility.

New policy contract (minimal 2-function interface in ``policy/<POLICY>/eval_policy.py``):
- ``init_policy(cfg: dict) -> ctx``: called once per evaluation run.
- ``eval_one_episode(TASK_ENV, ctx) -> None``: called once per episode/batch.
- Optional ``eval_one_episode_batch(TASK_ENV, ctx)`` (if omitted when
  ``eval_batch=True``, ``eval_one_episode`` is invoked directly).
- Optional ``close_policy(ctx)``: called once on shutdown.

Legacy policy compatibility (zero code changes for existing ``model.py`` + ``deploy.py``):
- Instantiates ``Model(cfg)`` in-process inside the policy environment and wraps
  it in :class:`LocalModelClient`, eliminating the redundant ``PolicyServer`` hop.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import yaml

from client_server.ws.sim_service.task_env import clone_obs_data


DEFAULT_EVAL_POLICY_FILE = "eval_policy.py"


def _default_policy_root() -> Path:
    return Path(__file__).resolve().parents[3] / "policy"


def _load_module_from_file(module_name: str, file_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {module_name!r} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_deploy_yml(policy_dir: Path) -> dict[str, Any]:
    yml_path = policy_dir / "deploy.yml"
    if not yml_path.is_file():
        return {}
    with yml_path.open("r", encoding="utf-8") as fp:
        data = yaml.safe_load(fp) or {}
    if not isinstance(data, dict):
        raise ValueError(f"deploy.yml must be a YAML mapping: {yml_path}")
    return data


class LocalModelClient:
    """In-process ``model_client`` shim for legacy ``model.py`` + ``deploy.py`` adapters.

    Matches :class:`WsModelClient` / :class:`PolicyServer` call semantics:
    - ``call(func_name="reset")`` -> ``model.reset()``
    - ``call(func_name="prepare_case", obs=dict)`` -> optional ``model.prepare_case(dict)``
    - ``call(func_name="trial_end", obs=dict)`` -> optional ``model.on_trial_end(dict)``
      (falling back to ``model.trial_end(dict)`` if defined)
    - ``call(func_name=<name>, obs=...)`` -> ``getattr(model, <name>)(...)``
    """

    def __init__(self, model: Any, *, snapshot_results: bool = True) -> None:
        self._model = model
        self._snapshot_results = bool(snapshot_results)

    @staticmethod
    def _dict_payload(func_name: str, obs: Any) -> dict[str, Any]:
        if obs is None:
            return {}
        if not isinstance(obs, dict):
            raise TypeError(
                f"{func_name} payload must be a dict or None, got {type(obs).__name__}"
            )
        return dict(obs)

    def _maybe_snapshot(self, result: Any) -> Any:
        if not self._snapshot_results or result is None:
            return result
        return clone_obs_data(result)

    def call(
        self, func_name: str | None = None, obs: Any = None, **kwargs: Any
    ) -> Any:
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(
                f"LocalModelClient.call() only accepts func_name and obs; "
                f"unsupported keyword argument(s): {unexpected}. "
                f"For get_action_batch, pass env indices as obs=env_idx_list."
            )

        if not isinstance(func_name, str) or not func_name or func_name.startswith("_"):
            raise NotImplementedError(f"unsupported model call: {func_name!r}")

        if func_name == "prepare_case":
            hook = getattr(self._model, "prepare_case", None)
            if not callable(hook):
                return None
            return self._maybe_snapshot(hook(self._dict_payload(func_name, obs)))

        if func_name == "reset":
            if obs is not None:
                raise TypeError("reset takes no obs payload")
            method = getattr(self._model, "reset", None)
            if not callable(method):
                raise AttributeError("model.reset is not callable")
            return self._maybe_snapshot(method())

        if func_name == "trial_end":
            payload = self._dict_payload(func_name, obs)
            hook = getattr(self._model, "on_trial_end", None)
            if not callable(hook):
                hook = getattr(self._model, "trial_end", None)
            if not callable(hook):
                return None
            return self._maybe_snapshot(hook(payload))

        method = getattr(self._model, func_name, None)
        if not callable(method):
            raise AttributeError(f"no model method named {func_name!r}")
        if func_name in {"update_obs", "update_obs_batch", "infer"} and obs is None:
            raise ValueError(f"{func_name} call missing obs")

        result = method() if obs is None else method(obs)
        return self._maybe_snapshot(result)

    def close(self) -> None:
        close_fn = getattr(self._model, "close", None)
        if callable(close_fn):
            close_fn()


@dataclass
class LoadedPolicy:
    """Normalized lifecycle handle for either a new ``eval_policy.py`` or legacy policy."""

    name: str
    kind: Literal["eval_policy", "legacy"]
    init_fn: Callable[[dict[str, Any]], Any]
    run_episode_fn: Callable[[Any, Any], None]
    run_episode_batch_fn: Callable[[Any, Any], None] | None = None
    close_fn: Callable[[Any], None] | None = None
    supports_batch: bool = False
    default_cfg: dict[str, Any] = field(default_factory=dict)

    def init(self, cfg: Mapping[str, Any] | None = None) -> Any:
        merged = dict(self.default_cfg)
        if cfg:
            merged.update(cfg)
        return self.init_fn(merged)

    def run_episode(
        self, task_env: Any, ctx: Any, *, use_batch: bool = False
    ) -> None:
        if use_batch and self.run_episode_batch_fn is not None:
            self.run_episode_batch_fn(task_env, ctx)
            return
        self.run_episode_fn(task_env, ctx)

    def close(self, ctx: Any) -> None:
        if self.close_fn is not None:
            self.close_fn(ctx)


def policy_from_functions(
    name: str,
    *,
    init_policy: Callable[[dict[str, Any]], Any],
    eval_one_episode: Callable[[Any, Any], None],
    eval_one_episode_batch: Callable[[Any, Any], None] | None = None,
    close_policy: Callable[[Any], None] | None = None,
    supports_batch: bool = False,
    default_cfg: Mapping[str, Any] | None = None,
) -> LoadedPolicy:
    """Build a :class:`LoadedPolicy` directly from Python callables."""
    if not callable(init_policy):
        raise TypeError("init_policy must be callable")
    if not callable(eval_one_episode):
        raise TypeError("eval_one_episode must be callable")
    if eval_one_episode_batch is not None and not callable(eval_one_episode_batch):
        raise TypeError("eval_one_episode_batch must be callable or None")
    if close_policy is not None and not callable(close_policy):
        raise TypeError("close_policy must be callable or None")
    return LoadedPolicy(
        name=name,
        kind="eval_policy",
        init_fn=init_policy,
        run_episode_fn=eval_one_episode,
        run_episode_batch_fn=eval_one_episode_batch,
        close_fn=close_policy,
        supports_batch=bool(supports_batch or eval_one_episode_batch is not None),
        default_cfg=dict(default_cfg or {}),
    )


def _loaded_policy_from_eval_module(
    name: str,
    module: ModuleType,
    *,
    base_cfg: dict[str, Any],
    override_cfg: Mapping[str, Any] | None = None,
) -> LoadedPolicy:
    init_fn = getattr(module, "init_policy", None)
    run_fn = getattr(module, "eval_one_episode", None)
    if not callable(init_fn):
        raise AttributeError(
            f"eval_policy module for {name!r} must define callable init_policy(cfg)"
        )
    if not callable(run_fn):
        raise AttributeError(
            f"eval_policy module for {name!r} must define callable eval_one_episode(TASK_ENV, ctx)"
        )
    batch_fn = getattr(module, "eval_one_episode_batch", None)
    if batch_fn is not None and not callable(batch_fn):
        raise AttributeError(
            f"eval_one_episode_batch in {name!r} must be callable"
        )
    close_fn = getattr(module, "close_policy", None)
    if close_fn is not None and not callable(close_fn):
        raise AttributeError(f"close_policy in {name!r} must be callable")

    merged = dict(base_cfg)
    if override_cfg:
        merged.update(override_cfg)

    if "eval_batch" in merged and merged["eval_batch"] is not None:
        supports_batch = bool(merged["eval_batch"])
    elif hasattr(module, "SUPPORTS_BATCH"):
        supports_batch = bool(getattr(module, "SUPPORTS_BATCH"))
    else:
        supports_batch = batch_fn is not None

    return LoadedPolicy(
        name=name,
        kind="eval_policy",
        init_fn=init_fn,
        run_episode_fn=run_fn,
        run_episode_batch_fn=batch_fn,
        close_fn=close_fn,
        supports_batch=supports_batch,
        default_cfg=merged,
    )


def _loaded_policy_from_legacy_modules(
    name: str,
    model_mod: ModuleType,
    deploy_mod: ModuleType,
    *,
    base_cfg: dict[str, Any],
    override_cfg: Mapping[str, Any] | None = None,
    snapshot_results: bool = True,
) -> LoadedPolicy:
    model_cls = getattr(model_mod, "Model", None)
    if not callable(model_cls):
        raise AttributeError(f"legacy model module for {name!r} missing Model class")

    eval_ep = getattr(deploy_mod, "eval_one_episode", None)
    eval_batch = getattr(deploy_mod, "eval_one_episode_batch", None)
    if not callable(eval_ep) and not callable(eval_batch):
        raise AttributeError(
            f"legacy deploy module for {name!r} missing eval_one_episode / eval_one_episode_batch"
        )

    merged = dict(base_cfg)
    if override_cfg:
        merged.update(override_cfg)
    merged.setdefault("policy_name", name)

    def _init(cfg: dict[str, Any]) -> LocalModelClient:
        model = model_cls(cfg)
        return LocalModelClient(model, snapshot_results=snapshot_results)

    def _run_single(task_env: Any, client: LocalModelClient) -> None:
        if not callable(eval_ep):
            raise NotImplementedError(
                f"legacy policy {name!r} does not define eval_one_episode"
            )
        eval_ep(TASK_ENV=task_env, model_client=client)

    run_batch_fn: Callable[[Any, LocalModelClient], None] | None = None
    if callable(eval_batch):

        def _run_batch(task_env: Any, client: LocalModelClient) -> None:
            eval_batch(TASK_ENV=task_env, model_client=client)

        run_batch_fn = _run_batch

    def _close(client: LocalModelClient) -> None:
        client.close()

    supports_batch = bool(merged.get("eval_batch", False)) and callable(eval_batch)
    return LoadedPolicy(
        name=name,
        kind="legacy",
        init_fn=_init,
        run_episode_fn=_run_single,
        run_episode_batch_fn=run_batch_fn,
        close_fn=_close,
        supports_batch=supports_batch,
        default_cfg=merged,
    )


def _resolve_entry_file(policy_dir: Path, entry_name: str) -> Path:
    candidate = (policy_dir / entry_name).resolve()
    root_resolved = policy_dir.resolve()
    if root_resolved != candidate and root_resolved not in candidate.parents:
        raise ValueError(f"entry_file {entry_name!r} must stay within {policy_dir}")
    return candidate


def load_policy(
    policy: str | Path | LoadedPolicy,
    *,
    deploy_cfg: Mapping[str, Any] | None = None,
    policy_root: str | Path | None = None,
    prefer_eval_policy: bool = True,
    snapshot_legacy_results: bool = True,
) -> LoadedPolicy:
    """Resolve and load a policy by ``LoadedPolicy``, file path, or policy name.

    Resolution order for a policy name under ``policy_root`` (defaults to
    ``XPolicyLab/policy``):
    1. ``policy/<name>/eval_policy.py`` (or ``entry_file`` in ``deploy.yml``;
       minimal 2-function contract: ``init_policy`` + ``eval_one_episode``),
       unless ``prefer_eval_policy=False``.
    2. Legacy ``policy/<name>/model.py`` + ``policy/<name>/deploy.py`` wrapped
       in :class:`LocalModelClient` with zero code modification.
    """
    if isinstance(policy, LoadedPolicy):
        return policy

    candidate_path = Path(policy)
    if candidate_path.suffix == ".py" and candidate_path.is_file():
        base_cfg = _load_deploy_yml(candidate_path.parent)
        mod = _load_module_from_file(
            f"_xpl_eval_policy_{candidate_path.stem}_{abs(hash(candidate_path.resolve()))}",
            candidate_path,
        )
        return _loaded_policy_from_eval_module(
            candidate_path.stem,
            mod,
            base_cfg=base_cfg,
            override_cfg=deploy_cfg,
        )

    policy_name = str(policy).strip()
    if not policy_name:
        raise ValueError("policy must be a non-empty policy name, .py path, or LoadedPolicy")

    root = Path(policy_root) if policy_root is not None else _default_policy_root()
    policy_dir = root / policy_name
    if not policy_dir.is_dir():
        raise FileNotFoundError(f"policy directory not found: {policy_dir}")

    base_cfg = _load_deploy_yml(policy_dir)
    use_package_import = policy_root is None

    merged_preview = dict(base_cfg)
    if deploy_cfg:
        merged_preview.update(deploy_cfg)
    raw_entry = merged_preview.get("entry_file")
    entry_name = str(raw_entry).strip() if raw_entry else DEFAULT_EVAL_POLICY_FILE
    entry_file = _resolve_entry_file(policy_dir, entry_name)

    if prefer_eval_policy and entry_file.is_file():
        if use_package_import and entry_file.parent == policy_dir.resolve() and entry_file.suffix == ".py":
            mod = importlib.import_module(
                f"XPolicyLab.policy.{policy_name}.{entry_file.stem}"
            )
        else:
            mod = _load_module_from_file(
                f"_xpl_eval_policy_{policy_name}_{abs(hash(entry_file))}",
                entry_file,
            )
        return _loaded_policy_from_eval_module(
            policy_name,
            mod,
            base_cfg=base_cfg,
            override_cfg=deploy_cfg,
        )
    if raw_entry and prefer_eval_policy:
        raise FileNotFoundError(
            f"declared entry_file {entry_name!r} not found under {policy_dir}"
        )

    model_file = policy_dir / "model.py"
    deploy_file = policy_dir / "deploy.py"
    if model_file.is_file() and deploy_file.is_file():
        if use_package_import:
            model_mod = importlib.import_module(f"XPolicyLab.policy.{policy_name}.model")
            deploy_mod = importlib.import_module(f"XPolicyLab.policy.{policy_name}.deploy")
        else:
            model_mod = _load_module_from_file(
                f"_xpl_legacy_model_{policy_name}_{abs(hash(model_file.resolve()))}",
                model_file,
            )
            deploy_mod = _load_module_from_file(
                f"_xpl_legacy_deploy_{policy_name}_{abs(hash(deploy_file.resolve()))}",
                deploy_file,
            )
        return _loaded_policy_from_legacy_modules(
            policy_name,
            model_mod,
            deploy_mod,
            base_cfg=base_cfg,
            override_cfg=deploy_cfg,
            snapshot_results=snapshot_legacy_results,
        )

    raise FileNotFoundError(
        f"policy {policy_name!r} under {policy_dir} has neither {DEFAULT_EVAL_POLICY_FILE} "
        "nor legacy model.py + deploy.py"
    )
