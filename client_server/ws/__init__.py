"""WebSocket RPC transports: PolicyService (env->policy) and SimService (RL->sim)."""

from __future__ import annotations

from typing import Any

from client_server.ws.core.exceptions import (
    ErrorCode,
    ServerRestartedError,
    WsError,
)
from client_server.ws.core.frame import RpcFrame
from client_server.ws.policy_service.client import (
    PolicyEvalClient,
    PolicyEvalClientConfig,
    WsModelClient,
)
from client_server.ws.policy_service.messages import MessageType
from client_server.ws.policy_service.schemas import Frame
from client_server.ws.sim_service.client import (
    AsyncSimClient,
    SimClient,
    SimClientConfig,
)
from client_server.ws.sim_service.dispatcher import MainThreadDispatcher
from client_server.ws.sim_service.eval_runner import (
    EvalRunConfig,
    EvalRunner,
    EvalRunResult,
)
from client_server.ws.sim_service.messages import SimMessageType
from client_server.ws.sim_service.policy_loader import (
    LoadedPolicy,
    LocalModelClient,
    load_policy,
    policy_from_functions,
)
from client_server.ws.sim_service.protocol import (
    ObservableSimEnvHandler,
    SimEnvHandler,
)
from client_server.ws.sim_service.task_env import RemoteTaskEnv

__all__ = [
    "AsyncSimClient",
    "ErrorCode",
    "EvalRunConfig",
    "EvalRunResult",
    "EvalRunner",
    "Frame",
    "LoadedPolicy",
    "LocalModelClient",
    "MainThreadDispatcher",
    "MessageType",
    "ObservableSimEnvHandler",
    "PolicyEvalClient",
    "PolicyEvalClientConfig",
    "PolicyServer",
    "PolicyServerConfig",
    "RemoteTaskEnv",
    "RpcFrame",
    "ServerRestartedError",
    "SimClient",
    "SimClientConfig",
    "SimEnvHandler",
    "SimMessageType",
    "SimServerConfig",
    "SimWsServer",
    "WsError",
    "WsModelClient",
    "load_policy",
    "policy_from_functions",
]


def __getattr__(name: str) -> Any:
    if name == "PolicyServer":
        from client_server.ws.policy_service.server import PolicyServer

        return PolicyServer
    if name == "PolicyServerConfig":
        from client_server.ws.policy_service.server import PolicyServerConfig

        return PolicyServerConfig
    if name == "SimWsServer":
        from client_server.ws.sim_service.server import SimWsServer

        return SimWsServer
    if name == "SimServerConfig":
        from client_server.ws.sim_service.server import SimServerConfig

        return SimServerConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
