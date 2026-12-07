"""msgpack + NumPy + torch.Tensor codec for WebSocket binary frames."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any, TypeVar

import msgpack
import msgpack_numpy
import numpy as np
from pydantic import ValidationError

from client_server.ws.core.exceptions import ErrorCode, WsError
from client_server.ws.core.frame import RpcFrame

TFrame = TypeVar("TFrame")


def _tensor_to_numpy(obj: Any) -> Any:
    """Convert a torch.Tensor to numpy, or return obj unchanged.

    Looks up torch in sys.modules rather than importing it so lightweight
    clients do not pay a multi-second torch import (and CUDA init) just to
    serialize observations or actions.
    """
    torch = sys.modules.get("torch")
    if torch is None or not isinstance(obj, torch.Tensor):
        return obj
    tensor = obj.detach().cpu()
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.float()
    return tensor.numpy()


def _encode_numpy(obj: Any) -> Any:
    obj = _tensor_to_numpy(obj)
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == "O":
            raise WsError(
                ErrorCode.INVALID_FRAME, "object dtype numpy arrays are not supported"
            )
        return msgpack_numpy.encode(obj)
    if isinstance(obj, np.generic):
        if obj.dtype.kind == "O":
            raise WsError(
                ErrorCode.INVALID_FRAME, "object dtype numpy scalars are not supported"
            )
    return msgpack_numpy.encode(obj)


def _normalize_map_keys(mapping: dict[Any, Any]) -> dict[Any, Any]:
    """Match legacy JSON codec: int-keyed maps arrive with str keys."""
    if all(isinstance(key, str) for key in mapping):
        return mapping
    out: dict[Any, Any] = {}
    for key, value in mapping.items():
        if isinstance(key, int) and not isinstance(key, bool):
            key = str(key)
        if key in out:
            raise ValueError(
                f"duplicate map key after int->str normalization: {key!r}"
            )
        out[key] = value
    return out


def _decode_numpy(obj: dict[Any, Any]) -> Any:
    if obj.get(b"nd") is True and obj.get(b"kind") == b"O":
        raise ValueError("object dtype numpy arrays are not supported")
    decoded = msgpack_numpy.decode(obj)
    if isinstance(decoded, np.ndarray) and decoded.dtype.kind == "O":
        raise ValueError("object dtype numpy arrays are not supported")
    if isinstance(decoded, dict):
        decoded = _normalize_map_keys(decoded)
    return decoded


def encode_frame(frame: Any) -> bytes:
    """Encode a Frame/RpcFrame (anything with ``to_wire_dict``) or raw dict."""
    if hasattr(frame, "to_wire_dict") and callable(frame.to_wire_dict):
        wire = frame.to_wire_dict()
    elif isinstance(frame, dict):
        wire = dict(frame)
    else:
        raise WsError(
            ErrorCode.INVALID_FRAME,
            f"unsupported frame object type: {type(frame).__name__}",
        )
    try:
        return msgpack.packb(wire, default=_encode_numpy, use_bin_type=True)
    except WsError:
        raise
    except Exception as exc:
        raise WsError(ErrorCode.INVALID_FRAME, f"msgpack encode failed: {exc}") from exc


def decode_frame(data: bytes) -> dict[str, Any]:
    try:
        obj = msgpack.unpackb(
            data,
            raw=False,
            strict_map_key=False,
            object_hook=_decode_numpy,
        )
    except Exception as exc:
        raise WsError(ErrorCode.INVALID_FRAME, f"msgpack decode failed: {exc}") from exc
    if not isinstance(obj, dict):
        raise WsError(ErrorCode.INVALID_FRAME, "frame must be a msgpack map")
    return obj


def decode_envelope_as(
    data: bytes, parser: Callable[[dict[str, Any]], TFrame]
) -> TFrame:
    try:
        return parser(decode_frame(data))
    except WsError:
        raise
    except (TypeError, ValueError, ValidationError) as exc:
        raise WsError(
            ErrorCode.INVALID_FRAME, f"invalid frame envelope: {exc}"
        ) from exc


def decode_rpc_frame(data: bytes) -> RpcFrame:
    return decode_envelope_as(data, RpcFrame.from_wire_dict)
