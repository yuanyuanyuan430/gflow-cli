"""NDJSON JSON-RPC 2.0 framing and domain error codecs for `flowd`."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from gflow_cli.api.dto import CreditsInfo, ProjectInfo

JSONRPC_VERSION = "2.0"
MAX_LINE_BYTES = 16 * 1024 * 1024

ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603
ERR_DOMAIN = -32000


class DaemonUnavailableError(Exception):
    """Raised when `flowd` cannot be reached so callers fall back in-process."""


class DaemonPreSendError(DaemonUnavailableError):
    """Raised when connecting to `flowd` failed before any request bytes were written."""


class DaemonPostSendError(Exception):
    """Raised when `flowd` timed out, disconnected, or returned unreadable output after send."""


DaemonUnavailable = DaemonUnavailableError


def encode_request(req_id: str, method: str, params: dict[str, Any] | None = None) -> bytes:
    payload: dict[str, Any] = {
        "jsonrpc": JSONRPC_VERSION,
        "id": req_id,
        "method": method,
        "params": params or {},
    }
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")


def encode_result(req_id: str | int | None, result: Any) -> bytes:
    payload: dict[str, Any] = {
        "jsonrpc": JSONRPC_VERSION,
        "id": req_id,
        "result": result,
    }
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")


def encode_error(
    req_id: str | int | None,
    code: int,
    message: str,
    data: dict[str, Any] | None = None,
) -> bytes:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    payload: dict[str, Any] = {"jsonrpc": JSONRPC_VERSION, "id": req_id, "error": err}
    return (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")


def decode_message(line: bytes) -> dict[str, Any]:
    if len(line) > MAX_LINE_BYTES:
        msg = "JSON-RPC frame exceeds maximum allowed size"
        raise ValueError(msg)
    parsed: object = json.loads(line.decode("utf-8"))
    if not isinstance(parsed, dict):
        msg = "JSON-RPC frame must be an object"
        raise ValueError(msg)
    return cast("dict[str, Any]", parsed)


def serialize_credits(info: CreditsInfo) -> dict[str, Any]:
    return asdict(info)


def deserialize_credits(data: dict[str, Any]) -> CreditsInfo:
    from gflow_cli.api.dto import CreditsInfo

    sub = data.get("subscription_credits")
    sub_credits = int(sub) if isinstance(sub, int) and not isinstance(sub, bool) else None
    return CreditsInfo(
        credits=int(data["credits"]),
        subscription_credits=sub_credits,
        user_paygate_tier=cast("str | None", data.get("user_paygate_tier")),
        service_tier=cast("str | None", data.get("service_tier")),
        sku=cast("str | None", data.get("sku")),
    )


def serialize_project(info: ProjectInfo) -> dict[str, Any]:
    return {
        "project_id": info.project_id,
        "title": info.title,
        "title_unconfirmed": info.title_unconfirmed,
    }


def deserialize_project(data: dict[str, Any]) -> ProjectInfo:
    from gflow_cli.api.dto import ProjectInfo

    return ProjectInfo(
        project_id=str(data["project_id"]),
        title=str(data["title"]),
        title_unconfirmed=bool(data.get("title_unconfirmed", False)),
    )


def serialize_domain_error(exc: Exception) -> dict[str, Any] | None:
    from gflow_cli.api.flow_wire import WireReadUnavailable
    from gflow_cli.errors import (
        NetworkError,
        RateLimitError,
        RpcResponseUnavailableError,
        SecurityError,
    )

    if isinstance(exc, WireReadUnavailable):
        return {
            "kind": "wire_unavailable",
            "reason": exc.reason.value,
            "codes": list(exc.codes),
        }
    if isinstance(exc, RateLimitError):
        return {
            "kind": "rate_limit",
            "detail": exc.detail or "",
            "status": exc.status,
            "route": exc.route,
            "retry_after": exc.retry_after,
            "remediation_hint": exc.remediation_hint,
            "charged": exc.charged,
        }
    if isinstance(exc, RpcResponseUnavailableError):
        return {
            "kind": "rpc_unavailable",
            "detail": exc.detail or "",
            "route": exc.route,
            "remediation_hint": exc.remediation_hint,
            "charged": exc.charged,
            "next_action": exc.next_action,
        }
    if isinstance(exc, NetworkError):
        return {
            "kind": "network",
            "detail": exc.detail or "",
            "status": exc.status,
            "route": exc.route,
        }
    if isinstance(exc, SecurityError):
        return {"kind": "security", "detail": exc.detail or str(exc)}
    if isinstance(exc, ValueError):
        return {"kind": "value_error", "detail": str(exc)}
    return None


def _deserialize_wire_unavailable(data: dict[str, Any]) -> Exception:
    from gflow_cli.api.flow_wire import WireFallbackReason, WireReadUnavailable

    raw_codes: object = data.get("codes", [])
    codes: tuple[int, ...] = (
        tuple(int(c) for c in cast("list[object]", raw_codes) if isinstance(c, int))
        if isinstance(raw_codes, list)
        else ()
    )
    return WireReadUnavailable(WireFallbackReason(str(data["reason"])), codes=codes)


def _deserialize_rate_limit(data: dict[str, Any]) -> Exception:
    from gflow_cli.errors import RateLimitError

    retry = data.get("retry_after")
    status = data.get("status")
    route = data.get("route")
    return RateLimitError(
        str(data.get("detail", "")),
        status=int(status) if isinstance(status, int) else None,
        route=str(route) if isinstance(route, str) else "wire",
        retry_after=float(retry) if isinstance(retry, (int, float)) else None,
        remediation_hint=cast("str | None", data.get("remediation_hint")),
        charged=data.get("charged", "no"),
    )


def _deserialize_rpc_unavailable(data: dict[str, Any]) -> Exception:
    from gflow_cli.errors import RpcResponseUnavailableError

    route = data.get("route")
    return RpcResponseUnavailableError(
        str(data.get("detail", "")),
        route=str(route) if isinstance(route, str) else "wire",
        remediation_hint=cast("str | None", data.get("remediation_hint")),
        charged=data.get("charged", "no"),
        next_action=data.get("next_action", "reconcile"),
    )


def deserialize_domain_error(data: dict[str, Any]) -> Exception | None:
    from gflow_cli.errors import NetworkError, SecurityError

    kind = data.get("kind")
    if kind == "wire_unavailable":
        return _deserialize_wire_unavailable(data)
    if kind == "rate_limit":
        return _deserialize_rate_limit(data)
    if kind == "rpc_unavailable":
        return _deserialize_rpc_unavailable(data)
    if kind == "network":
        status = data.get("status")
        return NetworkError(
            str(data.get("detail", "")),
            status=int(status) if isinstance(status, int) else None,
            route=cast("str | None", data.get("route")),
        )
    if kind == "security":
        return SecurityError(str(data.get("detail", "")))
    if kind == "value_error":
        return ValueError(str(data.get("detail", "")))
    return None
