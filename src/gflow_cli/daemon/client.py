"""Auto-starting Unix-socket JSON-RPC client for `flowd` with silent fallback."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import sys
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from gflow_cli import paths
from gflow_cli.daemon.protocol import (
    MAX_LINE_BYTES,
    DaemonPostSendError,
    DaemonPreSendError,
    DaemonUnavailable,
    DaemonUnavailableError,
    decode_message,
    deserialize_credits,
    deserialize_domain_error,
    deserialize_project,
    encode_request,
)

if TYPE_CHECKING:
    from gflow_cli.api.dto import CreditsInfo, ProjectInfo
    from gflow_cli.config import Settings

_DISABLED_VALUES = frozenset({"0", "false", "off", "no"})
_START_WAIT_SECONDS = 2.5
_DETACH_LAUNCHER = (
    "import os,sys; os.posix_spawn(sys.executable, sys.argv[1:], os.environ, setsid=True)"
)


def is_daemon_enabled() -> bool:
    if sys.platform == "win32":
        return False
    raw = os.environ.get("GFLOW_CLI_DAEMON")
    if raw is None:
        return True
    return raw.strip().lower() not in _DISABLED_VALUES


def read_daemon_pid(home: Path) -> int | None:
    pid_path = paths.daemon_pid_path(home)
    try:
        raw = pid_path.read_text(encoding="utf-8").strip()
        if raw.isdigit():
            return int(raw)
    except OSError:
        pass
    lock_path = paths.daemon_lock_path(home)
    try:
        parsed: object = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(parsed, dict):
        pid = cast("dict[str, object]", parsed).get("pid")
        if isinstance(pid, int) and not isinstance(pid, bool):
            return pid
    return None


def _sync_rpc(
    socket_path: Path,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    timeout: float = 3.0,
) -> dict[str, Any]:
    if sys.platform == "win32" or not hasattr(socket, "AF_UNIX"):
        raise DaemonUnavailable("unix sockets unavailable")
    req_id = uuid.uuid4().hex[:12]
    payload = encode_request(req_id, method, params)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect(str(socket_path))
        sock.sendall(payload)
        chunks = bytearray()
        while b"\n" not in chunks:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.extend(chunk)
            if len(chunks) > MAX_LINE_BYTES:
                raise DaemonUnavailable("response exceeded limit")
    except OSError as exc:
        raise DaemonUnavailable(type(exc).__name__) from exc
    finally:
        with contextlib.suppress(OSError):
            sock.close()
    if not chunks:
        raise DaemonUnavailable("empty response")
    line = bytes(chunks.split(b"\n", 1)[0])
    try:
        return decode_message(line)
    except ValueError as exc:
        raise DaemonUnavailable("malformed response") from exc


def request_release_profile_sync(
    home: Path,
    profile_dir: Path,
    *,
    timeout: float = 3.0,
) -> bool:
    if sys.platform == "win32":
        return False
    sock_path = paths.daemon_socket_path(home)
    if not sock_path.exists():
        return False
    try:
        resp = _sync_rpc(
            sock_path,
            "release_profile",
            {"profile_dir": str(profile_dir)},
            timeout=timeout,
        )
    except DaemonUnavailable:
        return False
    result = resp.get("result")
    return isinstance(result, dict) and bool(cast("dict[str, object]", result).get("released"))


def daemon_status_sync(home: Path | None = None) -> dict[str, Any]:
    resolved_home = (home or paths.default_profile_root()).expanduser().resolve()
    sock_path = paths.daemon_socket_path(resolved_home)
    if sys.platform == "win32" or not sock_path.exists():
        return {
            "running": False,
            "socket_path": str(sock_path),
            "enabled": is_daemon_enabled(),
        }
    try:
        resp = _sync_rpc(sock_path, "status", timeout=2.0)
    except DaemonUnavailable:
        return {
            "running": False,
            "socket_path": str(sock_path),
            "enabled": is_daemon_enabled(),
        }
    result = resp.get("result")
    if not isinstance(result, dict):
        return {
            "running": False,
            "socket_path": str(sock_path),
            "enabled": is_daemon_enabled(),
        }
    data = dict(cast("dict[str, Any]", result))
    data["enabled"] = is_daemon_enabled()
    return data


def daemon_stop_sync(home: Path | None = None, *, timeout: float = 3.0) -> dict[str, Any]:
    resolved_home = (home or paths.default_profile_root()).expanduser().resolve()
    sock_path = paths.daemon_socket_path(resolved_home)
    if sys.platform == "win32" or not sock_path.exists():
        return {"stopped": True, "was_running": False, "pid": None, "socket_path": str(sock_path)}
    try:
        resp = _sync_rpc(sock_path, "shutdown", timeout=timeout)
    except DaemonUnavailable:
        return {"stopped": True, "was_running": False, "pid": None, "socket_path": str(sock_path)}
    result = resp.get("result")
    pid = cast("dict[str, Any]", result).get("pid") if isinstance(result, dict) else None
    deadline = time.monotonic() + timeout
    while sock_path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    return {
        "stopped": not sock_path.exists(),
        "was_running": True,
        "pid": pid,
        "socket_path": str(sock_path),
    }


def _settings_payload(settings: Settings | None) -> dict[str, Any]:
    if settings is None:
        return {}
    return {
        "flow_host": settings.flow_host,
        "browser_proxy": settings.browser_proxy,
        "wire_reads": settings.wire_reads,
        "wire_writes": settings.wire_writes,
    }


def _prepare_caller_proxy(settings: Settings | None) -> str | None:
    from gflow_cli.api import flow_wire

    if not flow_wire.proxy_supported(settings):
        raise flow_wire.WireReadUnavailable(flow_wire.WireFallbackReason.PROXY_CONFIGURED)
    return flow_wire.resolve_effective_proxy(settings)


class DaemonClient:
    """Async client for `flowd` with transparent on-demand auto-start."""

    def __init__(
        self,
        *,
        home: Path | None = None,
        socket_path: Path | None = None,
        idle_timeout: float | None = None,
    ) -> None:
        self.home = (home or paths.default_profile_root()).expanduser().resolve()
        self.socket_path = socket_path or paths.daemon_socket_path(self.home)
        self.idle_timeout = idle_timeout

    def _spawn(self) -> None:
        if sys.platform == "win32":
            raise DaemonPreSendError("daemon unsupported on win32")
        argv = [
            sys.executable,
            "-m",
            "gflow_cli.daemon.server",
            "--home",
            str(self.home),
            "--socket",
            str(self.socket_path),
        ]
        if self.idle_timeout is not None:
            argv.extend(["--idle-timeout", str(self.idle_timeout)])
        env = dict(os.environ)
        env["GFLOW_CLI_HOME"] = str(self.home)
        launcher_argv = [sys.executable, "-S", "-c", _DETACH_LAUNCHER, *argv]
        devnull = os.open(os.devnull, os.O_RDWR)
        try:
            launcher_pid = os.posix_spawn(
                sys.executable,
                launcher_argv,
                env,
                file_actions=[
                    (os.POSIX_SPAWN_DUP2, devnull, 0),
                    (os.POSIX_SPAWN_DUP2, devnull, 1),
                    (os.POSIX_SPAWN_DUP2, devnull, 2),
                ],
            )
        finally:
            os.close(devnull)
        _, status = os.waitpid(launcher_pid, 0)
        if status != 0:
            raise DaemonPreSendError("flowd launcher exited non-zero")

    async def _send_once(
        self,
        method: str,
        params: dict[str, Any] | None,
        timeout: float,
    ) -> dict[str, Any]:
        req_id = uuid.uuid4().hex[:12]
        payload = encode_request(req_id, method, params)
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(str(self.socket_path), limit=MAX_LINE_BYTES),
                timeout=min(timeout, 3.0),
            )
        except (OSError, TimeoutError) as exc:
            raise DaemonPreSendError(type(exc).__name__) from exc
        try:
            writer.write(payload)
            await asyncio.wait_for(writer.drain(), timeout=timeout)
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        except (OSError, TimeoutError) as exc:
            raise DaemonPostSendError(type(exc).__name__) from exc
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()
        if not line:
            raise DaemonPostSendError("empty reply from flowd")
        try:
            return decode_message(line)
        except ValueError as exc:
            raise DaemonPostSendError("malformed reply from flowd") from exc

    async def _send_checked(
        self,
        method: str,
        params: dict[str, Any] | None,
        timeout: float,
        *,
        idempotent: bool,
    ) -> dict[str, Any]:
        try:
            return await self._send_once(method, params, timeout)
        except DaemonPostSendError as post_exc:
            if not idempotent:
                raise
            raise DaemonUnavailableError(str(post_exc)) from post_exc

    async def _ensure_and_send(
        self,
        method: str,
        params: dict[str, Any] | None,
        *,
        auto_start: bool,
        timeout: float,
        idempotent: bool,
    ) -> dict[str, Any]:
        try:
            return await self._send_checked(method, params, timeout, idempotent=idempotent)
        except DaemonPreSendError:
            if not auto_start:
                raise
        try:
            self._spawn()
        except OSError as spawn_exc:
            raise DaemonPreSendError(type(spawn_exc).__name__) from spawn_exc
        deadline = time.monotonic() + _START_WAIT_SECONDS
        delay = 0.02
        while time.monotonic() < deadline:
            await asyncio.sleep(delay)
            delay = min(0.08, delay * 1.4)
            if not self.socket_path.exists():
                continue
            try:
                return await self._send_checked(method, params, timeout, idempotent=idempotent)
            except DaemonPreSendError:
                continue
        raise DaemonPreSendError("flowd startup timed out")

    async def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        auto_start: bool = True,
        timeout: float = 15.0,
        idempotent: bool = True,
    ) -> Any:
        if sys.platform == "win32":
            raise DaemonPreSendError("daemon unsupported on win32")
        resp = await self._ensure_and_send(
            method, params, auto_start=auto_start, timeout=timeout, idempotent=idempotent
        )
        error = resp.get("error")
        if isinstance(error, dict):
            err_map = cast("dict[str, Any]", error)
            data = err_map.get("data")
            if isinstance(data, dict):
                domain_exc = deserialize_domain_error(cast("dict[str, Any]", data))
                if domain_exc is not None:
                    raise domain_exc
            message = str(err_map.get("message", "daemon error"))
            if not idempotent:
                raise DaemonPostSendError(message)
            raise DaemonUnavailableError(message)
        return resp.get("result")

    async def read_credits(
        self, profile_dir: Path, *, settings: Settings | None = None
    ) -> CreditsInfo:
        effective_proxy = _prepare_caller_proxy(settings)
        result = await self.call(
            "wire.read_credits",
            {
                "profile_dir": str(profile_dir),
                "settings": _settings_payload(settings),
                "effective_proxy": effective_proxy,
            },
        )
        if not isinstance(result, dict):
            raise DaemonUnavailable("invalid credits payload")
        return deserialize_credits(cast("dict[str, Any]", result))

    async def read_model_catalog(
        self, profile_dir: Path, *, settings: Settings | None = None
    ) -> object:
        effective_proxy = _prepare_caller_proxy(settings)
        return await self.call(
            "wire.read_model_catalog",
            {
                "profile_dir": str(profile_dir),
                "settings": _settings_payload(settings),
                "effective_proxy": effective_proxy,
            },
        )

    async def read_project_page(
        self,
        profile_dir: Path,
        page_token: str | None,
        *,
        settings: Settings | None = None,
    ) -> object:
        effective_proxy = _prepare_caller_proxy(settings)
        return await self.call(
            "wire.read_project_page",
            {
                "profile_dir": str(profile_dir),
                "page_token": page_token,
                "settings": _settings_payload(settings),
                "effective_proxy": effective_proxy,
            },
            timeout=20.0,
        )

    async def read_project_contents(
        self,
        profile_dir: Path,
        project_id: str,
        *,
        settings: Settings | None = None,
    ) -> object:
        effective_proxy = _prepare_caller_proxy(settings)
        return await self.call(
            "wire.read_project_contents",
            {
                "profile_dir": str(profile_dir),
                "project_id": project_id,
                "settings": _settings_payload(settings),
                "effective_proxy": effective_proxy,
            },
            timeout=20.0,
        )

    async def direct_create_project(
        self,
        profile_dir: Path,
        title: str,
        *,
        settings: Settings | None = None,
    ) -> ProjectInfo:
        from gflow_cli.api import flow_wire

        effective_proxy = _prepare_caller_proxy(settings)
        try:
            result = await self.call(
                "wire.direct_create_project",
                {
                    "profile_dir": str(profile_dir),
                    "title": title,
                    "settings": _settings_payload(settings),
                    "effective_proxy": effective_proxy,
                },
                timeout=30.0,
                idempotent=False,
            )
        except DaemonPostSendError:
            raise flow_wire.create_outcome_unknown() from None
        if not isinstance(result, dict):
            raise flow_wire.create_outcome_unknown()
        return deserialize_project(cast("dict[str, Any]", result))
