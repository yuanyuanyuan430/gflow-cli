"""Pure-stdlib asyncio Unix-socket warm session daemon (`flowd`)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import httpx
import structlog

from gflow_cli import paths
from gflow_cli.api import flow_wire
from gflow_cli.auth.cookies import CookieStoreUnreadable
from gflow_cli.config import Settings, get_settings, reset_settings
from gflow_cli.daemon.protocol import (
    ERR_DOMAIN,
    ERR_INTERNAL,
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE,
    MAX_LINE_BYTES,
    decode_message,
    encode_error,
    encode_result,
    serialize_credits,
    serialize_domain_error,
    serialize_project,
)

if sys.platform != "win32":
    import fcntl

if TYPE_CHECKING:
    from gflow_cli.profile_lease import ProfileLease

log = structlog.get_logger(__name__)

DEFAULT_IDLE_SECONDS = 900.0
_CLIENT_TIMEOUT = httpx.Timeout(30.0, connect=3.0)


def _ensure_private_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(directory, 0o700)


def _cookie_signature(profile_dir: Path) -> tuple[str, int, int, int, int] | None:
    try:
        cookie_path = paths.get_cookies_path(profile_dir)
        st = cookie_path.stat()
    except OSError:
        return None
    wal_path = cookie_path.with_name(f"{cookie_path.name}-wal")
    try:
        wal_st = wal_path.stat()
        wal_mtime, wal_size = wal_st.st_mtime_ns, wal_st.st_size
    except OSError:
        wal_mtime, wal_size = 0, 0
    return (str(cookie_path), st.st_mtime_ns, st.st_size, wal_mtime, wal_size)


class _DaemonInstanceLock:
    def __init__(self, lock_path: Path, pid_path: Path, socket_path: Path) -> None:
        self._lock_path = lock_path
        self._pid_path = pid_path
        self._socket_path = socket_path
        self._fd: int | None = None

    def acquire(self) -> bool:
        if sys.platform == "win32":
            return False
        _ensure_private_dir(self._lock_path.parent)
        if self._lock_path.is_symlink():
            return False
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self._lock_path, flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        metadata = json.dumps(
            {
                "pid": os.getpid(),
                "socket": str(self._socket_path),
                "started_at": time.time(),
            }
        ).encode("utf-8")
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, metadata)
        os.ftruncate(fd, len(metadata))
        self._fd = fd
        self._write_pid()
        return True

    def _write_pid(self) -> None:
        tmp = self._pid_path.with_suffix(".pid.tmp")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, f"{os.getpid()}\n".encode())
            finally:
                os.close(fd)
            os.replace(tmp, self._pid_path)
        except OSError:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)

    def release(self) -> None:
        with contextlib.suppress(OSError):
            if self._pid_path.is_file() and self._pid_path.read_text(
                encoding="utf-8"
            ).strip() == str(os.getpid()):
                self._pid_path.unlink(missing_ok=True)
        if self._fd is not None:
            fd, self._fd = self._fd, None
            try:
                if sys.platform != "win32":
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _empty_clients() -> dict[str | None, httpx.AsyncClient]:
    return {}


@dataclass
class _ProfileWireEntry:
    profile_dir: Path
    clients: dict[str | None, httpx.AsyncClient] = field(default_factory=_empty_clients)
    cookie_sig: tuple[str, int, int, int, int] | None = None
    cookies: list[tuple[str, str]] | None = None
    in_flight: int = 0
    held_lease: ProfileLease | None = None
    cookie_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class WireSessionPool:
    """Tier-1 per-profile pooled HTTP clients and mtime/size-validated cookie caches."""

    def __init__(self) -> None:
        self._entries: dict[Path, _ProfileWireEntry] = {}

    def _entry(self, profile_dir: Path) -> _ProfileWireEntry:
        canonical = profile_dir.expanduser().resolve()
        entry = self._entries.get(canonical)
        if entry is None:
            entry = _ProfileWireEntry(profile_dir=canonical)
            self._entries[canonical] = entry
        return entry

    def cached_profiles(self) -> int:
        return len(self._entries)

    def held_profiles(self) -> list[str]:
        return [str(p) for p, e in self._entries.items() if e.held_lease is not None]

    def total_in_flight(self) -> int:
        return sum(e.in_flight for e in self._entries.values())

    def attach_lease(self, profile_dir: Path, lease: ProfileLease) -> None:
        entry = self._entry(profile_dir)
        entry.held_lease = lease

    async def get_client(
        self,
        profile_dir: Path,
        settings: Settings,
        effective_proxy: str | None = None,
    ) -> httpx.AsyncClient:
        entry = self._entry(profile_dir)
        cached = entry.clients.get(effective_proxy)
        if cached is not None and not cached.is_closed:
            return cached
        client = flow_wire.make_http_client(
            settings, timeout=_CLIENT_TIMEOUT, proxy=effective_proxy
        )
        entry.clients[effective_proxy] = client
        return client

    async def get_cookies(self, profile_dir: Path) -> list[tuple[str, str]]:
        entry = self._entry(profile_dir)
        async with entry.cookie_lock:
            sig = _cookie_signature(entry.profile_dir)
            if entry.cookies is not None and sig is not None and entry.cookie_sig == sig:
                return entry.cookies
            if entry.cookie_sig != sig:
                entry.cookies = None
                entry.cookie_sig = None
                flow_wire.session_recovered(entry.profile_dir)
            try:
                cookies = await flow_wire.read_cookies(entry.profile_dir)
            except (CookieStoreUnreadable, TimeoutError):
                raise flow_wire.WireReadUnavailable(
                    flow_wire.WireFallbackReason.STORE_UNREADABLE
                ) from None
            entry.cookies = cookies
            entry.cookie_sig = sig
            return cookies

    @contextlib.asynccontextmanager
    async def track(self, profile_dir: Path) -> AsyncGenerator[Path, None]:
        entry = self._entry(profile_dir)
        entry.in_flight += 1
        try:
            yield entry.profile_dir
        finally:
            entry.in_flight -= 1

    async def release_profile(self, profile_dir: Path) -> dict[str, bool]:
        canonical = profile_dir.expanduser().resolve()
        entry = self._entries.get(canonical)
        if entry is None:
            flow_wire.session_recovered(canonical)
            return {"released": True, "busy": False}
        if entry.in_flight > 0:
            return {"released": False, "busy": True}
        self._entries.pop(canonical, None)
        for client in list(entry.clients.values()):
            if not client.is_closed:
                await client.aclose()
        entry.clients.clear()
        if entry.held_lease is not None:
            lease, entry.held_lease = entry.held_lease, None
            lease.release()
        flow_wire.session_recovered(canonical)
        return {"released": True, "busy": False}

    async def close_all(self) -> None:
        for canonical in list(self._entries):
            entry = self._entries.pop(canonical, None)
            if entry is None:
                continue
            for client in list(entry.clients.values()):
                if not client.is_closed:
                    await client.aclose()
            entry.clients.clear()
            if entry.held_lease is not None:
                lease, entry.held_lease = entry.held_lease, None
                lease.release()
            flow_wire.session_recovered(canonical)


def _settings_from_params(params: dict[str, Any]) -> Settings:
    base = get_settings()
    raw = params.get("settings")
    if not isinstance(raw, dict):
        return base
    updates: dict[str, Any] = {}
    for key in ("flow_host", "browser_proxy", "wire_reads", "wire_writes"):
        if key in raw:
            updates[key] = raw[key]
    return base.model_copy(update=updates) if updates else base


def _effective_proxy_from_params(params: dict[str, Any], settings: Settings) -> str | None:
    if "effective_proxy" in params:
        raw = params["effective_proxy"]
        if raw is None:
            return None
        if isinstance(raw, str):
            return raw.strip() or None
        msg = "effective_proxy"
        raise KeyError(msg)
    if settings.browser_proxy and settings.browser_proxy.strip():
        return settings.browser_proxy.strip()
    return None


class FlowDaemonServer:
    """Async Unix-socket JSON-RPC 2.0 server hosting `WireSessionPool`."""

    def __init__(
        self,
        *,
        home: Path | None = None,
        socket_path: Path | None = None,
        idle_timeout: float = DEFAULT_IDLE_SECONDS,
    ) -> None:
        self.home = (home or paths.default_profile_root()).expanduser().resolve()
        self.socket_path = socket_path or paths.daemon_socket_path(self.home)
        self.idle_timeout = max(0.05, float(idle_timeout))
        self.pool = WireSessionPool()
        self._lock = _DaemonInstanceLock(
            paths.daemon_lock_path(self.home),
            paths.daemon_pid_path(self.home),
            self.socket_path,
        )
        self._server: asyncio.Server | None = None
        self._stop_event = asyncio.Event()
        self._watchdog_task: asyncio.Task[None] | None = None
        self._started_at = time.monotonic()
        self._last_activity = self._started_at
        self._requests_served = 0
        self._stopped = False

    async def start(self) -> bool:
        if not self._lock.acquire():
            return False
        _ensure_private_dir(self.socket_path.parent)
        if self.socket_path.exists() and not self.socket_path.is_symlink():
            with contextlib.suppress(OSError):
                self.socket_path.unlink()
        prev_umask = os.umask(0o177)
        try:
            self._server = await asyncio.start_unix_server(
                self._handle_client,
                path=str(self.socket_path),
                limit=MAX_LINE_BYTES,
            )
        finally:
            os.umask(prev_umask)
        os.chmod(self.socket_path, 0o600)
        self._started_at = time.monotonic()
        self._last_activity = self._started_at
        self._watchdog_task = asyncio.create_task(self._idle_watchdog())
        return True

    def request_stop(self) -> None:
        self._stop_event.set()

    async def serve_forever(self) -> None:
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()

    async def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._stop_event.set()
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watchdog_task
            self._watchdog_task = None
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        await self.pool.close_all()
        if self.socket_path.exists() and not self.socket_path.is_symlink():
            with contextlib.suppress(OSError):
                self.socket_path.unlink()
        self._lock.release()

    async def _idle_watchdog(self) -> None:
        poll = min(5.0, max(0.05, self.idle_timeout / 4.0))
        while not self._stop_event.is_set():
            await asyncio.sleep(poll)
            idle_for = time.monotonic() - self._last_activity
            if self.pool.total_in_flight() == 0 and idle_for >= self.idle_timeout:
                self._stop_event.set()
                return

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                response = await self._process_line(line)
                writer.write(response)
                await writer.drain()
        except (OSError, asyncio.IncompleteReadError, ValueError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    async def _process_line(self, line: bytes) -> bytes:
        try:
            req = decode_message(line)
        except ValueError as exc:
            return encode_error(None, ERR_PARSE, str(exc))
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params", {})
        if not isinstance(method, str) or not isinstance(params, dict):
            return encode_error(req_id, ERR_INVALID_REQUEST, "invalid JSON-RPC request")
        touches_activity = method not in ("status", "shutdown")
        if touches_activity:
            self._last_activity = time.monotonic()
            self._requests_served += 1
        try:
            result = await self._dispatch(method, cast("dict[str, Any]", params))
        except KeyError as exc:
            return encode_error(req_id, ERR_INVALID_PARAMS, f"missing parameter: {exc}")
        except LookupError as exc:
            return encode_error(req_id, ERR_METHOD_NOT_FOUND, str(exc))
        except Exception as exc:
            domain = serialize_domain_error(exc)
            if domain is not None:
                return encode_error(req_id, ERR_DOMAIN, type(exc).__name__, domain)
            log.warning("flowd.dispatch_error", method=method, error=type(exc).__name__)
            return encode_error(req_id, ERR_INTERNAL, type(exc).__name__)
        finally:
            if touches_activity:
                self._last_activity = time.monotonic()
        return encode_result(req_id, result)

    async def _dispatch(self, method: str, params: dict[str, Any]) -> Any:
        if method == "ping":
            return {"ok": True, "pid": os.getpid()}
        if method == "status":
            return self._status_payload()
        if method == "shutdown":
            self._stop_event.set()
            return {"stopping": True, "pid": os.getpid()}
        if method == "release_profile":
            return await self.pool.release_profile(Path(str(params["profile_dir"])))
        if method.startswith("wire."):
            return await self._dispatch_wire(method, params)
        msg = f"unknown method: {method}"
        raise LookupError(msg)

    async def _dispatch_wire(self, method: str, params: dict[str, Any]) -> Any:
        profile_dir = Path(str(params["profile_dir"]))
        settings = _settings_from_params(params)
        effective_proxy = _effective_proxy_from_params(params, settings)
        if not flow_wire.is_proxy_url_supported(effective_proxy):
            raise flow_wire.WireReadUnavailable(flow_wire.WireFallbackReason.PROXY_CONFIGURED)
        async with self.pool.track(profile_dir) as canonical:
            client = await self.pool.get_client(canonical, settings, effective_proxy)
            cookies = await self.pool.get_cookies(canonical)
            if method == "wire.read_credits":
                info = await flow_wire.execute_pooled_read_credits(
                    canonical,
                    client=client,
                    cookies=cookies,
                    settings=settings,
                    effective_proxy=effective_proxy,
                )
                return serialize_credits(info)
            if method == "wire.read_model_catalog":
                return await flow_wire.execute_pooled_model_catalog(
                    canonical,
                    client=client,
                    cookies=cookies,
                    settings=settings,
                    effective_proxy=effective_proxy,
                )
            if method == "wire.read_project_page":
                token = params.get("page_token")
                return await flow_wire.execute_pooled_project_page(
                    canonical,
                    str(token) if token is not None else None,
                    client=client,
                    cookies=cookies,
                    settings=settings,
                    effective_proxy=effective_proxy,
                )
            if method == "wire.read_project_contents":
                return await flow_wire.execute_pooled_project_contents(
                    canonical,
                    str(params["project_id"]),
                    client=client,
                    cookies=cookies,
                    settings=settings,
                    effective_proxy=effective_proxy,
                )
            if method == "wire.direct_create_project":
                created = await flow_wire.execute_pooled_create_project(
                    canonical,
                    str(params["title"]),
                    client=client,
                    cookies=cookies,
                    settings=settings,
                    effective_proxy=effective_proxy,
                )
                return serialize_project(created)
        msg = f"unknown wire method: {method}"
        raise LookupError(msg)

    def _status_payload(self) -> dict[str, Any]:
        now = time.monotonic()
        idle_elapsed = max(0.0, now - self._last_activity)
        return {
            "running": True,
            "pid": os.getpid(),
            "uptime_s": round(now - self._started_at, 3),
            "idle_timeout_s": self.idle_timeout,
            "idle_remaining_s": round(max(0.0, self.idle_timeout - idle_elapsed), 3),
            "socket_path": str(self.socket_path),
            "profiles_cached": self.pool.cached_profiles(),
            "requests_served": self._requests_served,
            "held_profiles": self.pool.held_profiles(),
        }


def _env_idle_seconds() -> float:
    raw = os.environ.get("GFLOW_CLI_DAEMON_IDLE_SECONDS", "").strip()
    if not raw:
        return DEFAULT_IDLE_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_IDLE_SECONDS
    return value if value > 0 else DEFAULT_IDLE_SECONDS


async def _run_cli(home: Path, socket_path: Path | None, idle_timeout: float) -> int:
    os.environ["GFLOW_CLI_HOME"] = str(home)
    reset_settings()
    server = FlowDaemonServer(home=home, socket_path=socket_path, idle_timeout=idle_timeout)
    if not await server.start():
        return 0
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError, ValueError):
            loop.add_signal_handler(sig, server.request_stop)
    await server.serve_forever()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="gflow-cli local warm session daemon (flowd)")
    parser.add_argument("--home", type=Path, default=None)
    parser.add_argument("--socket", type=Path, default=None)
    parser.add_argument("--idle-timeout", type=float, default=None)
    args = parser.parse_args(argv)
    home = (args.home or paths.default_profile_root()).expanduser().resolve()
    idle = args.idle_timeout if args.idle_timeout is not None else _env_idle_seconds()
    return asyncio.run(_run_cli(home, args.socket, idle))


if __name__ == "__main__":
    raise SystemExit(main())
