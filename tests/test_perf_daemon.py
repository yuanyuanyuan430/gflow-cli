"""Tests for CLI lazy loading, proxy-aware wire reads, bootstrap fast paths, and flowd."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest
from click.testing import CliRunner

import gflow_cli.profile_lease as profile_lease_mod
from gflow_cli.api import flow_wire
from gflow_cli.api.client import FlowApiClient
from gflow_cli.api.dto import CreditsInfo, ProjectInfo
from gflow_cli.api.generation_route import Route
from gflow_cli.api.image import GenerateImageRequest
from gflow_cli.api.transports.direct_http import _route as direct_route
from gflow_cli.cli import LAZY_SUBCOMMANDS, main
from gflow_cli.config import Settings, get_settings, reset_settings
from gflow_cli.daemon.client import (
    DaemonClient,
    daemon_status_sync,
    daemon_stop_sync,
    is_daemon_enabled,
)
from gflow_cli.daemon.protocol import (
    DaemonPostSendError,
    DaemonPreSendError,
    DaemonUnavailableError,
)
from gflow_cli.daemon.server import FlowDaemonServer
from gflow_cli.errors import (
    ProfileLockedError,
    RateLimitError,
    RpcResponseUnavailableError,
    SecurityError,
)
from gflow_cli.profile_lease import ProfileLease
from gflow_cli.profile_store import (
    NOT_REDIRECTED,
    write_account_locale,
    write_observed_host,
)
from gflow_cli.services import credits as credits_svc
from gflow_cli.services import model_catalog as catalog_svc

_SHELL_HTML = (
    '<html>"SNlM0e":"at-hot","FdrFJe":"-999","cfb2h":"boq_labs-flow-frontend_20261209.00_p0"</html>'
)
_NZLXG_OK = (
    ')]}\'\n123\n[["wrb.fr","nzlxg","[77,null,8,1,null,null,[]]",null,null,null,"generic"]]\n'
)
_HTRJV_OK = (
    ')]}\'\n123\n[["wrb.fr","HTrJv",'
    '"[[null,null,null,\\"paper_volcano\\",null,null,null,null,null,null,null,null,null,null,null]]",'
    'null,null,null,"generic"]]\n'
)


def _run_python(snippet: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


def test_cli_version_and_help_avoid_heavy_imports() -> None:
    snippet = (
        "import sys; from click.testing import CliRunner; from gflow_cli.cli import main; "
        "r1 = CliRunner().invoke(main, ['--version']); "
        "r2 = CliRunner().invoke(main, ['--help']); "
        "assert r1.exit_code == 0 and r2.exit_code == 0; "
        "banned = ['playwright', 'pydantic', 'pydantic_settings', 'httpx', "
        "'structlog', 'structlog.dev', 'rich', 'gflow_cli.api.transports.direct_http']; "
        "found = [m for m in banned if m in sys.modules]; "
        "assert not found, found"
    )
    proc = _run_python(snippet)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_profile_store_and_cli_helpers_do_not_import_playwright_or_direct_http() -> None:
    snippet = (
        "import sys; import gflow_cli.profile_store; "
        "assert 'playwright' not in sys.modules; "
        "assert 'gflow_cli.auth' not in sys.modules; "
        "import gflow_cli._cli_helpers; "
        "assert 'playwright' not in sys.modules; "
        "assert 'gflow_cli.api.transports.direct_http' not in sys.modules"
    )
    proc = _run_python(snippet)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_lazy_group_lists_all_develop_commands_and_auth_clean_chrome() -> None:
    import click

    ctx = click.Context(main, info_name="gflow")
    listed = main.list_commands(ctx)
    assert set(listed) >= set(LAZY_SUBCOMMANDS)
    assert {"voice", "daemon", "auth", "download", "generations", "image", "video"} <= set(listed)
    help_res = CliRunner().invoke(main, ["--help"])
    assert help_res.exit_code == 0
    for name in ("voice", "daemon", "auth", "credits", "models", "project"):
        assert name in help_res.output
    auth_help = CliRunner().invoke(main, ["auth", "login", "--help"])
    assert auth_help.exit_code == 0
    assert "clean-chrome" in auth_help.output
    terms_help = CliRunner().invoke(main, ["auth", "accept-upload-terms", "--help"])
    assert terms_help.exit_code == 0


def test_proxy_resolution_and_support_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(flow_wire, "getproxies", lambda: {})
    monkeypatch.setattr(flow_wire, "_native_os_proxies", lambda: {})
    base = get_settings().model_copy(update={"browser_proxy": None})

    assert flow_wire.resolve_effective_proxy(base) is None
    assert flow_wire.proxy_supported(base) is True

    http_settings = base.model_copy(update={"browser_proxy": "http://127.0.0.1:7897"})
    assert flow_wire.resolve_effective_proxy(http_settings) == "http://127.0.0.1:7897"
    assert flow_wire.proxy_supported(http_settings) is True

    https_settings = base.model_copy(update={"browser_proxy": "https://127.0.0.1:8443"})
    assert flow_wire.resolve_effective_proxy(https_settings) == "https://127.0.0.1:8443"
    assert flow_wire.proxy_supported(https_settings) is True

    socks_settings = base.model_copy(update={"browser_proxy": "socks5://127.0.0.1:1080"})
    monkeypatch.setattr(flow_wire, "_has_socksio", lambda: False)
    assert flow_wire.resolve_effective_proxy(socks_settings) == "socks5://127.0.0.1:1080"
    assert flow_wire.proxy_supported(socks_settings) is False

    monkeypatch.setattr(flow_wire, "_has_socksio", lambda: True)
    assert flow_wire.proxy_supported(socks_settings) is True

    monkeypatch.setattr(
        flow_wire,
        "getproxies",
        lambda: {"https": "http://127.0.0.1:7897", "all": "socks5://127.0.0.1:7897"},
    )
    monkeypatch.setattr(flow_wire, "_has_socksio", lambda: False)
    assert flow_wire.resolve_effective_proxy(base) == "http://127.0.0.1:7897"
    assert flow_wire.proxy_supported(base) is True

    monkeypatch.setattr(flow_wire, "getproxies", lambda: {"https": "ftp://127.0.0.1:21"})
    assert flow_wire.proxy_supported(base) is False


@pytest.mark.asyncio
async def test_wire_read_credits_routes_through_http_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profile_default"
    profile.mkdir()
    monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
    monkeypatch.setenv("GFLOW_CLI_BROWSER_PROXY", "http://127.0.0.1:7897")
    reset_settings()
    flow_wire.reset_state()

    captured: list[dict[str, Any]] = []
    real_client = httpx.AsyncClient

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, text=_SHELL_HTML)
        return httpx.Response(200, text=_NZLXG_OK)

    def spy_client(**kwargs: Any) -> httpx.AsyncClient:
        captured.append(dict(kwargs))
        kwargs.pop("proxy", None)
        kwargs["http2"] = False
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(flow_wire.httpx, "AsyncClient", spy_client)
    monkeypatch.setattr(flow_wire, "profile_last_version", lambda _p: "136.0.0.0")
    monkeypatch.setattr(flow_wire, "read_cookies_for", lambda _p: [("SID", "s")])

    info = await flow_wire.read_credits(profile)
    assert info.credits == 77
    assert len(captured) == 1
    assert captured[0]["proxy"] == "http://127.0.0.1:7897"
    assert captured[0]["trust_env"] is False


def test_direct_route_respects_proxy_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GFLOW_CLI_BROWSER_PROXY", "http://127.0.0.1:7897")
    reset_settings()
    req = GenerateImageRequest(prompt="blue cup")
    assert direct_route.environment_reason() is None
    assert direct_route.image_route(req) is Route.DIRECT

    monkeypatch.setenv("GFLOW_CLI_BROWSER_PROXY", "socks5://127.0.0.1:1080")
    monkeypatch.setattr(flow_wire, "_has_socksio", lambda: False)
    reset_settings()
    assert direct_route.environment_reason() == "proxy_configured"
    assert direct_route.image_route(req) is Route.UI


@pytest.mark.asyncio
async def test_client_skips_labs_cookie_preread_when_flow_host_observed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profile_default"
    profile.mkdir()
    write_observed_host(profile, "flow.google.com")

    called = False

    async def fail_snapshot(_p: Path) -> Any:
        nonlocal called
        called = True
        raise AssertionError("should not pre-read labs cookies")

    monkeypatch.setattr("gflow_cli.auth.cookies.get_chrome_cookie_snapshot", fail_snapshot)
    client = FlowApiClient(profile, settings=Settings(home=tmp_path))
    await client._preread_flow_session_cookies()
    assert called is False
    assert client._preread_flow_cookies == {}


@pytest.mark.asyncio
async def test_bootstrap_skips_4s_lang_wait_when_not_redirected_cached(tmp_path: Path) -> None:
    write_account_locale(tmp_path, NOT_REDIRECTED)

    class _FastPage:
        url = "https://flow.google.com/"
        waited = False
        evaluated = False

        async def goto(self, url: str, **_kw: Any) -> None:
            self.url = url

        async def evaluate(self, *_a: Any, **_k: Any) -> str:
            self.evaluated = True
            return "en-US"

        async def wait_for_function(self, *_a: Any, **_k: Any) -> None:
            self.waited = True
            raise AssertionError("must not wait 4s when NOT_REDIRECTED is cached")

    page = _FastPage()
    client = FlowApiClient(tmp_path)
    client._page = cast("Any", page)
    await client._bootstrap_and_resolve_locale()
    assert page.evaluated is True
    assert page.waited is False
    assert client._account_locale == "en"


def _setup_mock_wire_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[int]]:
    profile = tmp_path / "profile_default"
    cookies_file = profile / "Default" / "Network" / "Cookies"
    cookies_file.parent.mkdir(parents=True)
    cookies_file.write_bytes(b"v1")
    monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
    monkeypatch.delenv("GFLOW_CLI_BROWSER_PROXY", raising=False)
    monkeypatch.setattr(flow_wire, "getproxies", lambda: {})
    monkeypatch.setattr(flow_wire, "_native_os_proxies", lambda: {})
    reset_settings()
    flow_wire.reset_state()

    cookie_reads = [0]

    def fake_read_cookies(_p: Path) -> list[tuple[str, str]]:
        cookie_reads[0] += 1
        return [("SID", f"tok-{cookie_reads[0]}")]

    monkeypatch.setattr(flow_wire, "profile_last_version", lambda _p: "136.0.0.0")
    monkeypatch.setattr(flow_wire, "read_cookies_for", fake_read_cookies)
    return profile, cookie_reads


@pytest.mark.skipif(sys.platform == "win32", reason="Unix sockets only")
@pytest.mark.asyncio
async def test_flowd_socket_mode_hot_pool_concurrency_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, cookie_reads = _setup_mock_wire_profile(tmp_path, monkeypatch)
    shell_hits = [0]
    rpc_hits = [0]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            shell_hits[0] += 1
            return httpx.Response(200, text=_SHELL_HTML)
        rpc_hits[0] += 1
        if req.url.params.get("rpcids") == "HTrJv":
            return httpx.Response(200, text=_HTRJV_OK)
        return httpx.Response(200, text=_NZLXG_OK)

    def fake_make_client(*_a: Any, **_kw: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False)

    monkeypatch.setattr(flow_wire, "make_http_client", fake_make_client)

    server = FlowDaemonServer(home=tmp_path, idle_timeout=60.0)
    assert await server.start() is True
    try:
        mode = stat.S_IMODE(server.socket_path.stat().st_mode)
        assert mode == 0o600

        second = FlowDaemonServer(home=tmp_path, idle_timeout=60.0)
        assert await second.start() is False

        client = DaemonClient(home=tmp_path, socket_path=server.socket_path)
        results = await asyncio.gather(
            *[client.read_credits(profile, settings=get_settings()) for _ in range(6)]
        )
        assert [r.credits for r in results] == [77] * 6
        assert cookie_reads[0] == 1
        assert shell_hits[0] == 1
        assert rpc_hits[0] == 6

        catalog = await client.read_model_catalog(profile, settings=get_settings())
        assert isinstance(catalog, list)
        assert cookie_reads[0] == 1

        cookies_file = profile / "Default" / "Network" / "Cookies"
        cookies_file.write_bytes(b"v2-changed-size")
        os.utime(cookies_file, ns=(time.time_ns() + 10_000, time.time_ns() + 10_000))

        refreshed = await client.read_credits(profile, settings=get_settings())
        assert refreshed.credits == 77
        assert cookie_reads[0] == 2
        assert shell_hits[0] == 2
    finally:
        await server.stop()
    assert not server.socket_path.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Unix sockets only")
@pytest.mark.asyncio
async def test_flowd_profile_lease_yield_and_busy_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profile_default"
    profile.mkdir()
    monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
    reset_settings()

    server = FlowDaemonServer(home=tmp_path, idle_timeout=60.0)
    assert await server.start() is True
    try:
        held = ProfileLease(profile).acquire()
        server.pool.attach_lease(profile, held)
        canonical = profile.resolve()
        profile_lease_mod._registry.pop(canonical, None)

        contender = ProfileLease(profile)
        acquired = await asyncio.to_thread(contender.acquire)
        assert acquired.owner_metadata["pid"] == os.getpid()
        acquired.release()

        busy_lease = ProfileLease(profile).acquire()
        server.pool.attach_lease(profile, busy_lease)
        server.pool._entry(profile).in_flight = 1
        profile_lease_mod._registry.pop(canonical, None)
        try:
            with pytest.raises(ProfileLockedError):
                await asyncio.to_thread(ProfileLease(profile).acquire)
        finally:
            server.pool._entry(profile).in_flight = 0
            busy_lease.release()
    finally:
        await server.stop()


@pytest.mark.skipif(sys.platform == "win32", reason="Unix sockets only")
@pytest.mark.asyncio
async def test_flowd_autostart_status_stop_and_idle_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
    monkeypatch.setenv("GFLOW_CLI_DAEMON", "1")
    reset_settings()

    stopped_status = daemon_status_sync(tmp_path)
    assert stopped_status["running"] is False

    client = DaemonClient(home=tmp_path, idle_timeout=30.0)
    pong = await client.call("ping", auto_start=True)
    assert pong["ok"] is True
    assert isinstance(pong["pid"], int)

    running_status = daemon_status_sync(tmp_path)
    assert running_status["running"] is True
    assert running_status["pid"] == pong["pid"]

    cli_status = CliRunner().invoke(main, ["daemon", "status", "--json"])
    assert cli_status.exit_code == 0
    assert json.loads(cli_status.output)["running"] is True

    cli_stop = CliRunner().invoke(main, ["daemon", "stop", "--json"])
    assert cli_stop.exit_code == 0
    stop_payload = json.loads(cli_stop.output)
    assert stop_payload["was_running"] is True
    assert stop_payload["stopped"] is True

    idle_client = DaemonClient(home=tmp_path, idle_timeout=0.25)
    idle_pong = await idle_client.call("ping", auto_start=True)
    assert idle_pong["ok"] is True
    deadline = time.monotonic() + 4.0
    while daemon_status_sync(tmp_path)["running"] and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert daemon_status_sync(tmp_path)["running"] is False
    daemon_stop_sync(tmp_path)


@pytest.mark.asyncio
async def test_daemon_disabled_and_fault_silent_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profile_default"
    profile.mkdir()
    monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
    reset_settings()

    monkeypatch.setenv("GFLOW_CLI_DAEMON", "0")
    assert is_daemon_enabled() is False

    monkeypatch.delenv("GFLOW_CLI_DAEMON", raising=False)
    assert is_daemon_enabled() is (sys.platform != "win32")

    monkeypatch.setenv("GFLOW_CLI_DAEMON", "1")
    assert is_daemon_enabled() is (sys.platform != "win32")

    async def broken_credits(*_a: Any, **_kw: Any) -> CreditsInfo:
        raise DaemonUnavailableError("socket gone")

    async def broken_catalog(*_a: Any, **_kw: Any) -> object:
        raise DaemonUnavailableError("socket gone")

    async def broken_create(*_a: Any, **_kw: Any) -> ProjectInfo:
        raise DaemonUnavailableError("socket gone")

    monkeypatch.setattr(DaemonClient, "read_credits", broken_credits)
    monkeypatch.setattr(DaemonClient, "read_model_catalog", broken_catalog)
    monkeypatch.setattr(DaemonClient, "direct_create_project", broken_create)
    monkeypatch.setattr(flow_wire, "read_credits", AsyncMock(return_value=CreditsInfo(credits=99)))
    monkeypatch.setattr(
        flow_wire,
        "read_model_catalog",
        AsyncMock(return_value=[[None, None, None, "paper_volcano"]]),
    )
    monkeypatch.setattr(
        flow_wire,
        "direct_create_project",
        AsyncMock(return_value=ProjectInfo("proj-1", "Demo")),
    )

    meta = credits_svc._profile_meta("default")
    res = await credits_svc._read_wire(meta, get_settings())
    assert res is not None and res.credits == 99

    cat = await catalog_svc._fetch_model_catalog_payload(profile, get_settings())
    assert isinstance(cat, list)

    monkeypatch.setenv("GFLOW_CLI_WIRE_WRITES", "1")
    reset_settings()
    from gflow_cli import cli_project

    created = await cli_project._direct_create(profile, "Demo")
    assert created is not None and created.project_id == "proj-1"


@pytest.mark.skipif(sys.platform == "win32", reason="Unix sockets only")
@pytest.mark.asyncio
async def test_flowd_propagates_rate_limit_and_security_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, _ = _setup_mock_wire_profile(tmp_path, monkeypatch)

    def throttled_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "12"})

    def fake_make_client(*_a: Any, **_kw: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(throttled_handler), trust_env=False)

    monkeypatch.setattr(flow_wire, "make_http_client", fake_make_client)

    server = FlowDaemonServer(home=tmp_path, idle_timeout=30.0)
    assert await server.start() is True
    try:
        client = DaemonClient(home=tmp_path, socket_path=server.socket_path)
        with pytest.raises(RateLimitError) as rl:
            await client.read_credits(profile, settings=get_settings())
        assert rl.value.retry_after == 12.0

        outside = tmp_path.parent / "outside_home_profile"
        outside.mkdir(exist_ok=True)
        with pytest.raises(SecurityError):
            await client.read_credits(outside, settings=get_settings())
    finally:
        await server.stop()


def test_proxy_no_proxy_and_http_proxy_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(flow_wire, "_native_os_proxies", lambda: {})
    base = get_settings().model_copy(update={"browser_proxy": None})

    for bypass in ("*", "flow.google.com", ".google.com", "google.com", "flow.google.com:443"):
        monkeypatch.setattr(
            flow_wire,
            "getproxies",
            lambda b=bypass: {"https": "http://127.0.0.1:7897", "no": b},
        )
        assert flow_wire.resolve_effective_proxy(base) is None

    for non_match in ("localhost", "evilgoogle.com", "notflow.google.com", "flow.google.com:8443"):
        monkeypatch.setattr(
            flow_wire,
            "getproxies",
            lambda nm=non_match: {"https": "http://127.0.0.1:7897", "no": nm},
        )
        assert flow_wire.resolve_effective_proxy(base) == "http://127.0.0.1:7897"

    monkeypatch.setattr(flow_wire, "getproxies", lambda: {"http": "http://127.0.0.1:7897"})
    assert flow_wire.resolve_effective_proxy(base) is None

    monkeypatch.setattr(flow_wire, "proxy_configured", lambda: True)
    assert flow_wire.proxy_supported() is False
    assert direct_route.environment_reason() == "proxy_configured"


@pytest.mark.skipif(sys.platform == "win32", reason="Unix sockets only")
@pytest.mark.asyncio
async def test_flowd_honors_caller_proxy_per_request_and_blocks_unsupported_socks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, _ = _setup_mock_wire_profile(tmp_path, monkeypatch)
    seen_proxies: list[str | None] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, text=_SHELL_HTML)
        return httpx.Response(200, text=_NZLXG_OK)

    def spy_make_client(*_a: Any, **kw: Any) -> httpx.AsyncClient:
        seen_proxies.append(kw.get("proxy"))
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False)

    monkeypatch.setattr(flow_wire, "make_http_client", spy_make_client)

    server = FlowDaemonServer(home=tmp_path, idle_timeout=30.0)
    assert await server.start() is True
    try:
        client = DaemonClient(home=tmp_path, socket_path=server.socket_path)

        monkeypatch.setattr(flow_wire, "getproxies", lambda: {"https": "http://127.0.0.1:2222"})
        r1 = await client.read_credits(profile, settings=get_settings())
        assert r1.credits == 77

        monkeypatch.setattr(
            flow_wire,
            "getproxies",
            lambda: {"https": "http://127.0.0.1:2222", "no": "flow.google.com"},
        )
        r2 = await client.read_credits(profile, settings=get_settings())
        assert r2.credits == 77

        assert seen_proxies == ["http://127.0.0.1:2222", None]

        monkeypatch.setattr(flow_wire, "_has_socksio", lambda: False)
        monkeypatch.setattr(flow_wire, "getproxies", lambda: {"all": "socks5://127.0.0.1:1080"})
        with pytest.raises(flow_wire.WireReadUnavailable) as exc:
            await client.read_credits(profile, settings=get_settings())
        assert exc.value.reason is flow_wire.WireFallbackReason.PROXY_CONFIGURED

        with pytest.raises(flow_wire.WireReadUnavailable) as raw_exc:
            await client.call(
                "wire.read_credits",
                {
                    "profile_dir": str(profile),
                    "settings": {},
                    "effective_proxy": "socks5://127.0.0.1:1080",
                },
                auto_start=False,
            )
        assert raw_exc.value.reason is flow_wire.WireFallbackReason.PROXY_CONFIGURED
        assert seen_proxies == ["http://127.0.0.1:2222", None]
    finally:
        await server.stop()


@pytest.mark.skipif(sys.platform == "win32", reason="Unix sockets only")
@pytest.mark.asyncio
async def test_flowd_non_idempotent_project_create_never_replays_after_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gflow_cli import cli_project

    profile, _ = _setup_mock_wire_profile(tmp_path, monkeypatch)
    monkeypatch.setenv("GFLOW_CLI_DAEMON", "1")
    monkeypatch.setenv("GFLOW_CLI_WIRE_WRITES", "1")
    reset_settings()

    posts: list[str] = []
    mode = {"behavior": "eof"}

    async def fake_server_handler(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        line = await reader.readline()
        if line:
            req = json.loads(line.decode("utf-8"))
            posts.append(str(req["method"]))
            if mode["behavior"] == "timeout":
                await asyncio.sleep(0.4)
        writer.close()
        await writer.wait_closed()

    from gflow_cli import paths as paths_mod

    sock_path = paths_mod.daemon_socket_path(tmp_path)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    sock_path.unlink(missing_ok=True)
    fake_server = await asyncio.start_unix_server(fake_server_handler, path=str(sock_path))

    in_process_calls = [0]

    async def fail_if_in_process(*_a: Any, **_kw: Any) -> ProjectInfo:
        in_process_calls[0] += 1
        raise AssertionError("must never replay jHPbke in-process after post-send failure")

    monkeypatch.setattr(flow_wire, "direct_create_project", fail_if_in_process)
    monkeypatch.setattr(cli_project, "flow_wire", flow_wire)

    try:
        with pytest.raises(RpcResponseUnavailableError) as eof_exc:
            await cli_project._direct_create(profile, "NeverDuplicate")
        assert eof_exc.value.charged == "no"
        assert eof_exc.value.next_action == "reconcile"
        assert len(posts) == 1
        assert in_process_calls[0] == 0

        mode["behavior"] = "timeout"
        posts.clear()
        client = DaemonClient(home=tmp_path, socket_path=sock_path)
        with pytest.raises(DaemonPostSendError):
            await client.call(
                "wire.direct_create_project",
                {"profile_dir": str(profile), "title": "Slow", "effective_proxy": None},
                auto_start=True,
                timeout=0.1,
                idempotent=False,
            )
        assert len(posts) == 1
    finally:
        fake_server.close()
        await fake_server.wait_closed()
        sock_path.unlink(missing_ok=True)

    fallback_calls = [0]

    async def ok_in_process(*_a: Any, **_kw: Any) -> ProjectInfo:
        fallback_calls[0] += 1
        return ProjectInfo("proj-fallback", "PreSendFallback")

    monkeypatch.setattr(flow_wire, "direct_create_project", ok_in_process)
    monkeypatch.setattr(DaemonClient, "_spawn", lambda _self: (_ for _ in ()).throw(OSError("no")))
    with pytest.raises(DaemonPreSendError):
        await DaemonClient(home=tmp_path, socket_path=sock_path).call(
            "wire.direct_create_project", {}, auto_start=False, idempotent=False
        )
    created = await cli_project._direct_create(profile, "PreSendFallback")
    assert created is not None and created.project_id == "proj-fallback"
    assert fallback_calls[0] == 1


@pytest.mark.skipif(sys.platform == "win32", reason="Unix sockets only")
@pytest.mark.asyncio
async def test_flowd_clears_signed_out_on_cookie_rewrite_and_handles_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile, _ = _setup_mock_wire_profile(tmp_path, monkeypatch)
    http_hits = [0]
    auth_mode = {"ok": False}

    def handler(req: httpx.Request) -> httpx.Response:
        http_hits[0] += 1
        if not auth_mode["ok"]:
            return httpx.Response(401)
        if req.method == "GET":
            return httpx.Response(200, text=_SHELL_HTML)
        return httpx.Response(200, text=_NZLXG_OK)

    def fake_make_client(*_a: Any, **_kw: Any) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False)

    monkeypatch.setattr(flow_wire, "make_http_client", fake_make_client)

    server = FlowDaemonServer(home=tmp_path, idle_timeout=30.0)
    assert await server.start() is True
    try:
        client = DaemonClient(home=tmp_path, socket_path=server.socket_path)
        with pytest.raises(flow_wire.WireReadUnavailable) as e1:
            await client.read_credits(profile, settings=get_settings())
        assert e1.value.reason is flow_wire.WireFallbackReason.HTTP_401
        hits_after_first = http_hits[0]

        with pytest.raises(flow_wire.WireReadUnavailable) as e2:
            await client.read_credits(profile, settings=get_settings())
        assert e2.value.reason is flow_wire.WireFallbackReason.HTTP_401
        assert http_hits[0] == hits_after_first

        auth_mode["ok"] = True
        cookies_file = profile / "Default" / "Network" / "Cookies"
        cookies_file.write_bytes(b"v2-relogged-in-cookies")
        os.utime(cookies_file, ns=(time.time_ns() + 20_000, time.time_ns() + 20_000))

        recovered = await client.read_credits(profile, settings=get_settings())
        assert recovered.credits == 77
        assert http_hits[0] > hits_after_first

        cookies_file.unlink()

        def unreadable(_p: Path) -> list[tuple[str, str]]:
            from gflow_cli.auth.cookies import CookieStoreUnreadable

            raise CookieStoreUnreadable("deleted")

        monkeypatch.setattr(flow_wire, "read_cookies_for", unreadable)
        with pytest.raises(flow_wire.WireReadUnavailable) as e3:
            await client.read_credits(profile, settings=get_settings())
        assert e3.value.reason is flow_wire.WireFallbackReason.STORE_UNREADABLE
    finally:
        await server.stop()


@pytest.mark.skipif(sys.platform == "win32", reason="Unix sockets only")
@pytest.mark.asyncio
async def test_flowd_double_spawn_leaves_no_zombie_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
    monkeypatch.setenv("GFLOW_CLI_DAEMON", "1")
    reset_settings()

    client = DaemonClient(home=tmp_path, idle_timeout=30.0)
    pong = await client.call("ping", auto_start=True)
    daemon_pid = int(pong["pid"])

    ppid_proc = subprocess.run(
        ["ps", "-o", "ppid=", "-p", str(daemon_pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ppid_proc.stdout.strip() != str(os.getpid())

    stop_res = daemon_stop_sync(tmp_path)
    assert stop_res["stopped"] is True

    ps_out = subprocess.run(
        ["ps", "-o", "pid=,ppid=,stat="],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    my_zombies = [
        line
        for line in ps_out.splitlines()
        if len(line.split()) >= 3 and line.split()[1] == str(os.getpid()) and "Z" in line.split()[2]
    ]
    assert my_zombies == []
