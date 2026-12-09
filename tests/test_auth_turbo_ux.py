"""Offline verification suite for Slice 3 auth turbo & macOS UX upgrades."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from structlog.testing import capture_logs

from gflow_cli.api import flow_wire
from gflow_cli.api.dto import CreditsInfo
from gflow_cli.auth import cookies as cookies_mod
from gflow_cli.auth import internal_chromium, real_chrome, verification
from gflow_cli.auth.factory import AuthStrategyFactory
from gflow_cli.auth.renew import RenewResult
from gflow_cli.auth.verification import (
    FlowSessionOutcome,
    FlowSessionStatus,
    verify_flow_profile,
)
from gflow_cli.config import reset_settings
from gflow_cli.errors import AuthLoginTimeoutError

_UNIX_TO_NT_OFFSET = 11644473600


def _encrypt_v10(
    value: str,
    host_key: str,
    *,
    password: bytes = b"mock_password",
    version: int = 24,
    override_hash_host: str | None = None,
) -> bytes:
    key = hashlib.pbkdf2_hmac("sha1", password, b"saltysalt", 1003, dklen=16)
    raw = value.encode("utf-8")
    if version >= 24:
        hash_host = override_hash_host if override_hash_host is not None else host_key
        raw = hashlib.sha256(hash_host.encode("utf-8")).digest() + raw
    padder = padding.PKCS7(128).padder()
    padded = padder.update(raw) + padder.finalize()
    cipher = Cipher(algorithms.AES(key), modes.CBC(b" " * 16))
    encryptor = cipher.encryptor()
    return b"v10" + encryptor.update(padded) + encryptor.finalize()


def _create_chromium_cookie_db(
    profile_dir: Path,
    rows: list[tuple[str, str, str, bytes, str, int]],
    *,
    version: int = 24,
    wal_mode: bool = False,
) -> Path:
    jar = profile_dir / "Default" / "Network" / "Cookies"
    jar.parent.mkdir(parents=True, exist_ok=True)
    jar.unlink(missing_ok=True)
    conn = sqlite3.connect(jar)
    if wal_mode:
        conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("INSERT INTO meta (key, value) VALUES ('version', ?)", (str(version),))
    conn.execute(
        "CREATE TABLE cookies ("
        "host_key TEXT, name TEXT, value TEXT, encrypted_value BLOB, path TEXT, expires_utc INTEGER"
        ")"
    )
    conn.executemany(
        "INSERT INTO cookies VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()
    return jar


def _future_nt_micros(offset_s: int = 3600) -> int:
    return int((time.time() + offset_s + _UNIX_TO_NT_OFFSET) * 1_000_000)


def _past_nt_micros() -> int:
    return int((time.time() - 3600 + _UNIX_TO_NT_OFFSET) * 1_000_000)


def _mock_migrated_page(
    *,
    url: str = "https://flow.google.com/",
    workspace_visible: bool = True,
    unavailable_visible: bool = False,
    snlm0e: str | None = "snlm0e-valid-token",
    email_label: str = "Google Account: User (user@example.com)",
) -> MagicMock:
    page = MagicMock(name="page")
    page.url = url
    page.is_closed = MagicMock(return_value=False)
    page.goto = AsyncMock(return_value=MagicMock(status=200))
    page.evaluate = AsyncMock(return_value=snlm0e)
    page.bring_to_front = AsyncMock()

    anchor = MagicMock(name="anchor")
    anchor.is_visible = AsyncMock(return_value=workspace_visible)
    anchor.wait_for = AsyncMock(side_effect=None if workspace_visible else TimeoutError())

    unavailable = MagicMock(name="unavailable")
    unavailable.is_visible = AsyncMock(return_value=unavailable_visible)

    signout = MagicMock(name="signout")
    signout.count = AsyncMock(return_value=1 if email_label else 0)
    signout.get_attribute = AsyncMock(return_value=email_label)

    def _locator(selector: str) -> MagicMock:
        if "unavailable" in selector:
            return MagicMock(first=unavailable)
        if "SignOutOptions" in selector:
            return MagicMock(first=signout)
        return MagicMock(first=anchor)

    page.locator.side_effect = _locator
    return page


class TestLazyAuthExports:
    def test_import_auth_does_not_import_playwright(self) -> None:
        code = "; ".join(
            [
                "import sys",
                "import gflow_cli.auth as auth",
                "has_pw = any(m.startswith('playwright') for m in sys.modules)",
                "print(has_pw, 'RealChromeStrategy' in dir(auth))",
            ]
        )
        root = Path(__file__).resolve().parents[1]
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.split() == ["False", "True"], out.stdout

    def test_lazy_getattr_resolves_all_exports_and_rejects_unknown(self) -> None:
        from gflow_cli import auth
        from gflow_cli.auth.internal_chromium import InternalChromiumStrategy
        from gflow_cli.auth.real_chrome import RealChromeStrategy

        assert auth.AuthStrategyFactory is AuthStrategyFactory
        assert auth.InternalChromiumStrategy is InternalChromiumStrategy
        assert auth.RealChromeStrategy is RealChromeStrategy
        with pytest.raises(AttributeError):
            _ = auth.nonexistent_symbol


class TestMacosMockKeychainCookies:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("db_version", [23, 24])
    async def test_decrypts_v23_and_v24_mock_keychain_without_playwright(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        db_version: int,
    ) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        reset_settings()
        profile = tmp_path / "profile_macos"
        future = _future_nt_micros()
        past = _past_nt_micros()
        _create_chromium_cookie_db(
            profile,
            [
                (
                    ".google.com",
                    "SAPISID",
                    "",
                    _encrypt_v10("sapi-secret", ".google.com", version=db_version),
                    "/",
                    future,
                ),
                (
                    "flow.google.com",
                    "__Secure-OSID",
                    "",
                    _encrypt_v10("osid-secret", "flow.google.com", version=db_version),
                    "/",
                    future,
                ),
                (
                    ".flow.google.com",
                    "_ga_1",
                    "",
                    _encrypt_v10("ga-val", ".flow.google.com", version=db_version),
                    "/",
                    future,
                ),
                (
                    "labs.google",
                    "__Secure-next-auth.session-token",
                    "",
                    _encrypt_v10("labs-tok", "labs.google", version=db_version),
                    "/fx",
                    future,
                ),
                (
                    "flow.google.com",
                    "EXPIRED",
                    "",
                    _encrypt_v10("old-val", "flow.google.com", version=db_version),
                    "/",
                    past,
                ),
                (
                    "accounts.google.com",
                    "LSID",
                    "",
                    _encrypt_v10("acct-val", "accounts.google.com", version=db_version),
                    "/",
                    future,
                ),
            ],
            version=db_version,
        )
        monkeypatch.setattr(cookies_mod, "_SKIP_DIRECT_READ", True)
        monkeypatch.setattr(cookies_mod.sys, "platform", "darwin")
        pw_fallback = AsyncMock(side_effect=AssertionError("Playwright must not run"))
        monkeypatch.setattr(cookies_mod, "_get_chrome_cookies_playwright", pw_fallback)

        snap = await cookies_mod.get_chrome_cookie_snapshot(profile)
        assert snap.google_session is True
        assert snap.httpx_cookies == {"__Secure-next-auth.session-token": "labs-tok"}
        pw_fallback.assert_not_awaited()

        pairs = cookies_mod.read_cookies_for(profile)
        assert sorted(pairs) == sorted(
            [
                ("SAPISID", "sapi-secret"),
                ("__Secure-OSID", "osid-secret"),
                ("_ga_1", "ga-val"),
            ]
        )

    @pytest.mark.asyncio
    async def test_v24_domain_hash_mismatch_fails_closed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        reset_settings()
        profile = tmp_path / "profile_tampered"
        _create_chromium_cookie_db(
            profile,
            [
                (
                    "flow.google.com",
                    "__Secure-OSID",
                    "",
                    _encrypt_v10(
                        "secret-value", "flow.google.com", version=24, override_hash_host="evil.com"
                    ),
                    "/",
                    _future_nt_micros(),
                )
            ],
            version=24,
        )
        monkeypatch.setattr(cookies_mod, "_SKIP_DIRECT_READ", True)
        monkeypatch.setattr(cookies_mod.sys, "platform", "darwin")
        fallback_snap = cookies_mod.ChromeCookieSnapshot(httpx_cookies={}, google_session=False)
        pw_fallback = AsyncMock(return_value=fallback_snap)
        monkeypatch.setattr(cookies_mod, "_get_chrome_cookies_playwright", pw_fallback)

        with capture_logs() as logs:
            assert await cookies_mod.get_chrome_cookie_snapshot(profile) is fallback_snap
        pw_fallback.assert_awaited_once_with(profile_dir=profile)
        assert "secret-value" not in repr(logs)

        with pytest.raises(cookies_mod.CookieStoreUnreadable) as excinfo:
            cookies_mod.read_cookies_for(profile)
        assert str(excinfo.value) == "PermissionError"
        assert "secret-value" not in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_real_keychain_wrong_key_fails_closed_to_playwright(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        reset_settings()
        profile = tmp_path / "profile_real_kc"
        secret_token = "never-leak-this-cookie-token"
        _create_chromium_cookie_db(
            profile,
            [
                (
                    "flow.google.com",
                    "__Secure-OSID",
                    "",
                    _encrypt_v10(
                        secret_token,
                        "flow.google.com",
                        password=b"real_keychain_secret",
                        version=24,
                    ),
                    "/",
                    _future_nt_micros(),
                )
            ],
            version=24,
        )
        monkeypatch.setattr(cookies_mod, "_SKIP_DIRECT_READ", True)
        monkeypatch.setattr(cookies_mod.sys, "platform", "darwin")
        fallback_snap = cookies_mod.ChromeCookieSnapshot(httpx_cookies={}, google_session=True)
        pw_fallback = AsyncMock(return_value=fallback_snap)
        monkeypatch.setattr(cookies_mod, "_get_chrome_cookies_playwright", pw_fallback)

        with capture_logs() as logs:
            snap = await cookies_mod.get_chrome_cookie_snapshot(profile)
        assert snap is fallback_snap
        pw_fallback.assert_awaited_once_with(profile_dir=profile)
        assert secret_token not in repr(logs)

        with pytest.raises(cookies_mod.CookieStoreUnreadable) as excinfo:
            cookies_mod.read_cookies_for(profile)
        assert str(excinfo.value) == "PermissionError"
        assert secret_token not in str(excinfo.value)

    def test_non_v10_prefix_and_wal_uncheckpointed_copy(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        reset_settings()
        monkeypatch.setattr(cookies_mod, "_SKIP_DIRECT_READ", True)
        monkeypatch.setattr(cookies_mod.sys, "platform", "darwin")

        bad_profile = tmp_path / "profile_v11"
        _create_chromium_cookie_db(
            bad_profile,
            [("flow.google.com", "OSID", "", b"v11" + b"\x00" * 16, "/", _future_nt_micros())],
            version=24,
        )
        with pytest.raises(cookies_mod.CookieStoreUnreadable):
            cookies_mod.read_cookies_for(bad_profile)

        wal_profile = tmp_path / "profile_wal"
        jar = _create_chromium_cookie_db(wal_profile, [], version=24, wal_mode=True)
        writer = sqlite3.connect(jar)
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(
            "INSERT INTO cookies VALUES (?, ?, ?, ?, ?, ?)",
            (
                "flow.google.com",
                "__Secure-OSID",
                "",
                _encrypt_v10("wal-fresh-cookie", "flow.google.com", version=24),
                "/",
                _future_nt_micros(),
            ),
        )
        writer.commit()
        try:
            assert cookies_mod.read_cookies_for(wal_profile) == [
                ("__Secure-OSID", "wal-fresh-cookie")
            ]
        finally:
            writer.close()


class TestTwoTierVerification:
    @pytest.mark.asyncio
    async def test_tier1_wire_authenticates_without_browser_and_never_spoofs_stale_account(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        monkeypatch.setenv("GFLOW_CLI_WIRE_READS", "1")
        reset_settings()
        profile = tmp_path / "profile_default"
        profile.mkdir()
        (profile / ".gflow_account").write_text("alice@example.com", encoding="utf-8")

        read_credits = AsyncMock(return_value=CreditsInfo(credits=100))
        monkeypatch.setattr(flow_wire, "read_credits", read_credits)
        pw_mock = MagicMock(side_effect=AssertionError("Tier-2 browser must not run"))
        monkeypatch.setattr("gflow_cli.auth.strategies.async_playwright", pw_mock)

        status = await verify_flow_profile(profile, source="status")

        assert status.outcome is FlowSessionOutcome.AUTHENTICATED
        assert status.user_email is None
        read_credits.assert_awaited_once_with(profile)
        pw_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_require_email_attests_server_identity_and_clears_stale_account_when_absent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        monkeypatch.setenv("GFLOW_CLI_WIRE_READS", "1")
        reset_settings()
        profile = tmp_path / "profile_switch"
        profile.mkdir()
        (profile / ".gflow_account").write_text("alice@example.com", encoding="utf-8")
        monkeypatch.setattr(
            flow_wire, "read_credits", AsyncMock(return_value=CreditsInfo(credits=50))
        )

        bob_page = _mock_migrated_page(
            url="https://flow.google.com/",
            workspace_visible=True,
            email_label="Google Account: Bob (bob@example.com)",
        )
        ctx = MagicMock()
        ctx.cookies = AsyncMock(
            return_value=[
                {"name": "SAPISID", "domain": ".google.com"},
                {"name": "__Secure-OSID", "domain": ".flow.google.com"},
            ]
        )
        ctx.new_page = AsyncMock(return_value=bob_page)
        ctx.add_init_script = AsyncMock()
        ctx.close = AsyncMock()
        pw = MagicMock()
        pw.chromium.launch_persistent_context = AsyncMock(return_value=ctx)
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=pw)
        cm.__aexit__ = AsyncMock(return_value=False)
        monkeypatch.setattr(
            "gflow_cli.auth.strategies.async_playwright", MagicMock(return_value=cm)
        )

        bob_status = await verify_flow_profile(profile, source="chrome", require_email=True)
        assert bob_status.outcome is FlowSessionOutcome.AUTHENTICATED
        assert bob_status.user_email == "bob@example.com"

        no_label_page = _mock_migrated_page(
            url="https://flow.google.com/",
            workspace_visible=True,
            email_label="",
        )
        ctx.new_page = AsyncMock(return_value=no_label_page)
        ctx.request.get = AsyncMock(
            return_value=MagicMock(
                status=200,
                url="https://accounts.google.com/ServiceLogin",
                text=AsyncMock(return_value="<html>signin</html>"),
            )
        )
        unlabelled = await verify_flow_profile(profile, source="chrome", require_email=True)
        assert unlabelled.outcome is FlowSessionOutcome.AUTHENTICATED
        assert unlabelled.user_email is None
        verification.record_account(profile, unlabelled.user_email)
        assert not (profile / ".gflow_account").exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc_factory",
        [
            lambda: KeyError("secretstorage"),
            lambda: RuntimeError("Failed to decrypt the cipher text with DPAPI"),
            lambda: ValueError("unexpected keyring error"),
        ],
    )
    async def test_tier1_fallback_never_leaks_browser_cookie3_exceptions(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        exc_factory: Any,
    ) -> None:
        browser_cookie3: Any = importlib.import_module("browser_cookie3")

        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        monkeypatch.setenv("GFLOW_CLI_WIRE_READS", "1")
        reset_settings()
        profile = tmp_path / "profile_linux_keyring"
        (profile / "Default" / "Network").mkdir(parents=True)
        (profile / "Default" / "Network" / "Cookies").write_bytes(b"SQLite format 3\x00")
        (profile / "Local State").write_text("{}", encoding="utf-8")

        monkeypatch.setattr(cookies_mod, "_SKIP_DIRECT_READ", False)
        monkeypatch.setattr(
            flow_wire,
            "read_credits",
            AsyncMock(
                side_effect=flow_wire.WireReadUnavailable(
                    flow_wire.WireFallbackReason.STORE_UNREADABLE
                )
            ),
        )
        monkeypatch.setattr(browser_cookie3, "chrome", MagicMock(side_effect=exc_factory()))
        tier2_verdict = FlowSessionStatus(
            outcome=FlowSessionOutcome.AUTHENTICATED,
            user_email="ok@example.com",
            source="status",
        )
        monkeypatch.setattr(
            verification,
            "_verify_migrated_host_fallback",
            AsyncMock(return_value=tier2_verdict),
        )

        status = await verify_flow_profile(profile, source="status")
        assert status is tier2_verdict

    @pytest.mark.asyncio
    async def test_tier1_distinguishes_no_session_and_google_session_only_without_browser(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        monkeypatch.setenv("GFLOW_CLI_WIRE_READS", "1")
        reset_settings()
        monkeypatch.setattr(cookies_mod, "_SKIP_DIRECT_READ", True)
        monkeypatch.setattr(cookies_mod.sys, "platform", "darwin")
        monkeypatch.setattr(
            flow_wire,
            "read_credits",
            AsyncMock(
                side_effect=flow_wire.WireReadUnavailable(
                    flow_wire.WireFallbackReason.SIGNED_OUT_SHELL
                )
            ),
        )
        pw_mock = MagicMock(side_effect=AssertionError("browser must not launch"))
        monkeypatch.setattr("gflow_cli.auth.strategies.async_playwright", pw_mock)

        empty_profile = tmp_path / "profile_empty"
        empty_profile.mkdir()
        status_empty = await verify_flow_profile(empty_profile, source="status")
        assert status_empty.outcome is FlowSessionOutcome.NO_SESSION

        google_only = tmp_path / "profile_google_only"
        _create_chromium_cookie_db(
            google_only,
            [
                (
                    ".google.com",
                    "SAPISID",
                    "",
                    _encrypt_v10("sapi", ".google.com"),
                    "/",
                    _future_nt_micros(),
                )
            ],
            version=24,
        )
        status_google = await verify_flow_profile(google_only, source="status")
        assert status_google.outcome is FlowSessionOutcome.GOOGLE_SESSION_ONLY
        pw_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_tier2_reports_identity_recheck_pending_on_about(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        monkeypatch.setenv("GFLOW_CLI_WIRE_READS", "1")
        reset_settings()
        monkeypatch.setattr(cookies_mod, "_SKIP_DIRECT_READ", True)
        monkeypatch.setattr(cookies_mod.sys, "platform", "darwin")

        profile = tmp_path / "profile_recheck"
        _create_chromium_cookie_db(
            profile,
            [
                (
                    ".google.com",
                    "SAPISID",
                    "",
                    _encrypt_v10("sapi", ".google.com"),
                    "/",
                    _future_nt_micros(),
                ),
                (
                    "flow.google.com",
                    "__Secure-OSID",
                    "",
                    _encrypt_v10("osid", "flow.google.com"),
                    "/",
                    _future_nt_micros(),
                ),
            ],
            version=24,
        )
        monkeypatch.setattr(
            flow_wire,
            "read_credits",
            AsyncMock(
                side_effect=flow_wire.WireReadUnavailable(flow_wire.WireFallbackReason.REDIRECT)
            ),
        )
        about_page = _mock_migrated_page(
            url="https://flow.google.com/about", workspace_visible=False
        )
        ctx = MagicMock()
        ctx.cookies = AsyncMock(
            return_value=[
                {"name": "SAPISID", "domain": ".google.com"},
                {"name": "__Secure-OSID", "domain": ".flow.google.com"},
            ]
        )
        ctx.new_page = AsyncMock(return_value=about_page)
        ctx.add_init_script = AsyncMock()
        ctx.close = AsyncMock()
        pw = MagicMock()
        pw.chromium.launch_persistent_context = AsyncMock(return_value=ctx)
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=pw)
        cm.__aexit__ = AsyncMock(return_value=False)
        monkeypatch.setattr(
            "gflow_cli.auth.strategies.async_playwright", MagicMock(return_value=cm)
        )

        status = await verify_flow_profile(profile, source="status")

        assert status.outcome is FlowSessionOutcome.IDENTITY_RECHECK_PENDING
        assert not status.authenticated
        pw.chromium.launch_persistent_context.assert_awaited_once()

        renew_result = RenewResult(verdict=status, landing=None, labs_stale=False)
        assert renew_result.result == "public_landing"
        assert renew_result.renewed is False

    @pytest.mark.asyncio
    async def test_tier2_ignores_myaccount_redirect_when_flow_workspace_renders(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        monkeypatch.setenv("GFLOW_CLI_WIRE_READS", "1")
        reset_settings()
        monkeypatch.setattr(cookies_mod, "_SKIP_DIRECT_READ", True)
        monkeypatch.setattr(cookies_mod.sys, "platform", "darwin")
        profile = tmp_path / "profile_myaccount_redirect"
        _create_chromium_cookie_db(
            profile,
            [
                (
                    ".google.com",
                    "SAPISID",
                    "",
                    _encrypt_v10("sapi", ".google.com"),
                    "/",
                    _future_nt_micros(),
                ),
                (
                    "flow.google.com",
                    "__Secure-OSID",
                    "",
                    _encrypt_v10("osid", "flow.google.com"),
                    "/",
                    _future_nt_micros(),
                ),
            ],
            version=24,
        )

        monkeypatch.setattr(
            flow_wire,
            "read_credits",
            AsyncMock(
                side_effect=flow_wire.WireReadUnavailable(
                    flow_wire.WireFallbackReason.PROXY_CONFIGURED
                )
            ),
        )
        workspace_page = _mock_migrated_page(
            url="https://flow.google.com/",
            workspace_visible=True,
            email_label="",
        )
        myaccount_resp = MagicMock(
            status=200,
            url="https://accounts.google.com/ServiceLogin?continue=https://myaccount.google.com/",
            text=AsyncMock(return_value="<html>sign in</html>"),
        )
        ctx = MagicMock()
        ctx.cookies = AsyncMock(
            return_value=[
                {"name": "SAPISID", "domain": ".google.com"},
                {"name": "__Secure-OSID", "domain": ".flow.google.com"},
            ]
        )
        ctx.new_page = AsyncMock(return_value=workspace_page)
        ctx.request.get = AsyncMock(return_value=myaccount_resp)
        ctx.add_init_script = AsyncMock()
        ctx.close = AsyncMock()
        pw = MagicMock()
        pw.chromium.launch_persistent_context = AsyncMock(return_value=ctx)
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=pw)
        cm.__aexit__ = AsyncMock(return_value=False)
        monkeypatch.setattr(
            "gflow_cli.auth.strategies.async_playwright", MagicMock(return_value=cm)
        )

        status = await verify_flow_profile(profile, source="status")

        assert status.outcome is FlowSessionOutcome.AUTHENTICATED
        assert status.user_email is None
        pw.chromium.launch_persistent_context.assert_awaited_once()


class TestInternalChromiumThreeLockGate:
    def test_login_entry_points_directly_to_flow_google_com(self) -> None:
        assert internal_chromium.GEMINI_URL == "https://flow.google.com/"
        assert real_chrome.GEMINI_URL == "https://flow.google.com/"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("workspace_visible", "unavailable_visible", "snlm0e"),
        [
            (False, False, None),
            (True, False, None),
            (False, False, "valid-snlm0e"),
            (True, True, "valid-snlm0e"),
        ],
    )
    async def test_stale_cookies_or_incomplete_locks_never_close_chrome_early(
        self,
        workspace_visible: bool,
        unavailable_visible: bool,
        snlm0e: str | None,
    ) -> None:
        page = _mock_migrated_page(
            url="https://flow.google.com/",
            workspace_visible=workspace_visible,
            unavailable_visible=unavailable_visible,
            snlm0e=snlm0e,
        )
        ctx = MagicMock()
        ctx.cookies = AsyncMock(
            return_value=[
                {"name": "SAPISID", "domain": ".google.com"},
                {"name": "__Secure-OSID", "domain": ".flow.google.com"},
            ]
        )

        with (
            patch("gflow_cli.auth.internal_chromium.asyncio.sleep", AsyncMock()),
            pytest.raises(AuthLoginTimeoutError),
        ):
            await internal_chromium.poll_session_until_authenticated(
                ctx,
                page,
                0.05,
                "chrome",
                raise_on_close=False,
            )

    @pytest.mark.asyncio
    async def test_positive_three_lock_passes_and_extracts_email(self) -> None:
        page = _mock_migrated_page(
            url="https://flow.google.com/",
            workspace_visible=True,
            unavailable_visible=False,
            snlm0e="snlm0e-live",
            email_label="Google Account: Owner (owner@example.com)",
        )
        ctx = MagicMock()
        ctx.cookies = AsyncMock(return_value=[])

        with patch("gflow_cli.auth.internal_chromium.asyncio.sleep", AsyncMock()):
            status = await internal_chromium.poll_session_until_authenticated(
                ctx,
                page,
                5,
                "chrome",
                raise_on_close=False,
            )

        assert status is not None
        assert status.outcome is FlowSessionOutcome.AUTHENTICATED
        assert status.user_email == "owner@example.com"


class TestMacosFocusAndCleanChrome:
    def test_macos_geometry_and_factory_clean_chrome(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        assert internal_chromium.login_window_geometry_args(platform="darwin") == (
            "--window-size=1280,860",
            "--window-position=80,80",
        )
        assert internal_chromium.login_window_geometry_args(platform="linux") == (
            "--window-size=1920,1080",
            "--window-position=0,0",
        )

        monkeypatch.setattr(real_chrome.sys, "platform", "darwin")
        args = real_chrome._build_chrome_args("/Applications/Chrome", Path("prof"), headless=False)
        assert "--window-size=1280,860" in args
        assert "--window-position=80,80" in args
        assert "--use-mock-keychain" in args
        assert not any("--remote-debugging-port" in a for a in args)
        assert args[-1] == "https://flow.google.com/"

        with patch("gflow_cli.browser_manager.is_chrome_available", return_value=True):
            strategy = AuthStrategyFactory().create("clean-chrome")
        assert isinstance(strategy, real_chrome.RealChromeStrategy)
        assert strategy._clean_chrome is True

    @pytest.mark.asyncio
    async def test_macos_osascript_activation_and_singleton_pid_lookup(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        profile = tmp_path / "profile_pid"
        profile.mkdir()
        os.symlink("MacBook.local-42424", profile / "SingletonLock")
        assert real_chrome.find_profile_browser_pid(profile) == 42424

        captured: list[str] = []

        def _fake_osascript(script: str) -> bool:
            captured.append(script)
            return True

        monkeypatch.setattr(real_chrome.sys, "platform", "darwin")
        monkeypatch.setattr(real_chrome, "_run_osascript", _fake_osascript)

        page = MagicMock()
        page.bring_to_front = AsyncMock()
        assert await real_chrome.bring_window_to_front(page, profile) is True
        page.bring_to_front.assert_awaited_once()
        assert captured == [
            'tell application "System Events" to set frontmost of '
            "(first process whose unix id is 42424) to true\n"
        ]

        monkeypatch.setattr(real_chrome.sys, "platform", "linux")
        assert await real_chrome.activate_macos_window_by_pid(42424) is False

    @pytest.mark.asyncio
    async def test_clean_chrome_polls_disk_cookies_and_wire_then_auto_closes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        gflow_home = tmp_path / "gflow_home"
        gflow_home.mkdir()
        profile = gflow_home / "profile_default"
        monkeypatch.setenv("GFLOW_CLI_HOME", str(gflow_home))
        monkeypatch.setenv("GFLOW_CLI_WIRE_READS", "1")
        reset_settings()

        monkeypatch.setattr(cookies_mod, "_SKIP_DIRECT_READ", True)
        monkeypatch.setattr(cookies_mod.sys, "platform", "darwin")
        monkeypatch.setattr(real_chrome.sys, "platform", "darwin")
        monkeypatch.setattr(real_chrome, "CLEAN_CHROME_POLL_INTERVAL_S", 0.02)
        monkeypatch.setattr(real_chrome, "_MACOS_ACTIVATE_DELAY_S", 0.01)

        activated_pids: list[object] = []

        async def _fake_activate(pid: object) -> bool:
            activated_pids.append(pid)
            return True

        monkeypatch.setattr(real_chrome, "activate_macos_window_by_pid", _fake_activate)

        closed = asyncio.Event()
        proc = MagicMock(name="proc")
        proc.pid = 54321

        async def _wait() -> int:
            await closed.wait()
            return 0

        proc.wait = _wait
        proc.terminate = MagicMock(side_effect=lambda: closed.set())
        proc.kill = MagicMock()

        async def _spawn(*_args: object, **_kwargs: object) -> MagicMock:
            async def _write_fresh_cookies_soon() -> None:
                await asyncio.sleep(0.03)
                _create_chromium_cookie_db(
                    profile,
                    [
                        (
                            ".google.com",
                            "SAPISID",
                            "",
                            _encrypt_v10("new-sapi", ".google.com"),
                            "/",
                            _future_nt_micros(),
                        ),
                        (
                            "flow.google.com",
                            "__Secure-OSID",
                            "",
                            _encrypt_v10("new-osid", "flow.google.com"),
                            "/",
                            _future_nt_micros(),
                        ),
                    ],
                    version=24,
                )

            asyncio.create_task(_write_fresh_cookies_soon())
            return proc

        read_credits = AsyncMock(return_value=CreditsInfo(credits=250))
        monkeypatch.setattr(flow_wire, "read_credits", read_credits)
        pw_launch = AsyncMock(side_effect=AssertionError("Playwright must not run in clean-chrome"))

        with (
            patch(
                "gflow_cli.auth.real_chrome.find_chrome_executable",
                return_value="/Applications/Chrome",
            ),
            patch("gflow_cli.auth.real_chrome.asyncio.create_subprocess_exec", side_effect=_spawn),
            patch("gflow_cli.auth.strategies.async_playwright", pw_launch),
            patch("gflow_cli.auth.real_chrome.asyncio.sleep", AsyncMock()),
            patch(
                "gflow_cli.auth.real_chrome.verify_flow_profile",
                AsyncMock(
                    return_value=FlowSessionStatus(
                        outcome=FlowSessionOutcome.AUTHENTICATED,
                        user_email="clean@example.com",
                        source="chrome",
                    )
                ),
            ),
        ):
            strategy = real_chrome.RealChromeStrategy(timeout_seconds=5, clean_chrome=True)
            await strategy.login(profile, headless=False)

        assert activated_pids == [54321]
        proc.terminate.assert_called_once()
        read_credits.assert_awaited()
        pw_launch.assert_not_awaited()
        assert (profile / ".gflow_browser_strategy").read_text(encoding="utf-8") == "chrome"
        assert (profile / ".gflow_account").read_text(encoding="utf-8") == "clean@example.com"

    @pytest.mark.asyncio
    async def test_clean_chrome_ignores_unchanged_stale_cookies_until_new_login(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GFLOW_CLI_HOME", str(tmp_path))
        reset_settings()
        monkeypatch.setattr(cookies_mod, "_SKIP_DIRECT_READ", True)
        monkeypatch.setattr(cookies_mod.sys, "platform", "darwin")
        profile = tmp_path / "profile_stale"
        _create_chromium_cookie_db(
            profile,
            [
                (
                    ".google.com",
                    "SAPISID",
                    "",
                    _encrypt_v10("stale-sapi", ".google.com"),
                    "/",
                    _future_nt_micros(),
                ),
                (
                    "flow.google.com",
                    "__Secure-OSID",
                    "",
                    _encrypt_v10("stale-osid", "flow.google.com"),
                    "/",
                    _future_nt_micros(),
                ),
            ],
            version=24,
        )
        _, initial_fp = real_chrome._auth_cookie_fingerprint(profile)
        wire_probe = AsyncMock(return_value=True)
        monkeypatch.setattr(real_chrome, "_probe_clean_chrome_wire", wire_probe)

        assert await real_chrome._poll_clean_chrome_once(profile, initial_fp) is False
        wire_probe.assert_not_awaited()

        _create_chromium_cookie_db(
            profile,
            [
                (
                    ".google.com",
                    "SAPISID",
                    "",
                    _encrypt_v10("fresh-sapi", ".google.com"),
                    "/",
                    _future_nt_micros(),
                ),
                (
                    "flow.google.com",
                    "__Secure-OSID",
                    "",
                    _encrypt_v10("fresh-osid", "flow.google.com"),
                    "/",
                    _future_nt_micros(),
                ),
            ],
            version=24,
        )
        assert await real_chrome._poll_clean_chrome_once(profile, initial_fp) is True
        wire_probe.assert_awaited_once_with(profile)

    @pytest.mark.asyncio
    async def test_clean_chrome_exiting_during_post_detect_sleep_succeeds_cleanly(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        gflow_home = tmp_path / "gflow_home"
        gflow_home.mkdir()
        profile = gflow_home / "profile_race"
        monkeypatch.setenv("GFLOW_CLI_HOME", str(gflow_home))
        reset_settings()

        real_proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "pass",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await real_proc.wait()
        await real_chrome._terminate_and_reap(real_proc)

        stale_proc = MagicMock(name="exited_unreaped_proc")
        stale_proc.returncode = None
        stale_proc.terminate = MagicMock(side_effect=ProcessLookupError)
        stale_proc.kill = MagicMock(side_effect=ProcessLookupError)
        stale_proc.wait = AsyncMock(return_value=0)
        await real_chrome._terminate_and_reap(stale_proc)

        monkeypatch.setattr(real_chrome, "CLEAN_CHROME_POLL_INTERVAL_S", 0.02)
        monkeypatch.setattr(real_chrome, "_MACOS_ACTIVATE_DELAY_S", 0.01)
        monkeypatch.setattr(
            real_chrome, "activate_macos_window_by_pid", AsyncMock(return_value=True)
        )
        monkeypatch.setattr(real_chrome, "_poll_clean_chrome_once", AsyncMock(return_value=True))

        real_create_subprocess_exec = asyncio.create_subprocess_exec

        async def _spawn_short_lived(
            *_args: object, **_kwargs: object
        ) -> asyncio.subprocess.Process:
            return await real_create_subprocess_exec(
                sys.executable,
                "-c",
                "import time; time.sleep(0.15)",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )

        verify_mock = AsyncMock(
            return_value=FlowSessionStatus(
                outcome=FlowSessionOutcome.AUTHENTICATED,
                user_email="race@example.com",
                source="chrome",
            )
        )
        with (
            patch(
                "gflow_cli.auth.real_chrome.find_chrome_executable",
                return_value="/Applications/Chrome",
            ),
            patch(
                "gflow_cli.auth.real_chrome.asyncio.create_subprocess_exec",
                side_effect=_spawn_short_lived,
            ),
            patch("gflow_cli.auth.real_chrome.verify_flow_profile", verify_mock),
        ):
            strategy = real_chrome.RealChromeStrategy(timeout_seconds=5, clean_chrome=True)
            await strategy.login(profile, headless=False)

        verify_mock.assert_awaited_once_with(profile, source="chrome", require_email=True)
        assert (profile / ".gflow_browser_strategy").read_text(encoding="utf-8") == "chrome"
        assert (profile / ".gflow_account").read_text(encoding="utf-8") == "race@example.com"
