from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import subprocess
import sys
from typing import TYPE_CHECKING

import structlog
from rich.console import Console

from gflow_cli.browser_manager import (
    is_playwright_chrome_channel_available,
    profile_in_use_error,
)
from gflow_cli.config import Settings, get_settings
from gflow_cli.errors import (
    AuthBrowserRejectedError,
    AuthLoginTimeoutError,
    AuthMissingError,
    IdentityRecheckPendingError,
    ProfileLockedError,
    SecurityError,
)
from gflow_cli.profile_lease import ProfileLease

from .base import AuthStrategy
from .cookies import read_cookie_records_readonly
from .internal_chromium import (
    UNVERIFIED_HINT,
    UNVERIFIED_MESSAGE,
    login_launch_kwargs,
    login_window_geometry_args,
    poll_session_until_authenticated,
)
from .verification import (
    FlowSessionOutcome,
    has_migrated_app_session,
    record_account,
    verify_flow_profile,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

logger = structlog.get_logger(__name__)
_console = Console()

GEMINI_URL = "https://flow.google.com/"
CLEAN_CHROME_POLL_INTERVAL_S = 2.0
_MACOS_ACTIVATE_DELAY_S = 0.5
_AUTH_FINGERPRINT_COOKIES = frozenset({"SAPISID", "SID", "OSID", "__Secure-OSID", "__Secure-3PSID"})


def _validate_profile_dir(profile_dir: Path, settings: Settings) -> None:
    """Raise SecurityError if profile_dir is outside GFLOW_CLI_HOME."""
    try:
        profile_dir.resolve(strict=False).relative_to(settings.home.resolve())
    except ValueError:
        msg = (
            f"Profile directory {profile_dir} is outside of GFLOW_CLI_HOME "
            f"({settings.home}) boundaries."
        )
        raise SecurityError(msg) from None


def _build_chrome_args(
    chrome_exe: str, profile_dir: Path, headless: bool, proxy: str | None = None
) -> list[str]:
    """Build the Chrome command-line argument list for clean/passive login."""
    window_size, window_position = login_window_geometry_args(platform=sys.platform)
    args: list[str] = [
        chrome_exe,
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        window_size,
        window_position,
        "--password-store=basic",
        *(["--use-mock-keychain"] if sys.platform == "darwin" else []),
        "--disable-features=CloudSyncedFolderChecker",
    ]
    if proxy:
        args.append(f"--proxy-server={proxy}")
    if headless:
        args.append("--headless=new")
    args.append(GEMINI_URL)
    return args


def _run_osascript(script: str) -> bool:
    result = subprocess.run(
        ["/usr/bin/osascript", "-"],
        input=script.encode("utf-8"),
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=3.0,
    )
    return result.returncode == 0


def find_profile_browser_pid(profile_dir: Path) -> int | None:
    """Extract the running Chromium PID from the profile's SingletonLock symlink."""
    lock_path = profile_dir / "SingletonLock"
    try:
        target = os.readlink(lock_path)
    except OSError:
        return None
    _, sep, suffix = target.rpartition("-")
    if not sep or not suffix.isdigit():
        return None
    pid = int(suffix)
    return pid if pid > 0 else None


async def activate_macos_window_by_pid(pid: object) -> bool:
    """Bring the macOS browser process with `pid` to the foreground via osascript."""
    if sys.platform != "darwin" or not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    script = (
        'tell application "System Events" to set frontmost of '
        f"(first process whose unix id is {pid}) to true\n"
    )
    try:
        return await asyncio.to_thread(_run_osascript, script)
    except Exception as exc:
        logger.debug("auth_macos_activate_skipped", error=type(exc).__name__)
        return False


async def bring_window_to_front(page: Any, profile_dir: Path) -> bool:
    """Raise a Playwright login window to the foreground, using PID activation on macOS."""
    if callable(getattr(page, "bring_to_front", None)):
        with contextlib.suppress(Exception):
            await page.bring_to_front()
    if sys.platform != "darwin":
        return False
    return await activate_macos_window_by_pid(find_profile_browser_pid(profile_dir))


def _print_login_instructions() -> None:
    """Print the browser sign-in steps to the console."""
    _console.print("\n" + "=" * 60)
    _console.print("[bold cyan]BROWSER SIGN-IN[/bold cyan]")
    _console.print("=" * 60)
    _console.print("1. A Google Chrome window opens at the Flow sign-in page.")
    _console.print("2. Sign in with your Google account.")
    _console.print(
        "3. [bold yellow]Keep going until the Flow editor itself loads[/bold yellow] "
        "— the prompt box and your projects.",
    )
    _console.print(
        "   Signing in to Google is NOT enough; gflow needs a completed Flow app sign-in.",
    )
    _console.print(
        "   If Flow shows its public page instead, press its main button and finish "
        "Google's \"Confirm it's you\" check.",
    )
    _console.print(
        "4. That's it — gflow detects the sign-in and [bold]closes Chrome for you[/bold], "
        "then verifies the session.",
    )
    _console.print(
        "   Closing the window yourself still works; gflow verifies what's on disk either way.",
    )
    _console.print("-" * 60)
    _console.print("Launching Chrome...")


def _login_timeout_error(timeout_seconds: int) -> AuthLoginTimeoutError:
    """Build the timeout error raised when sign-in is not detected within the budget."""
    msg = f"Flow sign-in not detected within {timeout_seconds}s; Chrome was stopped."
    return AuthLoginTimeoutError(
        msg,
        remediation_hint=(
            "Run `gflow auth login` again and complete sign-in before the time limit. "
            f"Set GFLOW_CLI_AUTH_LOGIN_TIMEOUT to raise the limit "
            f"(current: {timeout_seconds}s)."
        ),
    )


async def _warn_if_webdriver_exposed(page: Any, strategy_name: str) -> None:
    """Log loudly if this Chrome still advertises automation despite the stealth flags."""
    try:
        exposed = bool(await page.evaluate("() => navigator.webdriver"))
    except Exception as exc:
        logger.warning(
            "auth_login_webdriver_probe_failed",
            strategy=strategy_name,
            error=type(exc).__name__,
        )
        return
    if exposed:
        logger.warning("auth_login_webdriver_exposed", strategy=strategy_name)
        _console.print(
            "[yellow]Warning: this Chrome still reports navigator.webdriver — "
            "Google may reject the sign-in.[/yellow]",
        )


async def _terminate_and_reap(proc: asyncio.subprocess.Process) -> None:
    """Terminate the child, then kill and reap it if it does not exit promptly."""
    if isinstance(proc.returncode, int) and not isinstance(proc.returncode, bool):
        return
    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except (TimeoutError, asyncio.CancelledError):
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        with contextlib.suppress(BaseException):
            await proc.wait()


async def _await_chrome_close(proc: asyncio.subprocess.Process, timeout_seconds: int) -> None:
    """Wait for Chrome to exit; terminate and reap it on timeout or cancellation."""
    try:
        await asyncio.wait_for(proc.wait(), timeout=float(timeout_seconds))
    except asyncio.CancelledError:
        await _terminate_and_reap(proc)
        raise
    except TimeoutError:
        await _terminate_and_reap(proc)
        raise _login_timeout_error(timeout_seconds) from None


def _auth_cookie_fingerprint(profile_dir: Path) -> tuple[bool, str | None]:
    try:
        records = read_cookie_records_readonly(profile_dir)
    except Exception:
        return False, None
    has_migrated = has_migrated_app_session(records)
    auth_rows = sorted(
        (c["name"], c["domain"], c["value"])
        for c in records
        if c.get("name") in _AUTH_FINGERPRINT_COOKIES
    )
    if not auth_rows:
        return has_migrated, None
    digest = hashlib.sha256()
    for name, domain, value in auth_rows:
        digest.update(f"{name}\x00{domain}\x00{value}\n".encode())
    return has_migrated, digest.hexdigest()


async def _probe_clean_chrome_wire(profile_dir: Path) -> bool:
    from gflow_cli.api import flow_wire

    flow_wire.session_recovered(profile_dir)
    try:
        await flow_wire.read_credits(profile_dir)
    except Exception:
        return False
    return True


async def _poll_clean_chrome_once(profile_dir: Path, initial_fp: str | None) -> bool:
    has_migrated, current_fp = await asyncio.to_thread(_auth_cookie_fingerprint, profile_dir)
    if not has_migrated or current_fp is None or current_fp == initial_fp:
        return False
    return await _probe_clean_chrome_wire(profile_dir)


async def _cancel_wait_task(wait_task: asyncio.Task[int]) -> None:
    if not wait_task.done():
        wait_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await wait_task


async def _await_clean_chrome_login(
    proc: asyncio.subprocess.Process,
    profile_dir: Path,
    timeout_seconds: int,
    *,
    headless: bool,
    initial_fp: str | None,
) -> bool:
    """Wait for clean Chrome to finish login via 2s cookie+wire polling or manual close."""
    if headless or timeout_seconds <= 0:
        await _await_chrome_close(proc, timeout_seconds)
        return False

    loop = asyncio.get_running_loop()
    deadline = loop.time() + float(timeout_seconds)
    wait_task: asyncio.Task[int] = asyncio.create_task(proc.wait())
    activated = False
    try:
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError
            interval = (
                _MACOS_ACTIVATE_DELAY_S
                if (not activated and sys.platform == "darwin")
                else CLEAN_CHROME_POLL_INTERVAL_S
            )
            try:
                await asyncio.wait_for(asyncio.shield(wait_task), timeout=min(interval, remaining))
                return False
            except TimeoutError:
                pass
            if not activated:
                activated = True
                await activate_macos_window_by_pid(getattr(proc, "pid", None))
            if await _poll_clean_chrome_once(profile_dir, initial_fp):
                logger.info("auth_clean_chrome_session_detected", strategy="chrome")
                _console.print(
                    "\n[bold green]Signed in (verified on Flow).[/bold green] Closing Chrome..."
                )
                await asyncio.sleep(1)
                await _cancel_wait_task(wait_task)
                await _terminate_and_reap(proc)
                return True
    except asyncio.CancelledError:
        await _cancel_wait_task(wait_task)
        await _terminate_and_reap(proc)
        raise
    except TimeoutError:
        await _cancel_wait_task(wait_task)
        await _terminate_and_reap(proc)
        raise _login_timeout_error(timeout_seconds) from None
    finally:
        await _cancel_wait_task(wait_task)


def find_chrome_executable() -> str | None:
    """Find the system Google Chrome executable path."""
    if sys.platform == "win32":
        paths = [
            os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
            os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
            os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
        ]
    elif sys.platform == "darwin":
        paths = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    else:
        paths = [
            "/usr/bin/google-chrome",
            "/usr/bin/chrome",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
        ]

    for p in paths:
        if os.path.exists(p):
            return p
    return None


class RealChromeStrategy(AuthStrategy):
    """Login strategy that drives the system's real Google Chrome."""

    name = "chrome"

    def __init__(self, *, timeout_seconds: int = 600, clean_chrome: bool = False) -> None:
        self._timeout_seconds = timeout_seconds
        self._clean_chrome = clean_chrome

    async def login(self, profile_dir: Path, headless: bool) -> None:
        """Sign in to Flow in real Chrome, then verify what landed on disk."""
        settings = get_settings()
        _validate_profile_dir(profile_dir, settings)
        profile_dir.mkdir(parents=True, exist_ok=True)

        logger.info("auth_login_started", profile_dir=str(profile_dir), strategy=self.name)
        if not headless:
            _print_login_instructions()

        fallback_reason, observed_email = await self._run_primary_or_select_fallback(
            profile_dir, headless
        )
        if fallback_reason == "handled_after_timeout":
            return
        if fallback_reason is not None:
            logger.info(
                "auth_login_subprocess_fallback",
                strategy=self.name,
                reason=fallback_reason,
            )
            await self._login_subprocess(profile_dir, headless)
            observed_email = None

        await self._verify_and_record(profile_dir, observed_email=observed_email)

    async def _run_primary_or_select_fallback(
        self,
        profile_dir: Path,
        headless: bool,
    ) -> tuple[str | None, str | None]:
        if self._clean_chrome:
            return "clean_chrome", None
        if headless or not is_playwright_chrome_channel_available():
            return ("headless" if headless else "channel_unavailable"), None
        try:
            return await self._login_owned_browser(profile_dir, headless)
        except IdentityRecheckPendingError:
            raise
        except AuthLoginTimeoutError as timeout:
            logger.info("auth_login_timeout_checking_disk", strategy=self.name)
            try:
                await self._verify_and_record(profile_dir)
            except AuthMissingError:
                raise timeout from None
            return "handled_after_timeout", None

    async def _login_owned_browser(
        self,
        profile_dir: Path,
        headless: bool,
    ) -> tuple[str | None, str | None]:
        """Drive the sign-in in a Chrome gflow owns, and close it when done."""
        from gflow_cli.api._engine import CONTEXT_TEARDOWN_TIMEOUT_S, close_context_bounded
        from gflow_cli.api._engine import run_teardown_step as _teardown_step

        from .strategies import async_playwright

        async with ProfileLease(profile_dir), async_playwright() as pw:
            try:
                ctx = await pw.chromium.launch_persistent_context(
                    **login_launch_kwargs(
                        profile_dir,
                        headless,
                        channel="chrome",
                        proxy=get_settings().browser_proxy,
                    ),
                )
            except Exception as exc:
                if (in_use := profile_in_use_error(exc, profile_dir)) is not None:
                    raise in_use from exc
                logger.warning(
                    "auth_login_launch_failed",
                    strategy=self.name,
                    error=type(exc).__name__,
                )
                return "launch_failed", None

            rejected = False
            observed_email: str | None = None
            try:
                observed_email = await self._await_flow_session(ctx, profile_dir)
            except AuthBrowserRejectedError:
                rejected = True
            finally:
                cancelled = await _teardown_step(
                    close_context_bounded(ctx, owner="auth_login"),
                    timeout=CONTEXT_TEARDOWN_TIMEOUT_S,
                    owner="auth_login",
                    step="context_close",
                )
            if cancelled is not None:
                raise cancelled
        return ("browser_rejected" if rejected else None), observed_email

    async def _await_flow_session(self, ctx: Any, profile_dir: Path) -> str | None:
        """Wait for the Flow app sign-in on an owned context."""
        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
        await page.goto(GEMINI_URL, wait_until="domcontentloaded", timeout=60_000)
        await bring_window_to_front(page, profile_dir)
        await _warn_if_webdriver_exposed(page, self.name)

        started = asyncio.get_running_loop().time()
        try:
            session = await poll_session_until_authenticated(
                ctx,
                page,
                self._timeout_seconds,
                self.name,
                raise_on_close=False,
            )
        except IdentityRecheckPendingError:
            raise
        except AuthLoginTimeoutError:
            raise _login_timeout_error(self._timeout_seconds) from None
        if session is None:
            return None
        logger.info(
            "auth_login_session_detected",
            strategy=self.name,
            outcome=session.outcome.value,
            elapsed_s=round(asyncio.get_running_loop().time() - started, 1),
        )
        _console.print("\n[bold green]Signed in.[/bold green] Closing Chrome...")
        await asyncio.sleep(1)
        return session.user_email

    async def _login_subprocess(self, profile_dir: Path, headless: bool) -> None:
        """Spawn clean Chrome without debugging flags and poll disk+wire until signed in."""
        chrome_exe = find_chrome_executable()
        if not chrome_exe:
            msg = (
                "Google Chrome not found on system. "
                "Please install Chrome or use '--browser internal'."
            )
            raise RuntimeError(msg)

        chrome_args = _build_chrome_args(
            chrome_exe, profile_dir, headless, get_settings().browser_proxy
        )
        _, initial_fp = await asyncio.to_thread(_auth_cookie_fingerprint, profile_dir)

        async with ProfileLease(profile_dir):
            proc = await asyncio.create_subprocess_exec(
                *chrome_args,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            auto_detected = await _await_clean_chrome_login(
                proc,
                profile_dir,
                self._timeout_seconds,
                headless=headless,
                initial_fp=initial_fp,
            )
        if not auto_detected:
            _console.print("\n[bold green]Browser closed.[/bold green] Verifying Flow session...")

    async def _verify_and_record(
        self,
        profile_dir: Path,
        *,
        observed_email: str | None = None,
    ) -> None:
        """Prove the on-disk profile carries a usable Flow session, and record it."""
        marker = profile_dir / ".gflow_browser_strategy"
        marker_preexisted = marker.exists()
        marker.write_text("chrome", encoding="utf-8")
        verified = False
        unchecked = False
        outcome: str | None = None
        try:
            status = await verify_flow_profile(
                profile_dir,
                source=self.name,
                require_email=observed_email is None,
            )
            verified = status.authenticated
            outcome = status.outcome.value
            unchecked = status.outcome is FlowSessionOutcome.PROFILE_UNAVAILABLE
        except ProfileLockedError:
            unchecked = True
            raise
        finally:
            if not verified and not marker_preexisted and not unchecked:
                marker.unlink(missing_ok=True)
                logger.warning(
                    "auth_chrome_marker_rolled_back",
                    strategy=self.name,
                    outcome=outcome,
                )
        if status.authenticated:
            email = status.user_email or observed_email
            logger.info(
                "auth_flow_session_verified",
                strategy=self.name,
                source=status.source,
                user_email=email,
                probe="on_disk",
            )
            record_account(profile_dir, email)
            who = f" ({email})" if email else ""
            _console.print(f"[green][OK] Flow session verified{who}.[/green]")
        else:
            logger.warning(
                "auth_flow_session_unverified",
                strategy=self.name,
                outcome=status.outcome.value,
            )
            raise AuthMissingError(
                UNVERIFIED_MESSAGE[status.outcome],
                remediation_hint=UNVERIFIED_HINT[status.outcome],
            )
