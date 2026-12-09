from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING, Any

import structlog
from playwright.async_api import Error as PlaywrightError
from rich.console import Console

from gflow_cli.browser_manager import (
    browser_proxy_kwargs,
    disable_features_args,
    profile_in_use_error,
)
from gflow_cli.config import BrowserEngine, get_settings
from gflow_cli.errors import (
    AuthBrowserRejectedError,
    AuthLoginTimeoutError,
    AuthMissingError,
    IdentityRecheckPendingError,
    SecurityError,
)
from gflow_cli.profile_lease import ProfileLease

from .base import AuthStrategy
from .verification import (
    SESSION_API_URL,
    FlowSessionOutcome,
    FlowSessionStatus,
    evaluate_session_response,
    find_emails,
    record_account,
    verify_flow_profile,
)

if TYPE_CHECKING:
    from pathlib import Path

logger = structlog.get_logger(__name__)
_console = Console()

GEMINI_URL = "https://flow.google.com/"
GOOGLE_REJECTED_BROWSER_ROUTE = "accounts.google.com/v3/signin/rejected"
POLL_INTERVAL_SECONDS = 3

LANDING_SETTLE_SECONDS = 3.0
_LANDING_SETTLE_STEP_SECONDS = 0.25

_WIZ_SNLM0E_SCRIPT = (
    "() => (window.WIZ_global_data && typeof window.WIZ_global_data.SNlM0e === 'string') "
    "? window.WIZ_global_data.SNlM0e : null"
)

UNVERIFIED_MESSAGE: dict[FlowSessionOutcome, str] = {
    FlowSessionOutcome.GOOGLE_SESSION_ONLY: (
        "Signed in to your Google account, but the Flow app sign-in wasn't completed."
    ),
    FlowSessionOutcome.IDENTITY_RECHECK_PENDING: (
        "Google requires an identity re-check before Flow will load this workspace."
    ),
    FlowSessionOutcome.NO_SESSION: "No sign-in detected.",
    FlowSessionOutcome.VERIFICATION_ERROR: (
        "Could not verify the Flow session — this is often a network problem."
    ),
    FlowSessionOutcome.PROFILE_MARKER_MISSING: (
        "This profile is missing its Chrome-strategy marker, so its cookies cannot be read."
    ),
    FlowSessionOutcome.COOKIE_STORE_UNREADABLE: (
        "This profile's cookie store is corrupt or unreadable."
    ),
    FlowSessionOutcome.PROFILE_UNAVAILABLE: (
        "The headless Chrome read of this profile's cookies could not run, so the "
        "session could not be checked. The cause is on this machine, not the network."
    ),
}
UNVERIFIED_HINT: dict[FlowSessionOutcome, str] = {
    FlowSessionOutcome.GOOGLE_SESSION_ONLY: (
        "Re-run `gflow auth login` and continue until the Flow editor "
        "(the prompt box / your projects) loads."
    ),
    FlowSessionOutcome.IDENTITY_RECHECK_PENDING: (
        "Re-run `gflow auth login`, click Flow's main button on the public page, and "
        "complete Google's \"Confirm it's you\" prompt until the Flow editor loads."
    ),
    FlowSessionOutcome.NO_SESSION: (
        "Re-run `gflow auth login`, sign in to Google, and continue until the Flow editor loads."
    ),
    FlowSessionOutcome.VERIFICATION_ERROR: "Check your connection and re-run `gflow auth login`.",
    FlowSessionOutcome.PROFILE_MARKER_MISSING: (
        "Re-run `gflow auth login --browser chrome` to rewrite the profile marker."
    ),
    FlowSessionOutcome.COOKIE_STORE_UNREADABLE: (
        "Close any Chrome window using this profile, then re-run `gflow auth login`. "
        "If it repeats, delete the profile's `Default/Network/Cookies` file (this signs "
        "the profile out) and log in again."
    ),
    FlowSessionOutcome.PROFILE_UNAVAILABLE: (
        "The warning above names the error class. Close any Chrome window using this "
        "profile, then retry with `gflow auth status`; the sign-in itself was kept."
    ),
}


def login_window_geometry_args(*, platform: str | None = None) -> tuple[str, str]:
    """Return interactive browser window size and position flags for the current OS."""
    target = sys.platform if platform is None else platform
    if target == "darwin":
        return ("--window-size=1280,860", "--window-position=80,80")
    return ("--window-size=1920,1080", "--window-position=0,0")


def login_launch_kwargs(
    profile_dir: Path,
    headless: bool,
    *,
    channel: str | None = None,
    proxy: str | None = None,
) -> dict[str, Any]:
    """Launch kwargs for a browser a human signs into — shared by both strategies."""
    window_size, window_position = login_window_geometry_args()
    return {
        "user_data_dir": str(profile_dir),
        "channel": channel,
        "headless": headless,
        "no_viewport": True,
        "chromium_sandbox": True,
        "ignore_default_args": ["--enable-automation"],
        "args": [
            "--disable-blink-features=AutomationControlled",
            window_size,
            window_position,
            "--password-store=basic",
            *disable_features_args(BrowserEngine.PLAYWRIGHT),
        ],
        **browser_proxy_kwargs(proxy),
    }


def _notify_recheck_pending(already_pending: bool, strategy_name: str) -> bool:
    if not already_pending:
        logger.warning("auth_login_identity_recheck_pending", strategy=strategy_name)
        _console.print(
            "\n[bold yellow]Google wants to confirm it's you.[/bold yellow] "
            "Flow sent this account to its public page. Press the page's main "
            "button and finish Google's check (it asks for your password). "
            "Keep the window open: gflow closes it once the Flow app loads.",
        )
    return True


async def _locator_visible(page: Any, selector: str) -> bool:
    if not callable(getattr(page, "locator", None)):
        return False
    try:
        loc: Any = page.locator(selector)
        first: Any = getattr(loc, "first", loc)
        return bool(await first.is_visible())
    except Exception:
        return False


async def _workspace_dom_ready(page: Any) -> bool:
    from gflow_cli.api.transports._common import UNAVAILABLE_SCREEN
    from gflow_cli.api.transports._mc_common import NEW_PROJECT_BUTTON, READY_ANCHOR

    if await _locator_visible(page, UNAVAILABLE_SCREEN):
        return False
    for selector in (NEW_PROJECT_BUTTON, READY_ANCHOR):
        if await _locator_visible(page, selector):
            return True
    return False


async def _read_wiz_snlm0e(page: Any) -> str | None:
    if not callable(getattr(page, "evaluate", None)):
        return None
    try:
        value: object = await page.evaluate(_WIZ_SNLM0E_SCRIPT)
    except Exception:
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


async def _extract_page_email(page: Any) -> str | None:
    if not callable(getattr(page, "locator", None)):
        return None
    try:
        account: Any = page.locator('a[href*="SignOutOptions"]').first
        if not await account.count():
            return None
        label: object = await account.get_attribute("aria-label")
    except Exception:
        return None
    found = find_emails(label if isinstance(label, str) else "")
    return found[0] if len(set(found)) == 1 else None


async def _probe_migrated_three_lock(
    page: Any,
    strategy_name: str,
) -> tuple[FlowSessionStatus | None, bool]:
    """Positive three-lock gate for `flow.google.com` login completion."""
    from gflow_cli.api.transports._common import flow_host_kind, flow_landing_kind

    url = getattr(page, "url", "")
    if flow_landing_kind(url) == "public":
        return None, True
    if flow_host_kind(url) != "migrated" or flow_landing_kind(url) is not None:
        return None, False
    if not await _workspace_dom_ready(page):
        return None, False
    if await _read_wiz_snlm0e(page) is None:
        return None, False
    if await _landed_on_public_page(page):
        return None, True
    email = await _extract_page_email(page)
    logger.info(
        "auth_flow_session_verified",
        strategy=strategy_name,
        source=strategy_name,
        user_email=email,
        probe="in_context_three_lock",
    )
    return (
        FlowSessionStatus(
            outcome=FlowSessionOutcome.AUTHENTICATED,
            user_email=email,
            source=strategy_name,
        ),
        False,
    )


async def _probe_labs_session(
    ctx: Any,
    page: Any,
    strategy_name: str,
) -> tuple[FlowSessionStatus | None, bool]:
    cookies = await ctx.cookies()
    google_session = any(c.get("name") == "SAPISID" for c in cookies)
    resp = await page.request.get(SESSION_API_URL, timeout=15_000)
    status = evaluate_session_response(
        resp.status,
        await resp.text(),
        google_session=google_session,
        source=strategy_name,
    )
    if status.outcome is not FlowSessionOutcome.AUTHENTICATED:
        return None, False
    if await _landed_on_public_page(page):
        return None, True
    logger.info(
        "auth_flow_session_verified",
        strategy=strategy_name,
        source=status.source,
        user_email=status.user_email,
        probe="in_context",
    )
    return status, False


async def _probe_current_page(
    ctx: Any,
    page: Any,
    strategy_name: str,
) -> tuple[FlowSessionStatus | None, bool]:
    from gflow_cli.api.transports._common import flow_host_kind

    if flow_host_kind(getattr(page, "url", "")) == "migrated":
        return await _probe_migrated_three_lock(page, strategy_name)
    return await _probe_labs_session(ctx, page, strategy_name)


def _handle_poll_exit(
    *,
    recheck_pending: bool,
    raise_on_close: bool,
    strategy_name: str,
) -> None:
    if recheck_pending:
        logger.warning("auth_login_closed_during_identity_recheck", strategy=strategy_name)
        msg = "Chrome was closed while Google still wanted this account to confirm it's you."
        raise IdentityRecheckPendingError(msg)
    if not raise_on_close:
        logger.info("auth_login_browser_closed_by_user", strategy=strategy_name)
        return
    msg = "Browser closed before the Flow editor sign-in was verified."
    raise AuthLoginTimeoutError(
        msg,
        remediation_hint=(
            "Complete the Flow sign-in — until the editor loads — "
            "before closing the browser. Run `gflow auth login` to retry."
        ),
    )


def _raise_poll_timeout(*, recheck_pending: bool, timeout_seconds: int) -> None:
    if recheck_pending:
        msg = f"Google's identity check was not completed within {timeout_seconds}s."
        raise IdentityRecheckPendingError(msg)
    msg = f"Flow sign-in not completed within {timeout_seconds}s."
    raise AuthLoginTimeoutError(
        msg,
        remediation_hint=(
            "Run `gflow auth login` again and continue until the Flow "
            "editor loads. Set GFLOW_CLI_AUTH_LOGIN_TIMEOUT higher if "
            f"needed (current: {timeout_seconds}s)."
        ),
    )


async def _poll_single_tick(
    ctx: Any,
    page: Any,
    strategy_name: str,
) -> tuple[str, FlowSessionStatus | None]:
    if page.is_closed():
        return "closed", None
    if _is_google_rejected_browser_page(page):
        raise AuthBrowserRejectedError
    if not _is_safe_to_probe_session(page):
        return "wait", None
    status, saw_recheck = await _probe_current_page(ctx, page, strategy_name)
    if saw_recheck:
        return "recheck", None
    if status is not None:
        return "done", status
    return "wait", None


async def poll_session_until_authenticated(
    ctx: Any,
    page: Any,
    timeout_seconds: int,
    strategy_name: str,
    *,
    raise_on_close: bool = True,
) -> FlowSessionStatus | None:
    """Poll the live login page until positive Flow authentication is confirmed."""
    timeout_at = asyncio.get_running_loop().time() + timeout_seconds
    recheck_pending = False

    while asyncio.get_running_loop().time() < timeout_at:
        try:
            action, status = await _poll_single_tick(ctx, page, strategy_name)
            if action == "closed":
                break
            if action == "done" and status is not None:
                return status
            if action == "recheck":
                recheck_pending = _notify_recheck_pending(recheck_pending, strategy_name)
        except (asyncio.CancelledError, AuthBrowserRejectedError):
            raise
        except PlaywrightError as exc:
            if page.is_closed():
                break
            logger.warning(
                "auth_flow_session_poll_error",
                strategy=strategy_name,
                error=type(exc).__name__,
            )
        except Exception as exc:
            logger.warning(
                "auth_flow_session_poll_error",
                strategy=strategy_name,
                error=type(exc).__name__,
            )
            break

        await asyncio.sleep(POLL_INTERVAL_SECONDS)
    else:
        _raise_poll_timeout(recheck_pending=recheck_pending, timeout_seconds=timeout_seconds)

    _handle_poll_exit(
        recheck_pending=recheck_pending,
        raise_on_close=raise_on_close,
        strategy_name=strategy_name,
    )
    return None


async def _landed_on_public_page(page: Any) -> bool:
    """Return True when Flow routes this migrated page to its public `/about` page."""
    from gflow_cli.api.transports._common import flow_host_kind, flow_landing_kind

    if flow_host_kind(page.url) != "migrated":
        return False
    for _ in range(int(LANDING_SETTLE_SECONDS / _LANDING_SETTLE_STEP_SECONDS)):
        if flow_landing_kind(page.url) == "public":
            return True
        await asyncio.sleep(_LANDING_SETTLE_STEP_SECONDS)
    return flow_landing_kind(page.url) == "public"


def _is_google_rejected_browser_page(page: object) -> bool:
    """Return True when Google has already routed login to its rejection page."""
    url = getattr(page, "url", "")
    return isinstance(url, str) and GOOGLE_REJECTED_BROWSER_ROUTE in url


def _is_safe_to_probe_session(page: object) -> bool:
    """Return True when the session can be inspected without disturbing an OAuth flow."""
    from gflow_cli.api.transports._common import flow_host_kind, flow_landing_kind

    url = getattr(page, "url", "")
    if flow_host_kind(url) is None:
        return False
    return flow_landing_kind(url) != "signin"


class InternalChromiumStrategy(AuthStrategy):
    """Legacy login strategy using bundled Playwright Chromium."""

    name = "internal"

    def __init__(self, *, timeout_seconds: int = 600) -> None:
        self._timeout_seconds = timeout_seconds

    async def login(self, profile_dir: Path, headless: bool) -> None:
        """Execute the login flow using internal Chromium."""
        settings = get_settings()
        try:
            profile_dir.resolve(strict=False).relative_to(settings.home.resolve())
        except ValueError:
            msg = (
                f"Profile directory {profile_dir} is outside of GFLOW_CLI_HOME "
                f"({settings.home}) boundaries."
            )
            raise SecurityError(msg) from None

        from .strategies import async_playwright

        profile_dir.mkdir(parents=True, exist_ok=True)
        logger.info("auth_login_started", profile_dir=str(profile_dir), strategy=self.name)

        async with ProfileLease(profile_dir), async_playwright() as pw:
            try:
                ctx = await pw.chromium.launch_persistent_context(
                    **login_launch_kwargs(profile_dir, headless, proxy=settings.browser_proxy),
                )
            except Exception as exc:
                if (in_use := profile_in_use_error(exc, profile_dir)) is not None:
                    raise in_use from exc
                raise
            try:
                page = ctx.pages[0] if ctx.pages else await ctx.new_page()
                await page.goto(GEMINI_URL, wait_until="domcontentloaded", timeout=60_000)

                if not headless:
                    from .real_chrome import bring_window_to_front

                    await bring_window_to_front(page, profile_dir)
                    _console.print(
                        "\n  Sign into your Google account in the open window.\n"
                        "  Once you reach the Flow editor, gflow will automatically detect "
                        "success and exit.\n",
                    )

                session = await poll_session_until_authenticated(
                    ctx,
                    page,
                    self._timeout_seconds,
                    self.name,
                    raise_on_close=False,
                )
                await asyncio.sleep(1)

            finally:
                await ctx.close()

        observed_email = session.user_email if session is not None else None
        status = await verify_flow_profile(
            profile_dir,
            source=self.name,
            require_email=observed_email is None,
        )
        if not status.authenticated:
            logger.warning(
                "auth_flow_session_unverified",
                strategy=self.name,
                outcome=status.outcome.value,
            )
            raise AuthMissingError(
                UNVERIFIED_MESSAGE[status.outcome],
                remediation_hint=UNVERIFIED_HINT[status.outcome],
            )
        record_account(profile_dir, status.user_email or observed_email)
