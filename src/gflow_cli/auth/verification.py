"""Flow app-session verification — two-tier wire + workspace state machine."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, cast

import structlog
from playwright.async_api import Error as PlaywrightError

from gflow_cli.config import BrowserEngine, get_settings
from gflow_cli.errors import ProfileLockedError, SecurityError
from gflow_cli.profile_lease import ProfileLease

from .cookies import get_chrome_cookie_snapshot, read_cookie_records_readonly

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from playwright.async_api import BrowserContext

_FLOW_HOST = "flow.google.com"
logger = structlog.get_logger(__name__)

SESSION_API_URL = "https://labs.google/fx/api/auth/session"
LABS_GONE_STATUS = 410

_REQUEST_TIMEOUT_MS = 15_000
_MAX_ATTEMPTS = 3
_RETRYABLE_STATUSES = frozenset({429, 503, 504})
_SESSION_HEADERS = {
    "accept": "*/*",
    "cache-control": "no-cache",
    "pragma": "no-cache",
    "referer": "https://labs.google/fx/tools/flow",
}


class FlowSessionOutcome(StrEnum):
    """Mutually-exclusive results of probing a profile for a Flow session."""

    AUTHENTICATED = "authenticated"
    GOOGLE_SESSION_ONLY = "google_session_only"
    IDENTITY_RECHECK_PENDING = "identity_recheck_pending"
    NO_SESSION = "no_session"
    VERIFICATION_ERROR = "verification_error"
    PROFILE_MARKER_MISSING = "profile_marker_missing"
    COOKIE_STORE_UNREADABLE = "cookie_store_unreadable"
    PROFILE_UNAVAILABLE = "profile_unavailable"


_DETAIL_BY_OUTCOME: dict[FlowSessionOutcome, str] = {
    FlowSessionOutcome.AUTHENTICATED: "Flow app session verified.",
    FlowSessionOutcome.GOOGLE_SESSION_ONLY: "Signed in to Google, but not to the Flow app.",
    FlowSessionOutcome.IDENTITY_RECHECK_PENDING: (
        "Flow redirected this account to its public page; Google requires an identity re-check."
    ),
    FlowSessionOutcome.NO_SESSION: "No sign-in detected.",
    FlowSessionOutcome.VERIFICATION_ERROR: "Could not verify the Flow session.",
    FlowSessionOutcome.PROFILE_MARKER_MISSING: (
        "This profile is missing its Chrome-strategy marker."
    ),
    FlowSessionOutcome.COOKIE_STORE_UNREADABLE: (
        "This profile's cookie store is corrupt or unreadable."
    ),
    FlowSessionOutcome.PROFILE_UNAVAILABLE: (
        "The headless Chrome read of this profile's session could not run."
    ),
}


@dataclass(frozen=True)
class FlowSessionStatus:
    """The verdict of a Flow-session probe."""

    outcome: FlowSessionOutcome
    user_email: str | None
    source: str
    cause: str | None = None

    @property
    def detail(self) -> str:
        base = _DETAIL_BY_OUTCOME[self.outcome]
        return f"{base[:-1]} ({self.cause})." if self.cause else base

    @property
    def authenticated(self) -> bool:
        return self.outcome is FlowSessionOutcome.AUTHENTICATED


def _validate_profile_in_home(profile_dir: Path) -> None:
    """Raise SecurityError when a profile escapes GFLOW_CLI_HOME."""
    home = get_settings().home.resolve()
    try:
        profile_dir.resolve(strict=True).relative_to(home)
    except (ValueError, OSError):
        msg = f"Profile directory {profile_dir} is outside of GFLOW_CLI_HOME ({home})."
        raise SecurityError(msg) from None


def evaluate_session_response(
    status_code: int,
    body: str,
    *,
    google_session: bool,
    source: str,
) -> FlowSessionStatus:
    """Map a raw /api/auth/session response to a FlowSessionStatus."""

    def _result(outcome: FlowSessionOutcome, email: str | None = None) -> FlowSessionStatus:
        return FlowSessionStatus(outcome=outcome, user_email=email, source=source)

    if status_code == LABS_GONE_STATUS:
        status_code, body = 200, "{}"

    if status_code != 200:
        return _result(FlowSessionOutcome.VERIFICATION_ERROR)

    try:
        parsed: Any = json.loads(body)
    except ValueError:
        return _result(FlowSessionOutcome.VERIFICATION_ERROR)

    if not isinstance(parsed, dict):
        return _result(FlowSessionOutcome.VERIFICATION_ERROR)

    parsed_dict = cast("dict[str, Any]", parsed)
    user = parsed_dict.get("user")
    if user is None or user == {}:
        if google_session:
            return _result(FlowSessionOutcome.GOOGLE_SESSION_ONLY)
        return _result(FlowSessionOutcome.NO_SESSION)

    if not isinstance(user, dict):
        return _result(FlowSessionOutcome.VERIFICATION_ERROR)

    user_dict = cast("dict[str, Any]", user)
    email = user_dict.get("email")
    if isinstance(email, str) and email:
        return _result(FlowSessionOutcome.AUTHENTICATED, email)

    return _result(FlowSessionOutcome.VERIFICATION_ERROR)


async def _fetch_session(ctx: BrowserContext) -> tuple[int, str]:
    """Fetch /api/auth/session via Playwright context, retrying transient failures."""
    last_exc: Exception | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            resp = await ctx.request.get(SESSION_API_URL, timeout=_REQUEST_TIMEOUT_MS)
            body = await resp.text()
        except Exception as exc:
            last_exc = exc
            if attempt == _MAX_ATTEMPTS:
                raise
        else:
            if resp.status not in _RETRYABLE_STATUSES or attempt == _MAX_ATTEMPTS:
                return resp.status, body
        await asyncio.sleep(float(min(2 ** (attempt - 1), 8)))
    raise last_exc or RuntimeError("session probe produced no response")


async def _fetch_session_httpx(client: Any) -> tuple[int, str]:
    """Fetch /api/auth/session via httpx, retrying transient failures."""
    last_exc: Exception | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            resp = await client.get(SESSION_API_URL)
            status_code: int = resp.status_code
            body: str = resp.text
        except Exception as exc:
            last_exc = exc
            if attempt == _MAX_ATTEMPTS:
                raise
        else:
            if status_code not in _RETRYABLE_STATUSES or attempt == _MAX_ATTEMPTS:
                return status_code, body
        await asyncio.sleep(float(min(2 ** (attempt - 1), 8)))
    raise last_exc or RuntimeError("session probe produced no response")


async def fetch_flow_session_httpx(
    profile_dir: Path,
) -> tuple[int, str, bool]:
    """Read a profile's cookies and probe Flow's legacy session endpoint with retries."""
    _validate_profile_in_home(profile_dir)

    import httpx

    cookie_snapshot = await get_chrome_cookie_snapshot(profile_dir)
    async with httpx.AsyncClient(
        cookies=cookie_snapshot.httpx_cookies,
        headers=_SESSION_HEADERS,
        follow_redirects=False,
        timeout=15.0,
    ) as client:
        status_code, body = await _fetch_session_httpx(client)
    return status_code, body, cookie_snapshot.google_session


async def verify_flow_session(
    profile_dir: Path,
    *,
    channel: str | None = "chrome",
    source: str = "chrome",
) -> FlowSessionStatus:
    """Headlessly probe `profile_dir` for a usable Flow app session."""
    _validate_profile_in_home(profile_dir)

    from .strategies import async_playwright

    status_code: int
    body: str
    try:
        from gflow_cli.browser_manager import (
            browser_proxy_kwargs,
            disable_features_args,
            ensure_profile_engine_compatible,
        )

        async with ProfileLease(profile_dir):
            ensure_profile_engine_compatible(profile_dir, channel)
            async with async_playwright() as pw:
                ctx = await pw.chromium.launch_persistent_context(
                    user_data_dir=str(profile_dir),
                    channel=channel,
                    headless=True,
                    args=[
                        "--password-store=basic",
                        *disable_features_args(BrowserEngine.PLAYWRIGHT),
                    ],
                    **browser_proxy_kwargs(get_settings().browser_proxy),
                )
                try:
                    cookies = await ctx.cookies()
                    google_session = any(c.get("name") == "SAPISID" for c in cookies)
                    status_code, body = await _fetch_session(ctx)
                finally:
                    await ctx.close()
    except Exception as exc:
        logger.warning("auth_flow_session_probe_error", source=source, error=type(exc).__name__)
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.VERIFICATION_ERROR,
            user_email=None,
            source=source,
        )

    result = evaluate_session_response(
        status_code,
        body,
        google_session=google_session,
        source=source,
    )
    if result.outcome is FlowSessionOutcome.VERIFICATION_ERROR:
        logger.warning(
            "auth_flow_session_unexpected_response",
            source=source,
            status_code=status_code,
        )
    return result


_MYACCOUNT_ORIGIN = "https://myaccount.google.com"
_DOMAIN_RE = re.compile(r"@[\w.-]+\.[A-Za-z]{2,}")
_LOCAL_PART_PUNCT = "_.+-"
_MAX_LOCAL_PART = 64
_MYACCOUNT_URL = f"{_MYACCOUNT_ORIGIN}/?hl=en"
_MIGRATED_PROBE_TIMEOUT_MS = 10_000


def find_emails(body: str) -> list[str]:
    """Return every email address in `body` in document order in one linear pass."""
    found: list[str] = []
    consumed = 0
    for match in _DOMAIN_RE.finditer(body):
        at = match.start()
        floor = max(consumed, at - _MAX_LOCAL_PART)
        start = at
        while start > floor and (body[start - 1].isalnum() or body[start - 1] in _LOCAL_PART_PUNCT):
            start -= 1
        if start < at:
            found.append(body[start:at] + match.group())
            consumed = match.end()
    return found


def has_migrated_app_session(cookies: Iterable[Mapping[str, Any]]) -> bool:
    """Return True when both Google SSO and flow.google.com app cookies are present."""
    names = {(c.get("name"), c.get("domain", "")) for c in cookies}
    has_sso = any(n == "SAPISID" and "google.com" in d for n, d in names)
    has_flow_osid = any(n in ("__Secure-OSID", "OSID") and _FLOW_HOST in d for n, d in names)
    return has_sso and has_flow_osid


def record_account(profile_dir: Path, email: str | None) -> None:
    """Persist `.gflow_account` after a verified login, or clear a stale file."""
    account_file = profile_dir / ".gflow_account"
    if email:
        account_file.write_text(email, encoding="utf-8")
    else:
        account_file.unlink(missing_ok=True)


def _public_recheck_status(url: object, source: str) -> FlowSessionStatus | None:
    from gflow_cli.api.transports._common import flow_landing_kind

    if flow_landing_kind(url) != "public":
        return None
    logger.info("auth_migrated_identity_recheck_pending", source=source)
    return FlowSessionStatus(
        outcome=FlowSessionOutcome.IDENTITY_RECHECK_PENDING,
        user_email=None,
        source=source,
    )


async def _extract_workspace_email(page: Any) -> str | None:
    account = page.locator('a[href*="SignOutOptions"]').first
    label = await account.get_attribute("aria-label") if await account.count() else ""
    found = find_emails(label or "")
    return found[0] if len(set(found)) == 1 else None


async def _optional_email_label(ctx: BrowserContext) -> str | None:
    """Best-effort live server email enrichment after authentication is confirmed."""
    try:
        resp = await ctx.request.get(_MYACCOUNT_URL, timeout=_MIGRATED_PROBE_TIMEOUT_MS)
        final_url = str(resp.url)
        if not final_url.startswith(_MYACCOUNT_ORIGIN):
            return None
        found = find_emails(await resp.text())
        return Counter(found).most_common(1)[0][0] if found else None
    except Exception:
        return None


def _is_migrated_root_url(url: str) -> bool:
    from urllib.parse import urlsplit

    landed = urlsplit(url)
    return (landed.scheme, landed.netloc, landed.path) == ("https", _FLOW_HOST, "/")


def _is_migrated_app_page(url: str) -> bool:
    from gflow_cli.api.transports._common import flow_host_kind, flow_landing_kind

    return flow_host_kind(url) == "migrated" and flow_landing_kind(url) is None


async def _verify_migrated_workspace(ctx: BrowserContext, source: str) -> FlowSessionStatus | None:
    """Verify Flow's signed-in workspace directly on `https://flow.google.com/`."""
    from gflow_cli.api.transports.migrated_composer import NEW_PROJECT_BUTTON

    page = await ctx.new_page()
    try:
        resp = await page.goto(
            "https://flow.google.com/", wait_until="domcontentloaded", timeout=30_000
        )
        if resp is None or resp.status != 200:
            return None
        if (recheck := _public_recheck_status(page.url, source)) is not None:
            return recheck
        if not _is_migrated_app_page(page.url):
            return None
        await page.locator(NEW_PROJECT_BUTTON).first.wait_for(state="visible", timeout=30_000)
        if (recheck := _public_recheck_status(page.url, source)) is not None:
            return recheck
        if not _is_migrated_root_url(page.url):
            return None
        if not await page.locator(NEW_PROJECT_BUTTON).first.is_visible():
            return None
        email = await _extract_workspace_email(page)
        logger.info("auth_migrated_workspace_verified", source=source)
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.AUTHENTICATED,
            user_email=email,
            source=source,
        )
    except Exception as exc:
        if (recheck := _public_recheck_status(page.url, source)) is not None:
            return recheck
        logger.warning(
            "auth_migrated_workspace_probe_error", source=source, error=type(exc).__name__
        )
        return None


async def _probe_migrated_context(
    ctx: BrowserContext,
    profile_dir: Path,
    source: str,
) -> FlowSessionStatus | None:
    cookies = await ctx.cookies()
    if not has_migrated_app_session(cookies):
        has_google = any(c.get("name") == "SAPISID" for c in cookies)
        if not has_google:
            return FlowSessionStatus(
                outcome=FlowSessionOutcome.NO_SESSION,
                user_email=None,
                source=source,
            )
        return None
    await ctx.add_init_script(
        "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})",
    )
    workspace = await _verify_migrated_workspace(ctx, source)
    if workspace is None or not workspace.authenticated:
        return workspace
    email = workspace.user_email or await _optional_email_label(ctx)
    from gflow_cli.profile_store import write_observed_host

    write_observed_host(profile_dir, _FLOW_HOST)
    return FlowSessionStatus(
        outcome=FlowSessionOutcome.AUTHENTICATED,
        user_email=email,
        source=source,
    )


async def _verify_migrated_host_fallback(
    profile_dir: Path, source: str
) -> FlowSessionStatus | None:
    """Tier-2 single headless browser probe of `flow.google.com/` workspace rendering."""
    from gflow_cli.browser_manager import (
        browser_proxy_kwargs,
        channel_for_profile,
        disable_features_args,
        ensure_profile_engine_compatible,
        profile_in_use_error,
    )

    from .strategies import async_playwright

    try:
        async with ProfileLease(profile_dir):
            channel = channel_for_profile(profile_dir)
            ensure_profile_engine_compatible(profile_dir, channel)
            async with async_playwright() as pw:
                try:
                    ctx = await pw.chromium.launch_persistent_context(
                        user_data_dir=str(profile_dir),
                        channel=channel,
                        headless=True,
                        ignore_default_args=["--enable-automation", "--no-sandbox"],
                        args=[
                            "--password-store=basic",
                            "--disable-blink-features=AutomationControlled",
                            "--disable-dev-shm-usage",
                            *disable_features_args(BrowserEngine.PLAYWRIGHT),
                        ],
                        **browser_proxy_kwargs(get_settings().browser_proxy),
                    )
                except Exception as exc:
                    if (in_use := profile_in_use_error(exc, profile_dir)) is not None:
                        raise in_use from exc
                    raise
                try:
                    return await _probe_migrated_context(ctx, profile_dir, source)
                finally:
                    with contextlib.suppress(PlaywrightError):
                        await ctx.close()
    except ProfileLockedError:
        raise
    except PlaywrightError as exc:
        logger.warning(
            "auth_migrated_fallback_probe_error", source=source, error=type(exc).__name__
        )
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.PROFILE_UNAVAILABLE,
            user_email=None,
            source=source,
            cause=type(exc).__name__,
        )
    except Exception as exc:
        logger.warning(
            "auth_migrated_fallback_probe_error", source=source, error=type(exc).__name__
        )
        return None


def _classify_wire_unavailable(
    profile_dir: Path,
    reason: object,
    source: str,
) -> FlowSessionStatus | None:
    from gflow_cli.api import flow_wire

    try:
        records = read_cookie_records_readonly(profile_dir)
    except (ProfileLockedError, SecurityError):
        raise
    except FileNotFoundError:
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.NO_SESSION,
            user_email=None,
            source=source,
        )
    except sqlite3.DatabaseError as exc:
        logger.warning("auth_cookie_store_unreadable", source=source, error=type(exc).__name__)
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.COOKIE_STORE_UNREADABLE,
            user_email=None,
            source=source,
        )
    except Exception as exc:
        logger.info(
            "auth_wire_cookie_classify_fallback",
            source=source,
            error=type(exc).__name__,
        )
        return None

    has_google = any(c.get("name") == "SAPISID" for c in records)
    has_migrated = has_migrated_app_session(records)
    if not has_google:
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.NO_SESSION,
            user_email=None,
            source=source,
        )
    if reason in flow_wire.AUTH_REASONS and not has_migrated:
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.GOOGLE_SESSION_ONLY,
            user_email=None,
            source=source,
        )
    return None


async def _verify_tier1_wire(profile_dir: Path, source: str) -> FlowSessionStatus | None:
    """Tier-1 authoritative zero-browser probe via `flow_wire.read_credits`."""
    from gflow_cli.api import flow_wire
    from gflow_cli.errors import NetworkError, RateLimitError

    flow_wire.session_recovered(profile_dir)
    try:
        await flow_wire.read_credits(profile_dir)
    except flow_wire.WireReadUnavailable as exc:
        logger.info("auth_wire_verification_fallback", source=source, reason=exc.reason.value)
        return _classify_wire_unavailable(profile_dir, exc.reason, source)
    except (RateLimitError, NetworkError) as exc:
        logger.warning("auth_wire_verification_error", source=source, error=type(exc).__name__)
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.VERIFICATION_ERROR,
            user_email=None,
            source=source,
        )
    except (ProfileLockedError, SecurityError):
        raise
    except Exception as exc:
        logger.warning("auth_wire_verification_unexpected", source=source, error=type(exc).__name__)
        return None

    logger.info("auth_wire_session_verified", source=source)
    return FlowSessionStatus(
        outcome=FlowSessionOutcome.AUTHENTICATED,
        user_email=None,
        source=source,
    )


async def _maybe_migrated_fallback(
    profile_dir: Path, result: FlowSessionStatus, source: str
) -> FlowSessionStatus:
    if result.outcome is not FlowSessionOutcome.GOOGLE_SESSION_ONLY:
        return result
    fallback = await _verify_migrated_host_fallback(profile_dir, source)
    if fallback is None:
        return result
    if fallback.authenticated:
        logger.info(
            "auth_migrated_host_fallback_authenticated",
            source=source,
            detail="flow.google.com workspace verified",
        )
    return fallback


async def _verify_legacy_labs_then_workspace(profile_dir: Path, source: str) -> FlowSessionStatus:
    try:
        status_code, body, google_session = await fetch_flow_session_httpx(profile_dir)
    except SecurityError:
        logger.warning("auth_profile_marker_missing", source=source)
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.PROFILE_MARKER_MISSING,
            user_email=None,
            source=source,
        )
    except sqlite3.DatabaseError as exc:
        logger.warning("auth_cookie_store_unreadable", source=source, error=type(exc).__name__)
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.COOKIE_STORE_UNREADABLE,
            user_email=None,
            source=source,
        )
    except ProfileLockedError:
        raise
    except PlaywrightError as exc:
        logger.warning("auth_profile_unavailable", source=source, error=type(exc).__name__)
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.PROFILE_UNAVAILABLE,
            user_email=None,
            source=source,
            cause=type(exc).__name__,
        )
    except Exception as exc:
        logger.warning("auth_flow_session_probe_error", source=source, error=type(exc).__name__)
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.VERIFICATION_ERROR,
            user_email=None,
            source=source,
        )

    if status_code == LABS_GONE_STATUS:
        logger.info("auth_labs_session_gone", source=source)
    result = evaluate_session_response(
        status_code,
        body,
        google_session=google_session,
        source=source,
    )
    if result.outcome is FlowSessionOutcome.VERIFICATION_ERROR:
        logger.warning(
            "auth_flow_session_unexpected_response",
            source=source,
            status_code=status_code,
        )
    return await _maybe_migrated_fallback(profile_dir, result, source)


async def _enrich_verified_email(
    profile_dir: Path,
    tier1: FlowSessionStatus,
    source: str,
) -> FlowSessionStatus:
    tier2 = await _verify_migrated_host_fallback(profile_dir, source)
    if tier2 is None:
        return tier1
    if tier2.outcome is FlowSessionOutcome.IDENTITY_RECHECK_PENDING or tier2.authenticated:
        return tier2
    return tier1


async def verify_flow_profile(
    profile_dir: Path,
    *,
    source: str = "chrome",
    require_email: bool = False,
) -> FlowSessionStatus:
    """Two-tier verification: Tier-1 zero-browser wire check, Tier-2 workspace check."""
    _validate_profile_in_home(profile_dir)

    settings = get_settings()
    if settings.wire_reads is True:
        tier1 = await _verify_tier1_wire(profile_dir, source)
        if tier1 is not None:
            if require_email and tier1.authenticated and tier1.user_email is None:
                return await _enrich_verified_email(profile_dir, tier1, source)
            return tier1
        tier2 = await _verify_migrated_host_fallback(profile_dir, source)
        if tier2 is not None:
            if tier2.authenticated:
                logger.info(
                    "auth_migrated_host_fallback_authenticated",
                    source=source,
                    detail="flow.google.com workspace verified",
                )
            return tier2
        return FlowSessionStatus(
            outcome=FlowSessionOutcome.GOOGLE_SESSION_ONLY,
            user_email=None,
            source=source,
        )

    return await _verify_legacy_labs_then_workspace(profile_dir, source)
