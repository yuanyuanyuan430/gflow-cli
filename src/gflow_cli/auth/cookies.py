"""Chrome cookie extraction helpers for Flow auth verification."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import hmac
import shutil
import sqlite3
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import structlog

from gflow_cli.browser_manager import (
    browser_proxy_kwargs,
    channel_for_profile,
    disable_features_args,
    profile_in_use_error,
)
from gflow_cli.config import BrowserEngine, get_settings
from gflow_cli.errors import SecurityError
from gflow_cli.paths import get_cookies_path
from gflow_cli.profile_lease import ProfileLease

logger = structlog.get_logger(__name__)

_FLOW_COOKIE_DOMAIN = "labs.google"
_LOCAL_STATE = "Local State"
_FLOW_COOKIE_URL = f"https://{_FLOW_COOKIE_DOMAIN}"
_GOOGLE_SESSION_COOKIE = "SAPISID"
_WIRE_HOST = "flow.google.com"

_MACOS_MOCK_KEYCHAIN_SEED = b"mock_password"
_MACOS_PBKDF2_SALT = b"saltysalt"
_MACOS_PBKDF2_ITERATIONS = 1003
_MACOS_KEY_LENGTH = 16
_MACOS_AES_IV = b" " * 16
_MACOS_V10_PREFIX = b"v10"
_DOMAIN_HASH_VERSION = 24
_DOMAIN_HASH_LEN = 32
_UNIX_TO_NT_EPOCH_OFFSET = 11644473600

_SKIP_DIRECT_READ = sys.platform == "darwin"


@dataclass(frozen=True)
class ChromeCookieSnapshot:
    """Cookies needed for the Flow session probe."""

    httpx_cookies: dict[str, str]
    google_session: bool


@dataclass(frozen=True)
class _DecodedCookie:
    domain: str
    name: str
    value: str
    path: str
    expires_unix: float | None


def _cookie_field(cookie: object, field: str) -> object:
    if isinstance(cookie, Mapping):
        cookie_mapping = cast("Mapping[str, object]", cookie)
        return cookie_mapping.get(field)
    return getattr(cookie, field, None)


def _is_flow_cookie(cookie: Any) -> bool:
    domain = _cookie_field(cookie, "domain")
    if not isinstance(domain, str):
        return False
    normalized = domain.lstrip(".").lower()
    return normalized == _FLOW_COOKIE_DOMAIN or normalized.endswith(f".{_FLOW_COOKIE_DOMAIN}")


def _name_value_cookies(cookies: Iterable[object], *, flow_only: bool) -> dict[str, str]:
    result: dict[str, str] = {}
    for cookie in cookies:
        if flow_only and not _is_flow_cookie(cookie):
            continue
        name = _cookie_field(cookie, "name")
        value = _cookie_field(cookie, "value")
        if isinstance(name, str) and name and value is not None:
            result[name] = str(value)
    return result


def _has_google_session_cookie(cookies: Iterable[object]) -> bool:
    return any(_cookie_field(cookie, "name") == _GOOGLE_SESSION_COOKIE for cookie in cookies)


@functools.lru_cache(maxsize=1)
def _macos_mock_key() -> bytes:
    return hashlib.pbkdf2_hmac(
        "sha1",
        _MACOS_MOCK_KEYCHAIN_SEED,
        _MACOS_PBKDF2_SALT,
        _MACOS_PBKDF2_ITERATIONS,
        dklen=_MACOS_KEY_LENGTH,
    )


def _aes_cbc_unpad(ciphertext: bytes) -> bytes:
    from cryptography.hazmat.primitives import padding
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    cipher = Cipher(algorithms.AES(_macos_mock_key()), modes.CBC(_MACOS_AES_IV))
    decryptor = cipher.decryptor()
    padded = decryptor.update(ciphertext) + decryptor.finalize()
    unpadder = padding.PKCS7(128).unpadder()
    try:
        return unpadder.update(padded) + unpadder.finalize()
    except ValueError as exc:
        raise PermissionError("macOS cookie PKCS7 unpad failed") from exc


def _decode_cookie_plaintext(
    plaintext: bytes,
    host_key: str,
    *,
    require_domain_hash: bool,
) -> str:
    if require_domain_hash:
        expected = hashlib.sha256(host_key.encode("utf-8")).digest()
        if len(plaintext) < _DOMAIN_HASH_LEN or not hmac.compare_digest(
            plaintext[:_DOMAIN_HASH_LEN], expected
        ):
            raise PermissionError("macOS cookie domain hash mismatch")
        plaintext = plaintext[_DOMAIN_HASH_LEN:]
    try:
        decoded = plaintext.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PermissionError("macOS cookie plaintext is not valid UTF-8") from exc
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in decoded):
        raise PermissionError("macOS cookie plaintext contains control characters")
    return decoded


def _decrypt_macos_v10(
    encrypted_value: bytes,
    host_key: str,
    *,
    require_domain_hash: bool,
) -> str:
    if not encrypted_value:
        return ""
    if not encrypted_value.startswith(_MACOS_V10_PREFIX):
        raise PermissionError("unsupported macOS cookie encryption prefix")
    ciphertext = encrypted_value[len(_MACOS_V10_PREFIX) :]
    if not ciphertext or len(ciphertext) % 16 != 0:
        raise PermissionError("invalid macOS cookie ciphertext length")
    plaintext = _aes_cbc_unpad(ciphertext)
    return _decode_cookie_plaintext(
        plaintext,
        host_key,
        require_domain_hash=require_domain_hash,
    )


def _cookie_db_version(conn: sqlite3.Connection) -> int:
    try:
        row = conn.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()
    except sqlite3.OperationalError:
        return 0
    if row is None:
        return 0
    try:
        return int(row[0])
    except (TypeError, ValueError):
        return 0


def _copy_sqlite_store(cookies_file: Path, dest_dir: Path) -> tuple[Path, bool]:
    target = dest_dir / "Cookies"
    shutil.copyfile(cookies_file, target)
    has_wal = False
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{cookies_file}{suffix}")
        if sidecar.is_file():
            with contextlib.suppress(OSError):
                shutil.copyfile(sidecar, dest_dir / f"Cookies{suffix}")
                if suffix == "-wal":
                    has_wal = True
    return target, has_wal


def _connect_temp_store(target: Path, *, has_wal: bool) -> sqlite3.Connection:
    if has_wal:
        return sqlite3.connect(str(target), timeout=2.0)
    uri = f"{target.resolve().as_uri()}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=2.0)


def _query_copied_cookie_store(
    cookies_file: Path,
) -> tuple[int, list[tuple[Any, Any, Any, Any, Any, Any]]]:
    try:
        with open(cookies_file, "rb") as jar:
            header = jar.read(16)
    except OSError as exc:
        raise PermissionError("cookie store could not be opened") from exc
    if not header:
        raise PermissionError("cookie store is empty")
    if header != b"SQLite format 3\x00":
        raise sqlite3.DatabaseError("file is not a database")

    with tempfile.TemporaryDirectory(prefix="gflow-cookies-") as tmp_dir:
        try:
            target, has_wal = _copy_sqlite_store(cookies_file, Path(tmp_dir))
        except OSError as exc:
            raise PermissionError("cookie store could not be copied") from exc
        try:
            conn = _connect_temp_store(target, has_wal=has_wal)
            try:
                verdict = conn.execute("PRAGMA quick_check").fetchone()
                if not verdict or verdict[0] != "ok":
                    raise sqlite3.DatabaseError("cookie store failed its integrity check")
                version = _cookie_db_version(conn)
                rows = conn.execute(
                    "SELECT host_key, name, value, encrypted_value, path, expires_utc FROM cookies"
                ).fetchall()
            finally:
                conn.close()
        except sqlite3.OperationalError as exc:
            raise PermissionError("cookie store busy or incompatible schema") from exc
    return version, rows


def _expires_unix(expires_utc: Any) -> float | None:
    if not isinstance(expires_utc, (int, float)) or expires_utc <= 0:
        return None
    return (float(expires_utc) / 1_000_000.0) - _UNIX_TO_NT_EPOCH_OFFSET


def _as_bytes(raw: object) -> bytes:
    if isinstance(raw, bytes):
        return raw
    if isinstance(raw, bytearray):
        return bytes(raw)
    if isinstance(raw, memoryview):
        return raw.tobytes()
    return b""


def _decode_sqlite_row(
    row: tuple[Any, Any, Any, Any, Any, Any],
    *,
    require_domain_hash: bool,
    now: float,
    predicate: Callable[[str, str, str], bool] | None,
) -> _DecodedCookie | None:
    host_raw, name_raw, value_raw, enc_raw, path_raw, exp_raw = row
    host = str(host_raw or "")
    name = str(name_raw or "")
    path = str(path_raw or "/")
    if not name or (predicate is not None and not predicate(host, name, path)):
        return None
    expires = _expires_unix(exp_raw)
    if expires is not None and expires <= now:
        return None
    if isinstance(value_raw, str) and value_raw:
        decoded_value = value_raw
    else:
        decoded_value = _decrypt_macos_v10(
            _as_bytes(enc_raw),
            host,
            require_domain_hash=require_domain_hash,
        )
    return _DecodedCookie(
        domain=host,
        name=name,
        value=decoded_value,
        path=path,
        expires_unix=expires,
    )


def _read_macos_mock_cookies(
    profile_dir: Path,
    *,
    predicate: Callable[[str, str, str], bool] | None = None,
) -> list[_DecodedCookie]:
    cookies_file = get_cookies_path(profile_dir)
    version, rows = _query_copied_cookie_store(cookies_file)
    require_domain_hash = version >= _DOMAIN_HASH_VERSION
    now = time.time()
    decoded: list[_DecodedCookie] = []
    for row in rows:
        item = _decode_sqlite_row(
            row,
            require_domain_hash=require_domain_hash,
            now=now,
            predicate=predicate,
        )
        if item is not None:
            decoded.append(item)
    return decoded


def _get_macos_mock_keychain_snapshot(profile_dir: Path) -> ChromeCookieSnapshot:
    try:
        decoded = _read_macos_mock_cookies(profile_dir)
    except FileNotFoundError:
        return ChromeCookieSnapshot(httpx_cookies={}, google_session=False)
    return ChromeCookieSnapshot(
        httpx_cookies=_name_value_cookies(decoded, flow_only=True),
        google_session=_has_google_session_cookie(decoded),
    )


def _browser_cookie3() -> Any:
    """Load browser_cookie3 without its shadowcopy WMI/COM dependency."""
    cast("dict[str, object]", sys.modules).setdefault("shadowcopy", None)
    module: Any = import_module("browser_cookie3")
    module.shadowcopy = None
    return module


def _get_chrome_cookies3(profile_dir: Path) -> ChromeCookieSnapshot:
    """Extract cookies directly from the SQLite store via browser_cookie3."""
    browser_cookie3 = _browser_cookie3()

    try:
        cookies_file = get_cookies_path(profile_dir)
    except FileNotFoundError:
        return ChromeCookieSnapshot(httpx_cookies={}, google_session=False)

    key_file = profile_dir.joinpath(_LOCAL_STATE) if sys.platform == "win32" else None

    try:
        cookies = list(
            browser_cookie3.chrome(
                cookie_file=cookies_file,
                key_file=key_file if (key_file and key_file.exists()) else None,
            )
        )
    except browser_cookie3.BrowserCookieError as exc:
        raise PermissionError(f"Failed to decrypt Chrome cookies: {exc}") from exc
    except RuntimeError as exc:
        if "dpapi" in str(exc).lower():
            raise PermissionError(f"Failed to decrypt Chrome cookies (DPAPI): {exc}") from exc
        raise
    except KeyError as exc:
        raise PermissionError(f"Failed to read Chrome keyring key: {exc}") from exc

    return ChromeCookieSnapshot(
        httpx_cookies=_name_value_cookies(cookies, flow_only=True),
        google_session=_has_google_session_cookie(cookies),
    )


async def _get_chrome_cookies_playwright(profile_dir: Path) -> ChromeCookieSnapshot:
    """Slow path: extract cookies through a marker-gated Chrome Playwright context."""
    channel = channel_for_profile(profile_dir)
    if channel != "chrome":
        msg = (
            "Chrome-strategy marker missing for Playwright fallback. "
            "Re-run `gflow auth login --browser chrome` to rewrite the profile marker."
        )
        raise SecurityError(msg)

    from .strategies import async_playwright

    async with ProfileLease(profile_dir), async_playwright() as pw:
        try:
            ctx = await pw.chromium.launch_persistent_context(
                user_data_dir=str(profile_dir),
                channel=channel,
                headless=True,
                args=["--password-store=basic", *disable_features_args(BrowserEngine.PLAYWRIGHT)],
                **browser_proxy_kwargs(get_settings().browser_proxy),
            )
        except Exception as exc:
            if (in_use := profile_in_use_error(exc, profile_dir)) is not None:
                raise in_use from exc
            raise
        try:
            all_cookies = await ctx.cookies()
            flow_cookies = await ctx.cookies([_FLOW_COOKIE_URL])
        finally:
            await ctx.close()

    logger.info(
        "playwright_cookie_read",
        all_cookies=len(all_cookies),
        flow_path_root=len(flow_cookies),
        flow_domain=sum(1 for c in all_cookies if _is_flow_cookie(c)),
    )
    return ChromeCookieSnapshot(
        httpx_cookies=_name_value_cookies(all_cookies, flow_only=True),
        google_session=_has_google_session_cookie(all_cookies),
    )


async def get_chrome_cookie_snapshot(profile_dir: Path) -> ChromeCookieSnapshot:
    """Return the Chrome cookies needed by the Flow session probe."""
    if _SKIP_DIRECT_READ:
        try:
            return await asyncio.to_thread(_get_macos_mock_keychain_snapshot, profile_dir)
        except PermissionError as exc:
            logger.info(
                "cookie_decryption_failed_falling_back_to_playwright",
                profile=str(profile_dir),
                error=type(exc.__cause__ or exc).__name__,
            )
            return await _get_chrome_cookies_playwright(profile_dir=profile_dir)
    try:
        return _get_chrome_cookies3(profile_dir=profile_dir)
    except PermissionError as exc:
        logger.info(
            "cookie_decryption_failed_falling_back_to_playwright",
            profile=str(profile_dir),
            error=type(exc.__cause__ or exc).__name__,
        )
        return await _get_chrome_cookies_playwright(profile_dir=profile_dir)


class CookieStoreUnreadable(Exception):  # noqa: N818
    """The profile's cookie jar could not be read. Carries only the cause's class name."""


def require_in_home(profile_dir: Path) -> None:
    """Raise SecurityError for a profile outside GFLOW_CLI_HOME."""
    home = get_settings().home.resolve()
    if not profile_dir.resolve().is_relative_to(home):
        msg = f"Profile directory {profile_dir} is outside of GFLOW_CLI_HOME ({home})."
        raise SecurityError(msg)


def _domain_match(domain: str) -> bool:
    """RFC 6265 5.1.3 domain match against flow.google.com."""
    domain = domain.lower()
    if domain.startswith("."):
        return f".{_WIRE_HOST}".endswith(domain)
    return _WIRE_HOST == domain


sent_to_flow_host = _domain_match


def read_cookie_records_readonly(profile_dir: Path) -> list[dict[str, str]]:
    """Read decrypted cookie metadata directly from disk without launching a browser."""
    if _SKIP_DIRECT_READ and sys.platform != "win32":
        decoded = _read_macos_mock_cookies(profile_dir)
        return [
            {"name": c.name, "domain": c.domain, "path": c.path, "value": c.value} for c in decoded
        ]
    browser_cookie3 = _browser_cookie3()
    cookie_file = get_cookies_path(profile_dir)
    key_file = profile_dir / _LOCAL_STATE if sys.platform == "win32" else None
    if key_file is not None and not key_file.is_file():
        raise FileNotFoundError(_LOCAL_STATE)
    with open(cookie_file, "rb") as probe:
        probe.read(1)
    try:
        jar = list(
            browser_cookie3.chrome(
                cookie_file=cookie_file,
                key_file=key_file,
            )
        )
    except browser_cookie3.BrowserCookieError as exc:
        raise PermissionError("Failed to decrypt Chrome cookies") from exc
    except RuntimeError as exc:
        if "dpapi" in str(exc).lower():
            raise PermissionError("Failed to decrypt Chrome cookies (DPAPI)") from exc
        raise
    except KeyError as exc:
        raise PermissionError("Failed to read Chrome keyring key") from exc
    return [
        {
            "name": str(cookie.name),
            "domain": str(cookie.domain),
            "path": str(cookie.path),
            "value": str(cookie.value),
        }
        for cookie in jar
        if cookie.value is not None and not cookie.is_expired()
    ]


def read_cookies_for(profile_dir: Path) -> list[tuple[str, str]]:
    """Return the (name, value) pairs sent on GET https://flow.google.com/."""
    require_in_home(profile_dir)
    if _SKIP_DIRECT_READ and sys.platform != "win32":
        try:
            decoded = _read_macos_mock_cookies(
                profile_dir,
                predicate=lambda host, _name, path: path == "/" and _domain_match(host),
            )
        except Exception as exc:
            raise CookieStoreUnreadable(type(exc).__name__) from None
        return [(cookie.name, cookie.value) for cookie in decoded]

    browser_cookie3 = _browser_cookie3()
    try:
        cookie_file = get_cookies_path(profile_dir)
        key_file = None
        if sys.platform == "win32":
            key_file = profile_dir / _LOCAL_STATE
            if not key_file.is_file():
                raise FileNotFoundError(_LOCAL_STATE)
        with open(cookie_file, "rb") as probe:
            probe.read(1)
        jar = list(
            browser_cookie3.chrome(
                cookie_file=cookie_file, domain_name="google.com", key_file=key_file
            )
        )
    except Exception as exc:
        raise CookieStoreUnreadable(type(exc).__name__) from None
    return [
        (cookie.name, cookie.value)
        for cookie in jar
        if cookie.value is not None
        and cookie.path == "/"
        and not cookie.is_expired()
        and _domain_match(cookie.domain)
    ]
