"""Auth — capture/refresh Google session via Playwright persistent context.

Sessions live under `Settings.home / profile_<name>/`. Default location is
the OS-native user-data-dir (via `platformdirs`):

  * Windows: `%LOCALAPPDATA%\\ffroliva\\gflow-cli\\profile_<name>`
  * macOS:   `~/Library/Application Support/gflow-cli/profile_<name>`
  * Linux:   `~/.local/share/gflow-cli/profile_<name>` (XDG)

Override the root with `GFLOW_CLI_HOME`. See `docs/AUTHENTICATION.md`.
"""

from __future__ import annotations

import sys
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from gflow_cli.winsec import (
        ensure_profile_hardened as ensure_profile_hardened,
    )
    from gflow_cli.winsec import (
        restrict_dir_to_current_user as restrict_dir_to_current_user,
    )

    from .factory import AuthStrategyFactory as AuthStrategyFactory
    from .internal_chromium import InternalChromiumStrategy as InternalChromiumStrategy
    from .real_chrome import RealChromeStrategy as RealChromeStrategy

__all__ = [
    "AuthStrategyFactory",
    "InternalChromiumStrategy",
    "RealChromeStrategy",
    "default_profile_root",
    "ensure_profile_hardened",
    "login",
    "profile_dir",
    "restrict_dir_to_current_user",
    "status",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AuthStrategyFactory": ("gflow_cli.auth.factory", "AuthStrategyFactory"),
    "InternalChromiumStrategy": ("gflow_cli.auth.internal_chromium", "InternalChromiumStrategy"),
    "RealChromeStrategy": ("gflow_cli.auth.real_chrome", "RealChromeStrategy"),
    "ensure_profile_hardened": ("gflow_cli.winsec", "ensure_profile_hardened"),
    "restrict_dir_to_current_user": ("gflow_cli.winsec", "restrict_dir_to_current_user"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


def _resolve_export(name: str) -> Any:
    return getattr(sys.modules[__name__], name)


def default_profile_root() -> Path:
    """Root dir under which `profile_<name>/` subdirectories live."""
    from gflow_cli.config import get_settings

    return get_settings().home


def profile_dir(name: str = "default") -> Path:
    from gflow_cli.config import get_settings

    return get_settings().profile_subdir(name)


async def login(name: str = "default", browser: str = "auto", headless: bool = False) -> Path:
    """Open a headed browser window, let user sign into Google, persist session."""
    from gflow_cli.config import get_settings
    from gflow_cli.errors import SecurityError

    pdir = profile_dir(name)
    home = get_settings().home.resolve()
    if not pdir.resolve().is_relative_to(home):
        msg = f"Profile directory {pdir} is outside of GFLOW_CLI_HOME ({home})."
        raise SecurityError(msg)
    pdir.mkdir(parents=True, exist_ok=True)
    harden = cast("Callable[[Path], bool]", _resolve_export("ensure_profile_hardened"))
    harden(pdir)
    factory_cls = cast("type[AuthStrategyFactory]", _resolve_export("AuthStrategyFactory"))
    strategy = factory_cls().create(browser)
    await strategy.login(pdir, headless=headless)
    return pdir


def status(name: str = "default") -> dict[str, object]:
    """Lightweight check — does the profile dir exist and have cookies file?"""
    from gflow_cli.paths import get_cookies_path

    pdir = profile_dir(name)

    cookies_file: Path | None
    try:
        cookies_file = get_cookies_path(pdir)
    except FileNotFoundError:
        cookies_file = None

    return {
        "profile": str(pdir),
        "exists": pdir.exists(),
        "cookies_present": cookies_file is not None,
        "cookies_path": str(cookies_file) if cookies_file else None,
    }
