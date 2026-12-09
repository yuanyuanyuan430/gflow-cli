"""CLI entry point — Click app exposing the gflow commands."""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
import time
import uuid
from collections.abc import Callable, Iterator, MutableMapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn, cast

import click

from gflow_cli import __version__

if TYPE_CHECKING:
    from pydantic import ValidationError as PydanticValidationError
    from rich.console import Console

    from gflow_cli import profile_store
    from gflow_cli.update_check import UpdateNotice

_ARGV_META = "telemetry_argv"


class _LazyConsole:
    def __init__(self) -> None:
        self._inner: Console | None = None

    def _get(self) -> Console:
        if self._inner is None:
            from rich.console import Console

            self._inner = Console()
        return self._inner

    def print(self, *args: Any, **kwargs: Any) -> None:
        self._get().print(*args, **kwargs)


console: Any = _LazyConsole()


def _asyncio() -> Any:
    cached = globals().get("asyncio")
    if cached is not None:
        return cached
    import asyncio as mod

    globals()["asyncio"] = mod
    return mod


def _telemetry() -> Any:
    cached = globals().get("telemetry")
    if cached is not None:
        return cached
    from gflow_cli import telemetry as mod

    globals()["telemetry"] = mod
    return mod


def _get_settings() -> Any:
    cached = globals().get("get_settings")
    if cached is not None:
        return cached
    from gflow_cli.config import get_settings as fn

    globals()["get_settings"] = fn
    return fn


def _maybe_notify_update() -> Any:
    cached = globals().get("maybe_notify_update")
    if cached is not None:
        return cached
    from gflow_cli.update_check import maybe_notify_update as fn

    globals()["maybe_notify_update"] = fn
    return fn


def _profile_store() -> Any:
    cached = globals().get("profile_store")
    if cached is not None:
        return cached
    from gflow_cli import profile_store as mod

    globals()["profile_store"] = mod
    return mod


def _logger() -> Any:
    import structlog

    return structlog.get_logger(__name__)


def configure_logging(*args: Any, **kwargs: Any) -> None:
    from gflow_cli.observability import configure_logging as _configure_logging

    _configure_logging(*args, **kwargs)


def _stderr_is_terminal() -> bool:
    return sys.stderr.isatty()


def _print_update_notice(notice: UpdateNotice) -> None:
    if not _stderr_is_terminal():
        click.secho(notice.text, err=True, fg="yellow")
        return
    from rich.console import Console
    from rich.markup import escape
    from rich.panel import Panel

    latest, installed = escape(notice.latest), escape(notice.installed)
    body = (
        f"[bold]gflow-cli {latest}[/bold] is available (installed {installed}).\n"
        "Run [bold cyan]gflow update[/bold cyan] to upgrade.\n"
        f"[dim]Release notes: {escape(notice.release_url)}\n"
        "Set GFLOW_CLI_UPDATE_CHECK=0 to silence this notice.[/dim]"
    )
    Console(stderr=True).print(
        Panel(body, title="Update available", border_style="yellow", expand=False)
    )


def _default_marker_glyph(encoding: str | None) -> str:
    if not encoding:
        return "*"
    try:
        "●".encode(encoding)
    except (UnicodeEncodeError, LookupError):
        return "*"
    return "●"


def _profile_name_from_account(account: str) -> str | None:
    local_part = account.split("@", 1)[0]
    slug = re.sub(r"[^\w\-]+", "-", local_part).strip("-")[:128]
    return slug or None


def _render_profiles_table(profiles: list[profile_store.ProfileMeta]) -> None:
    if not profiles:
        console.print("[yellow]No profiles found.[/yellow]")
        return
    from rich.table import Table

    from gflow_cli import paths

    root = paths.default_profile_root()
    console.print(f"\n[bold]Profiles in[/bold] {root}\n")
    marker_glyph = _default_marker_glyph(getattr(sys.stdout, "encoding", None))
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Default", justify="center")
    table.add_column("Name", style="bold")
    table.add_column("Google account")
    table.add_column("Session")
    table.add_column("Last used (UTC)")
    table.add_column("Profile dir", overflow="fold")
    for p in profiles:
        marker = f"[bold green]{marker_glyph}[/bold green]" if p.is_default else ""
        account = p.google_account or "unknown"
        session = "[green]present[/green]" if p.cookies_present else "[red]missing[/red]"
        last = p.last_used_at.strftime("%Y-%m-%d %H:%M:%S") if p.last_used_at else "-"
        table.add_row(marker, p.name, account, session, last, str(p.profile_dir))
    console.print(table)
    console.print("\nUse [bold]gflow auth use <name>[/bold] to set the default profile.")
    console.print(
        "Use [bold]gflow auth login --profile <name>[/bold] to add or refresh a profile.\n",
    )


@dataclass(frozen=True)
class _LazySpec:
    target: str | Callable[[], click.Command]
    short_help: str
    hidden: bool = False


class _LazyCommandMap(MutableMapping[str, click.Command]):
    def __init__(self, specs: dict[str, _LazySpec]) -> None:
        self._specs = specs
        self._loaded: dict[str, click.Command] = {}

    def is_loaded(self, key: str) -> bool:
        return key in self._loaded

    def spec_for(self, key: str) -> _LazySpec | None:
        return self._specs.get(key)

    def _load(self, key: str) -> click.Command:
        spec = self._specs[key]
        if callable(spec.target):
            cmd = spec.target()
        else:
            module_name, attr_name = spec.target.split(":", 1)
            cmd = cast("click.Command", getattr(importlib.import_module(module_name), attr_name))
        self._loaded[key] = cmd
        return cmd

    def __getitem__(self, key: str) -> click.Command:
        if key in self._loaded:
            return self._loaded[key]
        if key in self._specs:
            return self._load(key)
        raise KeyError(key)

    def __setitem__(self, key: str, value: click.Command) -> None:
        self._loaded[key] = value

    def __delitem__(self, key: str) -> None:
        if key in self._loaded:
            del self._loaded[key]
            return
        if key in self._specs:
            del self._specs[key]
            return
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key in self._loaded or key in self._specs)

    def __iter__(self) -> Iterator[str]:
        seen = set(self._loaded)
        yield from self._loaded
        for key in self._specs:
            if key not in seen:
                yield key

    def __len__(self) -> int:
        return len(set(self._loaded) | set(self._specs))


def _might_be_help_json(ctx: click.Context, args: list[str]) -> bool:
    has_json = any(a == "--json" or a.startswith("--json=") for a in args)
    if not has_json:
        return False
    help_names = set(ctx.help_option_names) | {"-h", "--help"}
    return any(a in help_names for a in args)


def _cli_outcome(exc: BaseException, telemetry_mod: Any) -> str:
    if isinstance(exc, SystemExit):
        if isinstance(exc.code, int):
            return str(exc.code)
        return "0" if exc.code is None else "1"
    if isinstance(exc, (click.exceptions.Exit, click.ClickException)):
        return str(exc.exit_code)
    if isinstance(exc, click.Abort):
        return "1"
    if isinstance(exc, KeyboardInterrupt):
        return "130"
    if isinstance(exc, Exception):
        try:
            telemetry_mod.record_crash("cli", exc)
        except Exception:
            pass
    return "1"


def _record_invocation(
    root: click.Group,
    ctx: click.Context,
    argv: list[str],
    command: str,
    flags: list[str],
    outcome: str,
    started: float,
    telemetry_mod: Any,
) -> None:
    try:
        help_opts = set(ctx.help_option_names)
        current: click.Command = root
        for arg in argv:
            if arg == "--":
                break
            if isinstance(current, click.Group) and arg in current.commands:
                current = current.commands[arg]
                help_opts.update(current.context_settings.get("help_option_names", ()))
        before_separator = argv[: argv.index("--")] if "--" in argv else argv
        if any(arg in help_opts for arg in before_separator):
            return
        telemetry_mod.record("cli", command, flags, outcome, time.monotonic() - started)
    except Exception:
        pass


class _RootGroup(click.Group):
    """Answers ``--help --json`` anywhere in the tree before Click's eager --help prints."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        ctx.meta[_ARGV_META] = list(args)
        if not ctx.resilient_parsing and _might_be_help_json(ctx, args):
            from gflow_cli import json_output
            from gflow_cli._cli_helpers import command_tree, help_json_path

            path = help_json_path(self, args)
            if path is not None:
                tree = command_tree(self, path)
                if tree["commands"]:
                    json_output.emit(tree)
                    ctx.exit(0)
        return super().parse_args(ctx, args)

    def invoke(self, ctx: click.Context) -> object:
        telemetry_mod = _telemetry()
        argv = ctx.meta.get(_ARGV_META, [])
        command, flags = telemetry_mod.leaf_and_flags(self, argv)
        started = time.monotonic()
        outcome = "0"
        try:
            return super().invoke(ctx)
        except BaseException as exc:
            outcome = _cli_outcome(exc, telemetry_mod)
            raise
        finally:
            _record_invocation(self, ctx, argv, command, flags, outcome, started, telemetry_mod)


def _short_help_str(text: str, limit: int) -> str:
    words = text.strip().split()
    if not words:
        return ""
    joined = " ".join(words)
    if len(joined) <= limit:
        return joined
    out = ""
    for word in words:
        candidate = f"{out} {word}".strip()
        if len(candidate) + 3 > limit:
            break
        out = candidate
    return f"{out}..." if out else joined[: max(0, limit - 3)] + "..."


class LazyGroup(_RootGroup):
    """Table-driven Click group that defers subcommand imports until dispatch."""

    def __init__(
        self,
        *args: Any,
        lazy_subcommands: dict[str, _LazySpec] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._lazy_map: _LazyCommandMap | None = None
        if lazy_subcommands is not None:
            self._lazy_map = _LazyCommandMap(dict(lazy_subcommands))
            self.commands = cast("dict[str, click.Command]", self._lazy_map)

    def list_commands(self, ctx: click.Context) -> list[str]:
        return sorted(self.commands.keys())

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        return self.commands.get(cmd_name)

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        names = self.list_commands(ctx)
        if not names:
            return
        limit = formatter.width - 6 - max(len(name) for name in names)
        rows: list[tuple[str, str]] = []
        for name in names:
            if self._lazy_map is not None and not self._lazy_map.is_loaded(name):
                spec = self._lazy_map.spec_for(name)
                if spec is None or spec.hidden:
                    continue
                rows.append((name, _short_help_str(spec.short_help, limit)))
                continue
            cmd = self.get_command(ctx, name)
            if cmd is None or cmd.hidden:
                continue
            rows.append((name, cmd.get_short_help_str(limit)))
        if rows:
            with formatter.section("Commands"):
                formatter.write_dl(rows)


def _exit_on_invalid_settings(ctx: click.Context, exc: PydanticValidationError) -> NoReturn:
    from gflow_cli._cli_helpers import wants_json_output
    from gflow_cli.cli_config import exit_on_invalid_settings

    telemetry_mod = _telemetry()
    args = ctx.meta.get(telemetry_mod.ARGV_META, [])
    exit_on_invalid_settings(
        exc,
        as_json=wants_json_output(main, args),
        command=telemetry_mod.command_name(main, args),
    )


def _load_video_group() -> click.Command:
    from gflow_cli.cli_gen import video_gen
    from gflow_cli.cli_video import video

    for alias in ("generate", "gen"):
        if alias not in video.commands:
            video.add_command(video_gen, name=alias)
    return video


def _load_image_group() -> click.Command:
    from gflow_cli.cli_gen import image_gen
    from gflow_cli.cli_image import image

    for alias in ("generate", "gen"):
        if alias not in image.commands:
            image.add_command(image_gen, name=alias)
    return image


def _load_catalog_alias(alias_name: str) -> click.Command:
    from gflow_cli.cli_data import register_catalog_aliases

    scratch = click.Group("scratch")
    register_catalog_aliases(scratch)
    for name, cmd in scratch.commands.items():
        if name not in main.commands or not cast("_LazyCommandMap", main.commands).is_loaded(name):
            main.commands[name] = cmd
    return scratch.commands[alias_name]


def _maybe_rename_first_profile(
    profile: str | None,
    profiles: list[profile_store.ProfileMeta],
) -> list[profile_store.ProfileMeta]:
    from gflow_cli import profile_store

    if not (
        profile is None
        and len(profiles) == 1
        and profiles[0].name == "default"
        and profiles[0].google_account
    ):
        return profiles
    local_part = _profile_name_from_account(profiles[0].google_account)
    if not local_part or local_part == "default":
        return profiles
    try:
        profile_store.rename_profile("default", local_part)
        profiles = profile_store.list_profiles()
        console.print(
            f"[dim]Renamed profile from [bold]default[/bold] to "
            f"[bold]{local_part}[/bold] (derived from Google account).[/dim]",
        )
    except FileExistsError:
        console.print(
            f"[dim]Profile [bold]{local_part}[/bold] already exists — "
            "keeping name [bold]default[/bold].[/dim]",
        )
    return profiles


def _resolve_or_exit() -> str:
    from rich.markup import escape

    from gflow_cli import profile_store

    try:
        return profile_store.resolve_profile(None)
    except (profile_store.NoProfilesError, profile_store.NoDefaultProfileError) as exc:
        console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        sys.exit(2)


def _resolve_or_prompt(default_for_first_run: str) -> str:
    from gflow_cli import profile_store

    try:
        return profile_store.resolve_profile(None)
    except profile_store.NoProfilesError:
        return default_for_first_run
    except profile_store.NoDefaultProfileError:
        return click.prompt(
            "Multiple profiles exist; pick a name to login or refresh",
            default=default_for_first_run,
        )


def _announce_login_browser(selected_browser: str) -> None:
    from gflow_cli.browser_manager import is_chrome_available

    if selected_browser == "internal":
        console.print("Launching internal Chromium...")
    elif selected_browser == "chrome":
        console.print("Launching real Chrome...")
    elif selected_browser == "clean-chrome":
        console.print("Launching clean Chrome...")
    else:
        console.print(
            "Launching real Chrome..."
            if is_chrome_available()
            else "Launching internal Chromium...",
        )


def _verify_account_assertion(name: str, pdir: Any, account: str | None) -> None:
    from gflow_cli import profile_store
    from gflow_cli.errors import FlowAccountChooserError

    required = account.strip() if account else profile_store.read_account_mismatch(pdir)
    if required is None:
        return
    actual_account = profile_store.read_account_file(pdir)
    if actual_account is None or actual_account.lower() != required.lower():
        held = actual_account or "nothing recorded"
        _logger().warning(
            "auth.account_assert_failed",
            held_recorded=actual_account is not None,
        )
        try:
            profile_store.mark_account_mismatch(pdir, required)
        except OSError as exc:
            _logger().warning("auth.account_mismatch_mark_failed", error=type(exc).__name__)
        raise FlowAccountChooserError(
            detail=(
                f"Login completed but the profile now holds '{held}', which does not "
                f"match the required account '{required}'. Re-run "
                f"`gflow auth login --profile {name} --account {required}` "
                f"while signed in as the required account."
            )
        )
    profile_store.clear_account_mismatch(pdir)


def _print_unauthenticated_status(name: str, status_result: Any, verification: Any) -> None:
    from rich.markup import escape

    detail = escape(str(status_result.detail))
    outcome = status_result.outcome
    if outcome is verification.FlowSessionOutcome.PROFILE_MARKER_MISSING:
        console.print(
            f"[yellow]{detail}[/yellow] "
            f"Re-run [bold]gflow auth login --browser chrome --profile {name}[/bold] "
            "to rewrite it.",
        )
    elif outcome is verification.FlowSessionOutcome.COOKIE_STORE_UNREADABLE:
        console.print(
            f"[yellow]{detail}[/yellow] "
            "Close any Chrome window using this profile, then re-run "
            f"[bold]gflow auth login --profile {name}[/bold].",
        )
    elif outcome is verification.FlowSessionOutcome.PROFILE_UNAVAILABLE:
        console.print(
            f"[yellow]{detail}[/yellow] "
            "The cause is on this machine, not the network. Close any Chrome window "
            "using this profile, then retry.",
        )
    elif outcome is verification.FlowSessionOutcome.VERIFICATION_ERROR:
        console.print(
            f"[yellow]{detail}[/yellow] "
            "Check network connectivity and retry; re-login is only needed "
            "if the session is actually dead.",
        )
    else:
        console.print(
            f"[yellow]{detail}[/yellow] "
            f"Run [bold]gflow auth login --profile {name}[/bold] to refresh the session.",
        )


def _render_renew_row(
    r: dict[str, Any],
    authenticated: str,
    about: str,
    target_console: Any,
) -> None:
    from rich.markup import escape

    from gflow_cli.auth.verification import FlowSessionOutcome

    name = escape(str(r["profile"]))
    result = r["result"]
    if result == authenticated:
        who = f" as [bold]{escape(r['email'])}[/bold]" if r["email"] else ""
        target_console.print(f"[green]{name}: session renewed and verified{who}.[/green]")
        return
    if result == "in_use":
        target_console.print(
            f"[dim]{name}: in use by another gflow process or a Chrome window — skipped.[/dim]"
        )
        return
    if result in ("engine_downgrade", "launch_error"):
        reason = (
            "profile was written by a newer browser"
            if result == "engine_downgrade"
            else "the browser could not start"
        )
        target_console.print(f"[yellow]{name}: {reason} — skipped.[/yellow]")
        if r["hint"]:
            target_console.print(f"[dim]{escape(r['hint'])}[/dim]")
        return
    _render_renew_failure_row(name, r, about, target_console, FlowSessionOutcome)


def _render_renew_failure_row(
    name: str,
    r: dict[str, Any],
    about: str,
    target_console: Any,
    outcome_enum: Any,
) -> None:
    from rich.markup import escape

    result = str(r["result"])
    if result == "account_mismatch":
        target_console.print(f"[red]{name}: not renewed — signed in as the wrong account.[/red]")
        target_console.print(f"[dim]{escape(r['hint'] or '')}[/dim]")
        return
    messages: dict[str, str] = {
        "public_landing": (
            f"[yellow]{name}: not renewed — Flow is holding this account at its public "
            f"page, waiting for Google to confirm it's you.[/yellow] Run "
            f'[bold]gflow auth login --profile {name}[/bold] and finish the "Confirm '
            f"it's you\" step ({about})."
        ),
        "labs_stale": (
            f"[yellow]{name}: not renewed — labs.google did not finish its silent sign-in in "
            f"time.[/yellow] Retry later; if it persists, run "
            f"[bold]gflow auth login --profile {name}[/bold]."
        ),
        "labs_unverified": (
            f"[yellow]{name}: not renewed — labs.google did not return a readable "
            f"session.[/yellow] Retry later; if it persists, run "
            f"[bold]gflow auth login --profile {name}[/bold]."
        ),
        outcome_enum.PROFILE_UNAVAILABLE.value: (
            f"[yellow]{name}: the session check could not run on this machine.[/yellow] "
            "Close any Chrome window using this profile, then retry."
        ),
        outcome_enum.VERIFICATION_ERROR.value: (
            f"[yellow]{name}: could not verify the session.[/yellow] Check network "
            "connectivity and retry; re-login is only needed if the session is dead."
        ),
    }
    default_msg = (
        f"[yellow]{name}: session could not be renewed.[/yellow] "
        f"Run [bold]gflow auth login --profile {name}[/bold]."
    )
    target_console.print(messages.get(result, default_msg))


def _render_renew_results(
    results: list[dict[str, Any]],
    output_format: str,
    authenticated: str,
    exit_code: int,
    target_console: Any,
) -> None:
    if output_format == "json":
        click.echo(json.dumps(results))
        sys.exit(exit_code)
    if output_format == "id":
        for r in results:
            if r["result"] == authenticated:
                click.echo(r["profile"])
        sys.exit(exit_code)
    about = "see KNOWN_ISSUES.md, 'Every command lands on flow.google.com/about'"
    for r in results:
        _render_renew_row(r, authenticated, about, target_console)
    sys.exit(exit_code)


def _refuse_renew(message: str, code: int, as_json: bool) -> NoReturn:
    from rich.markup import escape

    if as_json:
        click.echo(json.dumps({"status": "error", "error": message}))
    else:
        console.print(
            f"[red]{escape(message)}[/red]" if code == 2 else f"[yellow]{message}[/yellow]"
        )
    sys.exit(code)


def _resolve_renew_names(profile: str | None, renew_all: bool, as_json: bool) -> list[str]:
    from gflow_cli import profile_store

    if renew_all and profile:
        _refuse_renew("Use either --profile or --all, not both.", 2, as_json)
    if renew_all:
        names = [p.name for p in profile_store.list_profiles() if p.cookies_present]
        if not names:
            _refuse_renew("No profiles with a saved session.", 1, as_json)
        return names
    return [profile or _resolve_or_exit()]


def _renew_one_profile(name: str, as_json: bool, output_format: str) -> dict[str, str | None]:
    from playwright.async_api import Error as PlaywrightError
    from rich.markup import escape

    from gflow_cli import auth as auth_mod
    from gflow_cli import profile_store
    from gflow_cli._cli_helpers import OutputFormat
    from gflow_cli.auth import renew
    from gflow_cli.auth.verification import FlowSessionOutcome
    from gflow_cli.errors import ProfileEngineDowngradeError, ProfileLockedError

    row: dict[str, str | None] = {"profile": name, "result": "", "email": None, "hint": None}
    s = auth_mod.status(name)
    if not (s["exists"] and s["cookies_present"]):
        row["result"] = FlowSessionOutcome.NO_SESSION.value
        return row
    pdir = auth_mod.profile_dir(name)
    if (required := profile_store.read_account_mismatch(pdir)) is not None:
        row["result"] = "account_mismatch"
        row["hint"] = profile_store.account_mismatch_error(pdir, required).remediation_hint
        return row
    if not (as_json or output_format == OutputFormat.ID.value):
        console.print(f"[dim]Renewing {escape(name)}...[/dim]")
    try:
        renewal = _asyncio().run(renew.renew_profile(pdir))
    except ProfileLockedError:
        row["result"] = "in_use"
    except ProfileEngineDowngradeError as exc:
        row["result"] = "engine_downgrade"
        row["hint"] = exc.remediation_hint
    except PlaywrightError as exc:
        row["result"] = "launch_error"
        row["hint"] = (
            f"The browser could not start ({type(exc).__name__}). "
            "Close any Chrome window using this profile and retry."
        )
    else:
        row["email"] = renewal.verdict.user_email
        row["result"] = renewal.result
    return row


def _run_auth_login(profile: str | None, browser: str | None, account: str | None) -> None:
    from rich.markup import escape

    from gflow_cli import auth as auth_mod
    from gflow_cli import profile_store
    from gflow_cli.errors import GFlowError, exit_code_for

    name = profile or _resolve_or_prompt(default_for_first_run="default")
    selected_browser = browser or "auto"
    _announce_login_browser(selected_browser)
    try:
        pdir = _asyncio().run(auth_mod.login(name, browser=selected_browser))
        _verify_account_assertion(name, pdir, account)
    except GFlowError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        if exc.remediation_hint:
            console.print(f"[dim]{escape(exc.remediation_hint)}[/dim]")
        sys.exit(exit_code_for(exc))
    except Exception as exc:
        console.print(f"[red]Unexpected error during login: {escape(str(exc))}[/red]")
        sys.exit(1)
    console.print(f"[green]Session saved.[/green] Profile dir: {pdir}")
    _telemetry().maybe_show_notice()
    profiles = _maybe_rename_first_profile(profile, profile_store.list_profiles())
    if len(profiles) == 1:
        profile_store.set_default_profile(profiles[0].name)
        console.print(f"[dim]Set [bold]{profiles[0].name}[/bold] as default profile.[/dim]")


def _run_auth_status(profile: str | None) -> None:
    from rich.markup import escape

    from gflow_cli import auth as auth_mod
    from gflow_cli import profile_store
    from gflow_cli._cli_helpers import _handle_gflow_error
    from gflow_cli.auth import verification
    from gflow_cli.errors import FlowAccountChooserError, ProfileLockedError

    name = profile or _resolve_or_exit()
    s = auth_mod.status(name)
    for k, v in s.items():
        console.print(f"  {k}: {v}")
    console.print(f"  browser_engine: {_get_settings()().browser_engine}")
    if not (s["exists"] and s["cookies_present"]):
        console.print(
            f"[yellow]Profile '{name}' has no session.[/yellow] "
            f"Run [bold]gflow auth login --profile {name}[/bold].",
        )
        sys.exit(1)
    try:
        profile_store.refuse_if_account_mismatch(auth_mod.profile_dir(name))
    except FlowAccountChooserError as exc:
        sys.exit(_handle_gflow_error(exc, cli_command="auth status"))
    console.print("[dim]Probing Flow session (may take up to ~2 min on a slow network)...[/dim]")
    try:
        status_result = _asyncio().run(
            verification.verify_flow_profile(auth_mod.profile_dir(name), source="status")
        )
    except ProfileLockedError as exc:
        sys.exit(_handle_gflow_error(exc, cli_command="auth status"))
    if not status_result.authenticated:
        _print_unauthenticated_status(name, status_result, verification)
        sys.exit(1)
    who = f" as [bold]{escape(status_result.user_email)}[/bold]" if status_result.user_email else ""
    console.print(f"[green]Flow session verified{who}.[/green]")


def _run_auth_renew(
    profile: str | None, renew_all: bool, output_format: str, as_json: bool
) -> None:
    from gflow_cli.auth.verification import FlowSessionOutcome

    names = _resolve_renew_names(profile, renew_all, as_json)
    authenticated = FlowSessionOutcome.AUTHENTICATED.value
    results = [_renew_one_profile(name, as_json, output_format) for name in names]
    failed = any(r["result"] not in (authenticated, "in_use") for r in results)
    mismatched = any(r["result"] == "account_mismatch" for r in results)
    exit_code = 38 if mismatched else int(failed)
    _render_renew_results(results, output_format, authenticated, exit_code, console)


def _run_auth_list(output_format: str) -> None:
    from gflow_cli import profile_store

    profiles = profile_store.list_profiles()
    if output_format == "json":
        click.echo(
            json.dumps(
                [
                    {
                        "name": p.name,
                        "google_account": p.google_account,
                        "is_default": p.is_default,
                        "cookies_present": p.cookies_present,
                        "last_used_at": p.last_used_at.isoformat() if p.last_used_at else None,
                        "profile_dir": str(p.profile_dir),
                    }
                    for p in profiles
                ],
            ),
        )
        return
    if output_format == "id":
        for p in profiles:
            click.echo(p.name)
        return
    _render_profiles_table(profiles)


def _run_auth_use(name: str) -> None:
    from rich.markup import escape

    from gflow_cli import profile_store

    try:
        cfg = profile_store.set_default_profile(name)
    except FileNotFoundError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        sys.exit(2)
    console.print(
        f"[green]Default profile set to[/green] [bold]{name}[/bold]\n[dim]Persisted in {cfg}[/dim]",
    )


def _run_auth_logout(profile: str | None, yes: bool) -> None:
    from rich.markup import escape

    from gflow_cli import profile_store

    name = profile or _resolve_or_exit()
    if not yes:
        click.confirm(f"Delete profile '{name}' and all cookies/state?", abort=True)
    try:
        deleted = profile_store.delete_profile(name)
    except FileNotFoundError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        sys.exit(2)
    console.print(f"[yellow]Profile '{name}' removed.[/yellow]\n[dim]Deleted dir: {deleted}[/dim]")


def _run_auth_root(ctx: click.Context, login_cmd: click.Command) -> None:
    from gflow_cli import profile_store

    if ctx.invoked_subcommand is not None:
        return
    profiles = profile_store.list_profiles()
    if not profiles:
        console.print("[yellow]No profiles found.[/yellow] Launching first-time login...\n")
        ctx.invoke(login_cmd)
        return
    _render_profiles_table(profiles)


def _build_auth_group() -> click.Group:
    if "auth" in globals():
        return cast("click.Group", globals()["auth"])
    from gflow_cli._cli_helpers import output_format_option, spends_credits
    from gflow_cli.cli_auth_upload_terms import accept_upload_terms

    @spends_credits(False)
    @click.group("auth", invoke_without_command=True)
    @click.pass_context
    def auth_group(ctx: click.Context) -> None:
        """Manage Google sessions for Flow.

        Bare `gflow auth` shows the profile inventory. If no profiles exist yet,
        it kicks off `gflow auth login` automatically.
        """
        _run_auth_root(ctx, auth_login)

    @spends_credits(False)
    @auth_group.command("login")
    @click.option(
        "--profile",
        default=None,
        help="Profile name. Defaults to the resolved default (env > config > auto).",
    )
    @click.option(
        "--browser",
        default=None,
        type=click.Choice(["auto", "chrome", "clean-chrome", "internal"], case_sensitive=False),
        help="Browser strategy for login. 'chrome' or 'clean-chrome' bypasses Google blocks.",
        envvar="GFLOW_CLI_AUTH_BROWSER",
    )
    @click.option(
        "--account",
        default=None,
        help="Assert that login authenticates as this exact Google account (email address).",
    )
    def auth_login(profile: str | None, browser: str | None, account: str | None = None) -> None:
        """One-time interactive sign-in. Opens a browser window."""
        _run_auth_login(profile, browser, account)

    @spends_credits(False)
    @auth_group.command("status")
    @click.option("--profile", default=None)
    def auth_status(profile: str | None) -> None:
        """Show whether a profile has a saved session and verify it against Flow."""
        _run_auth_status(profile)

    @spends_credits(False)
    @auth_group.command("renew")
    @click.option(
        "--profile", default=None, help="Profile to renew. Defaults to the default profile."
    )
    @click.option(
        "--all", "renew_all", is_flag=True, help="Renew every saved profile, one at a time."
    )
    @output_format_option()
    def auth_renew(profile: str | None, renew_all: bool, output_format: str, as_json: bool) -> None:
        """Refresh saved sessions headlessly, without signing in again."""
        _run_auth_renew(profile, renew_all, output_format, as_json)

    @spends_credits(False)
    @auth_group.command("list")
    @output_format_option()
    def auth_list(output_format: str, as_json: bool) -> None:
        """List every profile and indicate the current default."""
        _run_auth_list(output_format)

    @spends_credits(False)
    @auth_group.command("use")
    @click.argument("name")
    def auth_use(name: str) -> None:
        """Set NAME as the default profile."""
        _run_auth_use(name)

    @spends_credits(False)
    @auth_group.command("logout")
    @click.option("--profile", default=None)
    @click.option("--yes", "-y", is_flag=True, help="Skip the confirmation prompt.")
    def auth_logout(profile: str | None, yes: bool) -> None:
        """Delete a profile's saved session (irreversible)."""
        _run_auth_logout(profile, yes)

    auth_group.add_command(accept_upload_terms)
    globals().update(
        {
            "auth": auth_group,
            "auth_login": auth_login,
            "auth_status": auth_status,
            "auth_renew": auth_renew,
            "auth_list": auth_list,
            "auth_use": auth_use,
            "auth_logout": auth_logout,
        }
    )
    return auth_group


_no_spend_option = click.option(
    "--no-spend",
    is_flag=True,
    help=(
        "Do not register the credit-spending generate tools (image AND video "
        "— image generation is only empirically free). Connected agents "
        "cannot see them in tools/list. Also settable via GFLOW_MCP_NO_SPEND=1."
    ),
)


def _activate_no_spend(no_spend: bool) -> None:
    if no_spend:
        os.environ["GFLOW_MCP_NO_SPEND"] = "1"
    from gflow_cli.mcp.server import no_spend_active

    if no_spend_active():
        sys.stderr.write("[gflow] no-spend mode: generate tools not registered\n")


def _build_mcp_group() -> click.Group:
    if "mcp" in globals():
        return cast("click.Group", globals()["mcp"])
    from rich.markup import escape

    from gflow_cli._cli_helpers import spends_credits

    @click.group("mcp")
    def mcp_group() -> None:
        """Model Context Protocol server for IDE/agent integration."""

    @spends_credits(False)
    @mcp_group.command("run")
    @click.option(
        "--profile",
        default=None,
        envvar="GFLOW_CLI_PROFILE",
        help=(
            "Profile to use for generation tools. "
            "Defaults to the profile set as default (gflow auth use <name>). "
            "Can also be set via the GFLOW_CLI_PROFILE environment variable."
        ),
    )
    @_no_spend_option
    def mcp_run(profile: str | None, no_spend: bool) -> None:
        """Start the MCP server over stdio transport."""
        from gflow_cli.mcp.server import main_stdio

        if profile:
            os.environ["GFLOW_CLI_PROFILE"] = profile
            sys.stderr.write(f"[gflow] MCP server using profile: {profile}\n")
        _activate_no_spend(no_spend)
        main_stdio()

    @spends_credits(False)
    @mcp_group.command("setup")
    @click.option(
        "--target",
        type=click.Choice(["claude-desktop", "cursor", "vscode"]),
        default="claude-desktop",
        help="Target IDE/agent to configure.",
    )
    def mcp_setup(target: str) -> None:
        """Auto-configure the gflow MCP server for a supported IDE/agent."""
        from gflow_cli.errors import ConfigurationError
        from gflow_cli.mcp import setup as setup_mod

        try:
            path, changed = setup_mod.apply(target)
        except ConfigurationError as exc:
            console.print(
                f"[red]{ConfigurationError.title}:[/red] {escape(str(exc.detail or exc))}"
            )
            console.print(
                "[dim]Fix (or move away) the existing config file and re-run "
                "gflow mcp setup — it never overwrites a file it cannot parse.[/dim]"
            )
            sys.exit(11)
        except OSError as exc:
            console.print(
                f"[red]Could not write the client config:[/red] "
                f"{type(exc).__name__}: {escape(str(exc))}"
            )
            sys.exit(11)
        if changed:
            console.print(f"[green]gflow MCP server configured for {target}.[/green]")
            console.print(f"  config: {path}")
            console.print(f"[dim]Restart {target} to load the server.[/dim]")
        else:
            console.print(
                f"[green]Already configured[/green] — an existing gflow entry in {path} "
                "was left untouched."
            )
        _telemetry().maybe_show_notice()

    globals().update({"mcp": mcp_group, "mcp_run": mcp_run, "mcp_setup": mcp_setup})
    return mcp_group


def _build_serve_command() -> click.Command:
    if "serve" in globals():
        return cast("click.Command", globals()["serve"])
    from gflow_cli._cli_helpers import spends_credits

    @spends_credits(False)
    @click.command("serve")
    @click.option("--port", default=8000, show_default=True, help="Port to bind the daemon to.")
    @click.option(
        "--host",
        default="127.0.0.1",
        show_default=True,
        help=(
            "Host to bind. Use 0.0.0.0 with caution (requires GFLOW_DAEMON_TOKEN, "
            "which every request must then present as 'Authorization: Bearer <token>')."
        ),
    )
    @click.option(
        "--profile",
        default=None,
        help=(
            "Profile for requests that name none, the OpenAI image route included "
            "(sets GFLOW_CLI_PROFILE for this server process)."
        ),
    )
    @click.option(
        "--transport",
        type=click.Choice(["http", "sse"]),
        default="http",
        show_default=True,
        help="MCP HTTP transport. 'sse' is deprecated by the MCP 2026-07-28 spec.",
    )
    @_no_spend_option
    def serve_cmd(
        port: int, host: str, profile: str | None, transport: str, no_spend: bool
    ) -> None:
        """Start the gflow MCP server over HTTP."""
        _activate_no_spend(no_spend)
        if profile:
            os.environ["GFLOW_CLI_PROFILE"] = profile
        if host != "127.0.0.1":
            settings = _get_settings()()
            token = settings.daemon_token if hasattr(settings, "daemon_token") else None
            if not token:
                console.print(
                    "[red]Error:[/red] Binding to a non-localhost address requires "
                    "[bold]GFLOW_DAEMON_TOKEN[/bold] to be set.\n"
                    "[dim]Set it in .env (CWD or $GFLOW_CLI_HOME) or as an environment "
                    "variable.[/dim]"
                )
                sys.exit(11)
        if transport == "sse":
            console.print(
                f"\n[bold]gflow daemon[/bold] starting on [cyan]{host}:{port}[/cyan]\n"
                f"  MCP-SSE: [cyan]http://{host}:{port}/sse[/cyan]\n"
                "[yellow]Warning:[/yellow] HTTP+SSE is deprecated by the MCP 2026-07-28 spec.\n"
                "[dim]Drop --transport sse to serve Streamable HTTP at /mcp instead.[/dim]\n"
            )
            from gflow_cli.mcp.server import main_sse

            main_sse(host=host, port=port)
            return
        from gflow_cli.mcp.server import HTTP_PATH, main_http

        console.print(
            f"\n[bold]gflow daemon[/bold] starting on [cyan]{host}:{port}[/cyan]\n"
            f"  MCP (Streamable HTTP): [cyan]http://{host}:{port}{HTTP_PATH}[/cyan]\n"
        )
        main_http(host=host, port=port)

    globals()["serve"] = serve_cmd
    return serve_cmd


LAZY_SUBCOMMANDS: dict[str, _LazySpec] = {
    "audio": _LazySpec(
        "gflow_cli.cli_audio:audio",
        "Sound effects (narration moved to `gflow voice tts`).",
    ),
    "auth": _LazySpec(_build_auth_group, "Manage Google sessions for Flow."),
    "cancel": _LazySpec("gflow_cli.cli_cancel:cancel", "Abort a queued job by id."),
    "capabilities": _LazySpec(
        "gflow_cli.cli_capabilities:capabilities",
        "Show what gflow can drive: yes / no / partial / unknown per capability.",
    ),
    "character": _LazySpec(
        "gflow_cli.cli_character:character",
        "Manage Flow Character entities for a project.",
    ),
    "config": _LazySpec(
        "gflow_cli.cli_config:config",
        "Read and change gflow's settings in the .env files it loads.",
    ),
    "credits": _LazySpec(
        "gflow_cli.cli_credits:credits",
        "Show current Google Flow credit balances.",
    ),
    "daemon": _LazySpec(
        "gflow_cli.cli_daemon:daemon",
        "Inspect or stop the local flowd warm session daemon.",
    ),
    "data": _LazySpec(
        "gflow_cli.cli_data:data",
        "Read and reconcile local gflow media history.",
    ),
    "docs": _LazySpec("gflow_cli.cli_docs:docs", "Browse gflow's own documentation."),
    "doctor": _LazySpec(
        "gflow_cli.cli_doctor:doctor",
        "Run read-only health checks over the catalog, database, and environment.",
    ),
    "download": _LazySpec(
        lambda: _load_catalog_alias("download"),
        "Fetch an already-generated video from Flow by its media ID.",
    ),
    "feedback": _LazySpec(
        "gflow_cli.cli_feedback:feedback",
        "Draft a GitHub issue from the newest local incident bundle.",
    ),
    "generations": _LazySpec(
        lambda: _load_catalog_alias("generations"),
        "Aliases for the gflow data catalog commands.",
    ),
    "image": _LazySpec(
        _load_image_group,
        "Upload and generate images via Google Flow Imagen.",
    ),
    "instructions": _LazySpec(
        "gflow_cli.cli_instructions:instructions",
        "Manage a project's Agent-Mode brief (persistent instruction cards).",
    ),
    "mcp": _LazySpec(
        _build_mcp_group,
        "Model Context Protocol server for IDE/agent integration.",
    ),
    "media": _LazySpec(
        "gflow_cli.cli_media:media",
        "Manage Flow media items (trash, restore).",
    ),
    "models": _LazySpec(
        "gflow_cli.cli_models:models",
        "List the image + video models, their aliases, and reference caps.",
    ),
    "movie": _LazySpec(
        "gflow_cli.cli_movie:movie",
        "Produce a multi-scene AI movie from a movie.toml project file.",
    ),
    "project": _LazySpec("gflow_cli.cli_project:project", "Manage Google Flow projects."),
    "run": _LazySpec(
        "gflow_cli.cli_run:run",
        "Execute a JSON-described batch of image generations sequentially.",
    ),
    "scene": _LazySpec(
        "gflow_cli.cli_scene:scene",
        "Compose ordered, trimmable video clips into a Flow Scene (Add Clip).",
    ),
    "serve": _LazySpec(_build_serve_command, "Start the gflow MCP server over HTTP."),
    "telemetry": _LazySpec(
        "gflow_cli.cli_telemetry:telemetry",
        "Inspect and control usage counters and weekly uploads.",
    ),
    "tools": _LazySpec("gflow_cli.cli_tools:tools", "Discover and run prompt tools."),
    "update": _LazySpec(
        "gflow_cli.cli_update:update",
        "Upgrade gflow-cli to the latest PyPI release.",
    ),
    "video": _LazySpec(
        _load_video_group,
        "Generate and manage videos via Google Flow Veo.",
    ),
    "voice": _LazySpec("gflow_cli.cli_voice:voice", "Synthesize speech from text."),
}


@click.group(cls=LazyGroup, lazy_subcommands=LAZY_SUBCOMMANDS)
@click.version_option(__version__, "-V", "--version")
@click.option("--verbose", "-v", is_flag=True, help="Verbose logging.")
@click.pass_context
def main(ctx: click.Context, verbose: bool) -> None:
    """gflow — drive Google Flow Veo I2V from the terminal."""
    import structlog
    from pydantic import ValidationError as PydanticValidationError

    from gflow_cli import telemetry_upload
    from gflow_cli.config import warn_if_removed_gemini_key_set
    from gflow_cli.observability import DEBUG_LEVEL

    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(
        cli_version=__version__,
        correlation_id=str(uuid.uuid4()),
    )
    try:
        settings = _get_settings()()
        configure_logging(settings.log_format, settings.log_level)
    except (PydanticValidationError, UnicodeDecodeError) as exc:
        if ctx.invoked_subcommand != "config":
            if isinstance(exc, UnicodeDecodeError):
                raise
            _exit_on_invalid_settings(ctx, exc)
        configure_logging()
    if verbose:
        structlog.configure(
            wrapper_class=structlog.make_filtering_bound_logger(DEBUG_LEVEL),
        )
    if warn_if_removed_gemini_key_set():
        click.secho(
            "warning: GFLOW_CLI_GEMINI_API_KEY is no longer read. Set "
            "GFLOW_CLI_LLM_API_KEY instead (your existing key still works "
            "against the default endpoint) — until then --tool leaves prompts "
            "unchanged. See docs/CONFIGURATION.md.",
            err=True,
            fg="yellow",
        )
    if ctx.invoked_subcommand != "update":
        update_notice = _maybe_notify_update()()
        if update_notice:
            _print_update_notice(update_notice)
    if ctx.invoked_subcommand and ctx.invoked_subcommand not in ("telemetry", "config"):
        notice_at_command = sys.argv[1:3]
        if notice_at_command not in (["auth", "login"], ["mcp", "setup"]):
            _telemetry().maybe_show_notice()
        telemetry_upload.maybe_upload()
    ctx.ensure_object(dict)


_AUTH_EXPORTS = frozenset(
    {"auth", "auth_login", "auth_status", "auth_renew", "auth_list", "auth_use", "auth_logout"}
)
_LAZY_MODULE_ATTRS: dict[str, Callable[[], Any]] = {
    "asyncio": _asyncio,
    "telemetry": _telemetry,
    "get_settings": _get_settings,
    "maybe_notify_update": _maybe_notify_update,
    "profile_store": _profile_store,
    "serve": _build_serve_command,
}


def __getattr__(name: str) -> Any:
    loader = _LAZY_MODULE_ATTRS.get(name)
    if loader is not None:
        return loader()
    if name in _AUTH_EXPORTS:
        _build_auth_group()
        return globals()[name]
    if name in ("mcp", "mcp_run", "mcp_setup"):
        _build_mcp_group()
        return globals()[name]
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


if __name__ == "__main__":
    main()
