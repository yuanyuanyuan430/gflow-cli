"""`gflow daemon` subcommand group — inspect or stop the local `flowd` daemon."""

from __future__ import annotations

import click

from gflow_cli import json_output
from gflow_cli._cli_helpers import output_format_option, spends_credits
from gflow_cli.daemon.client import daemon_status_sync, daemon_stop_sync


@click.group()
def daemon() -> None:
    """Inspect or stop the local flowd warm session daemon."""


@spends_credits(False)
@daemon.command("status")
@output_format_option(allow_id=False)
def daemon_status(output_format: str, as_json: bool) -> None:
    """Show whether the local flowd warm session daemon is running."""
    info = daemon_status_sync()
    if output_format == "json":
        json_output.emit({"status": "ok", **info})
        return
    if not info.get("running"):
        click.echo(f"flowd: stopped (socket: {info['socket_path']})")
        return
    click.echo(
        f"flowd: running (pid={info['pid']}, uptime={info['uptime_s']}s, "
        f"profiles={info['profiles_cached']}, requests={info['requests_served']}, "
        f"idle_remaining={info['idle_remaining_s']}s)"
    )


@spends_credits(False)
@daemon.command("stop")
@output_format_option(allow_id=False)
def daemon_stop(output_format: str, as_json: bool) -> None:
    """Stop the local flowd warm session daemon if it is running."""
    info = daemon_stop_sync()
    if output_format == "json":
        json_output.emit({"status": "ok", **info})
        return
    if not info["was_running"]:
        click.echo("flowd: not running.")
        return
    click.echo(f"flowd: stopped (pid={info['pid']}).")
