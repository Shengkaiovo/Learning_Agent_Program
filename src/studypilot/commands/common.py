from __future__ import annotations

from datetime import date, datetime

import typer
from pydantic import ValidationError

from studypilot.config import Settings, get_settings


def json_default(value: object) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def load_settings_or_exit() -> Settings:
    try:
        return get_settings()
    except ValidationError:
        typer.echo(
            "Configuration is invalid or incomplete. Copy .env.example to .env and review it.",
            err=True,
        )
        raise typer.Exit(code=2) from None
