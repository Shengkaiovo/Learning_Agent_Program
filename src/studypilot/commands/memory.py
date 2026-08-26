from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine, Iterator
from contextlib import contextmanager
from typing import Annotated, Any
from uuid import uuid4

import typer

from studypilot.commands.common import json_default, load_settings_or_exit
from studypilot.config import Settings
from studypilot.db.session import managed_db_engine
from studypilot.memory.factory import build_live_memory_service
from studypilot.memory.repository import PostgresMemoryRepository
from studypilot.memory.schemas import MemoryQuery, MemoryScope, MemoryType, MemoryWrite
from studypilot.memory.service import MemoryService

memory_app = typer.Typer(help="User-scoped Mem0 memory management.", no_args_is_help=True)


def _run[Result](operation: Coroutine[Any, Any, Result]) -> Result:
    return asyncio.run(operation)


@contextmanager
def _managed_service(settings: Settings) -> Iterator[MemoryService]:
    with managed_db_engine(settings) as engine:
        yield build_live_memory_service(settings, engine)


@memory_app.command("search")
def memory_search(
    query: Annotated[str, typer.Argument(help="Complete natural-language memory query.")],
    user_id: Annotated[str, typer.Option(help="Learner UUID ownership filter.")],
    run_id: Annotated[str | None, typer.Option(help="Required for session scope.")] = None,
    scope: Annotated[
        MemoryScope, typer.Option(help="session or long_term.")
    ] = MemoryScope.LONG_TERM,
    limit: Annotated[int, typer.Option(min=1, max=8)] = 5,
) -> None:
    """Search active memory with mandatory user and agent isolation."""

    with _managed_service(load_settings_or_exit()) as service:
        result = _run(
            service.search(
                MemoryQuery(query=query, scope=scope, limit=limit),
                user_id=user_id,
                run_id=run_id,
            )
        )
        typer.echo(result.model_dump_json())


@memory_app.command("add")
def memory_add(
    content: Annotated[str, typer.Argument(help="Explicit user-confirmed memory content.")],
    user_id: Annotated[str, typer.Option(help="Learner UUID.")],
    memory_type: Annotated[MemoryType, typer.Option(help="Controlled memory type.")],
    run_id: Annotated[str | None, typer.Option(help="Optional source run UUID.")] = None,
) -> None:
    """Add an explicit, confirmed long-term memory."""

    with _managed_service(load_settings_or_exit()) as service:
        result = _run(
            service.add(
                MemoryWrite(
                    content=content,
                    memory_scope=MemoryScope.LONG_TERM,
                    memory_type=memory_type,
                    source="explicit_cli",
                    confidence=1.0,
                    importance=0.8,
                ),
                user_id=user_id,
                run_id=run_id,
                idempotency_key=f"cli:add:{uuid4()}",
            )
        )
        typer.echo(result.model_dump_json())


@memory_app.command("list")
def memory_list(
    user_id: Annotated[str, typer.Option(help="Learner UUID.")],
    include_inactive: Annotated[bool, typer.Option("--include-inactive")] = False,
) -> None:
    """List canonical memories without semantic search."""

    settings = load_settings_or_exit()
    with managed_db_engine(settings) as engine:
        rows = PostgresMemoryRepository(engine).list_records(
            user_id=user_id,
            agent_id=settings.memory_agent_id,
            include_inactive=include_inactive,
        )
        typer.echo(json.dumps([row.model_dump(mode="json") for row in rows], ensure_ascii=False))


@memory_app.command("update")
def memory_update(
    memory_id: Annotated[str, typer.Argument(help="Canonical memory UUID.")],
    content: Annotated[str, typer.Argument(help="Corrected memory content.")],
    user_id: Annotated[str, typer.Option(help="Learner UUID.")],
) -> None:
    """Update one owned memory and its Mem0 vector."""

    with _managed_service(load_settings_or_exit()) as service:
        result = _run(
            service.update_content(
                memory_id,
                content,
                user_id=user_id,
                idempotency_key=f"cli:update:{uuid4()}",
            )
        )
        typer.echo(result.model_dump_json())


@memory_app.command("delete")
def memory_delete(
    memory_id: Annotated[str, typer.Argument(help="Canonical memory UUID.")],
    user_id: Annotated[str, typer.Option(help="Learner UUID.")],
) -> None:
    """Delete one owned memory from the canonical store and Mem0 index."""

    with _managed_service(load_settings_or_exit()) as service:
        _run(
            service.delete(
                memory_id,
                user_id=user_id,
                idempotency_key=f"cli:delete:{uuid4()}",
            )
        )
        typer.echo("Memory deleted.")


@memory_app.command("history")
def memory_history(
    memory_id: Annotated[str, typer.Argument(help="Canonical memory UUID.")],
    user_id: Annotated[str, typer.Option(help="Learner UUID ownership filter.")],
) -> None:
    """Show the Mem0 revision history for one owned memory."""

    with _managed_service(load_settings_or_exit()) as service:
        rows = _run(service.history(memory_id, user_id=user_id))
        typer.echo(json.dumps(rows, ensure_ascii=False, default=json_default))


@memory_app.command("pending")
def memory_pending(user_id: Annotated[str, typer.Option(help="Learner UUID.")]) -> None:
    """List unexpired memory candidates waiting for user confirmation."""

    settings = load_settings_or_exit()
    with managed_db_engine(settings) as engine:
        rows = PostgresMemoryRepository(engine).list_pending_candidates(
            user_id=user_id,
            agent_id=settings.memory_agent_id,
        )
        typer.echo(json.dumps([row.model_dump(mode="json") for row in rows], ensure_ascii=False))


@memory_app.command("confirm")
def memory_confirm(
    candidate_id: Annotated[str, typer.Argument(help="Pending candidate UUID.")],
    user_id: Annotated[str, typer.Option(help="Learner UUID.")],
    corrected_content: Annotated[
        str | None, typer.Option(help="Optional user-corrected text to save instead.")
    ] = None,
) -> None:
    """Confirm or correct one pending candidate before it enters Milvus."""

    with _managed_service(load_settings_or_exit()) as service:
        result = _run(
            service.confirm_candidate(
                candidate_id, user_id=user_id, corrected_content=corrected_content
            )
        )
        typer.echo(result.model_dump_json())


@memory_app.command("reject")
def memory_reject(
    candidate_id: Annotated[str, typer.Argument(help="Pending candidate UUID.")],
    user_id: Annotated[str, typer.Option(help="Learner UUID.")],
) -> None:
    """Reject a candidate and suppress the same proposal from being re-asked."""

    with _managed_service(load_settings_or_exit()) as service:
        _run(service.reject_candidate(candidate_id, user_id=user_id))
        typer.echo("Memory candidate rejected.")


@memory_app.command("cleanup")
def memory_cleanup(
    user_id: Annotated[str | None, typer.Option(help="Optional learner UUID scope.")] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview due memory IDs without changing either store."),
    ] = False,
) -> None:
    """Expire due canonical memories and remove their Mem0 vectors."""

    settings = load_settings_or_exit()
    if dry_run:
        with managed_db_engine(settings) as engine:
            records = PostgresMemoryRepository(engine).list_due(
                user_id=user_id,
                agent_id=settings.memory_agent_id,
            )
            typer.echo(
                json.dumps(
                    [
                        {
                            "memory_id": record.memory_id,
                            "user_id": record.user_id,
                            "expires_at": record.expires_at,
                        }
                        for record in records
                    ],
                    ensure_ascii=False,
                    default=json_default,
                )
            )
        return
    with _managed_service(settings) as service:
        expired, failures = _run(service.cleanup_expired(user_id=user_id))
        typer.echo(f"Expired {expired} memories; vector deletion failures: {failures}.")
