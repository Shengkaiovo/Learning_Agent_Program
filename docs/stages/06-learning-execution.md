# Stage 6: Learning Execution

## Outcome

Stage 6 adds a bounded execution loop between a confirmed study plan and the existing
Agentic RAG. It deliberately does not add another agent, automatic plan revision, objective
mastery scoring, or long-term memory promotion.

## Runtime shape

The parent LangGraph ReAct agent exposes one new action, `manage_execution`, backed by one
`ExecutionTool` and one `ExecutionService`.

The tool supports five explicit commands:

- `start_session`: start the selected or next runnable item in an active plan.
- `show_session`: read the user's active or requested session.
- `study`: build a self-contained query from the canonical item and call Agentic RAG.
- `record_reflection`: store an explicit, typed learner reflection with an exact quote.
- `end_session`: end as `completed`, `blocked`, or `abandoned` with an exact quote.

`study` stores the validated RAG status, answer, citations, temporal status, and query trace in
PostgreSQL before returning it. A raised RAG error is also persisted as a typed failure event.

The explicit learner question and retrieval context are separate fields. Plan objectives, resource
queries, and learner background improve retrieval recall but do not expand the answer contract.

## PostgreSQL contract

`learning_sessions` stores one bounded attempt. A partial unique index permits at most one
active session per user. Every session is owned by `user_id` and points to its goal, plan, plan
item, and originating run.

`learning_session_events` is append-only. Its JSONB payload is validated by Pydantic before
write and has a per-session idempotency key. Event types are `started`, `rag_answer`,
`rag_failed`, `reflection`, `completed`, `blocked`, and `abandoned`.

Starting a session atomically marks the plan item `in_progress` and appends a `started`
progress event. Ending a session atomically applies this mapping:

| Outcome | Plan item | Progress event |
| --- | --- | --- |
| `completed` | `completed` | `completed` |
| `blocked` | `blocked` | `blocked` |
| `abandoned` | `not_started` | none |

Abandonment describes the attempt, not cancellation of the canonical plan item, so the item
remains available for a later session.

## Safety and maintenance boundaries

- PostgreSQL is canonical; LangGraph checkpoints contain only `ExecutionToolResult`'s compact
  projection.
- The runtime reuses the existing Qwen model, BGE-M3 lifecycle, and Agentic RAG instance.
- Reflections are self-reports, not objective mastery, and do not write to Mem0 in this stage.
- Completion or blocking requires an exact quote from the current user message.
- IDs may be omitted only where the repository can resolve the user's active session or next
  owned plan item; the model must never invent them.
- There is no execution prefetch node, worker, outbox, or automatic plan adjustment.

## Acceptance commands

```bash
conda run -n studypilot alembic upgrade head
conda run -n studypilot pytest -q
env RUN_POSTGRES_INTEGRATION=1 conda run -n studypilot pytest -q \
  tests/integration/test_execution_postgres.py
conda run -n studypilot ruff check .
conda run -n studypilot ruff format --check .
conda run -n studypilot mypy
```

RAG grader stability is measured separately from transaction acceptance:

```bash
studypilot eval rag-stability --limit 1 --repetitions 3
```

The stability command is diagnostic and does not add hidden retries to normal learning answers.
