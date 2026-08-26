# Stage 6 Learning Execution Test Report

Date: 2026-08-26

## Tested behavior

- Complete contextual RAG query construction from plan objective, resource query, learner
  background, and current question.
- Typed RAG result persistence and idempotent reuse without a duplicate model call.
- RAG exception persistence before error propagation.
- Exact-quote enforcement for reflection evidence.
- Parent LangGraph routing through `manage_execution` and compact typed checkpoint recovery.
- Native PostgreSQL ownership, repeated start/end idempotency, and atomic session/item/progress
  transitions for all three terminal outcomes.

## Results

- Full offline suite: `81 passed, 3 skipped` (database integration is opt-in).
- Stage 6 native PostgreSQL integration: `3 passed`.
- Ruff lint: passed.
- Ruff format check: passed across 118 files.
- Strict mypy: passed across 91 source and test files.
- `git diff --check`: passed.
- Database revision: `0007_learning_execution (head)`.
- Controlled live Qwen parent-agent smoke: passed; selected
  `manage_execution -> start_session`, returned `session_status=active`, then removed the
  temporary user, plan, session, events, and run checkpoint.

`alembic check` is not used as a clean Stage 6 gate because this database also contains
LangGraph-managed checkpoint tables and an existing hand-created full-text GIN index that are
intentionally absent from application ORM metadata. The command reports those pre-existing
objects as removal candidates; it did not report a missing Stage 6 table, column, or constraint.

## Data hygiene

The PostgreSQL integration test creates UUID-scoped learner data and deletes both test users in
`finally`. Cascading foreign keys remove their runs, goals, assessments, plans, sessions, and
events. The shared versioned concept catalog is retained as application data.

## Reverification: 2026-08-26

- Full offline gate: `81 passed, 3 skipped`; Ruff lint, Ruff format, strict mypy, and
  `git diff --check` passed.
- Native PostgreSQL gate: `3 passed`; migration remained
  `0007_learning_execution (head)`.
- Controlled live execution completed the full transaction path:
  `start_session -> rag_answer -> completed`; PostgreSQL stored the session and item as
  `completed` with two progress events.
- The first live RAG call conservatively returned `insufficient_evidence`. Retrieval diagnosis
  still returned five candidates, with the directly relevant Top1 receiving reranker score
  `0.991564`. A direct Agentic RAG reproduction then returned `grounded`, one validated citation,
  and `temporal_status=not_applicable`.
- This difference is retained as evidence of model-grader nondeterminism. It is not classified as
  a retrieval or transaction failure, and one successful retry is not treated as proof that the
  false-negative risk is closed.
- Cleanup verification found zero temporary goals from the integration and live E2E scenarios.

## Scope not claimed

- Unit or local integration evidence is not a full production load/concurrency test.
- Reflection quality is structurally validated; it is not an objective mastery evaluation.
- No automatic plan adaptation or long-term memory promotion is implemented in Stage 6.
- The live smoke validated Qwen routing and runtime wiring only. Because it intentionally used
  `start_session`, it is not evidence of live Agentic RAG answer quality.
