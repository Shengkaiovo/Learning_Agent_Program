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

- Full offline suite after stability tooling: `85 passed, 3 skipped` (database integration is
  opt-in).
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

- Full offline gate before stability tooling: `81 passed, 3 skipped`; Ruff lint, Ruff format,
  strict mypy, and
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

## Controlled RAG stability round

A versioned three-case diagnostic set and `studypilot eval rag-stability` command were added. The
command retains every independent result instead of replacing an earlier refusal with a later
success. It reports outcome/status/temporal consistency, known-source hits, pipeline failures,
latency, and model usage.

The 2026-08-26 live round used three repetitions per case (nine complete Agentic RAG runs):

- Stage 6 contextual random-forest query: `0/3 grounded`, `3/3 insufficient_evidence`.
- Frozen source-first bagging control: `0/3 grounded`, `3/3 insufficient_evidence`.
- Current LangGraph API refusal control: `3/3` correct refusals.
- Aggregate expected-outcome accuracy: `3/9` (`33.33%`).
- Status consistency: `3/3` cases (`100%`); pipeline failure rate: `0%`.
- Total model calls: `36`; total tokens: `57,342`.

The answerable failures consistently used `INSUFFICIENT_COVERAGE`. Source audit confirmed that the
bagging reference explicitly states that averaging uncorrelated learners yields ensemble variance
`N` times lower and mitigates individual overfitting. The evidence grader nevertheless required a
full covariance/variance derivation that the user did not request. The contextual case also showed
that auxiliary plan terms such as `feature sampling` can be promoted into mandatory answer scope.
One rewrite expanded into a noisy keyword string, which is a separate rewrite-quality signal.

Current conclusion: retrieval and refusal safety are functioning, but answerable recall is blocked
by a reproducibly over-strict evidence-coverage policy. No hidden retry or production threshold
relaxation was added in this round. The next remediation should narrow sufficiency to the explicit
user question and test that change against this frozen set while preserving the refusal control.

## Scope-boundary remediation: 2026-08-27

The remediation separates `RAGRequest.question` from optional `retrieval_context`. Learning goals,
resource hints, and learner background initialize retrieval but no longer become answer
requirements. Evidence Grader v2 accepts direct textbook statements when they support the explicit
question and does not demand unrequested proofs or exhaustive mechanisms. Query Rewriter v2 is
limited to a concise natural-language sentence; deterministic guards reject repeated, overlong, or
metadata-keyword rewrites and safely stop further retrieval.

The same frozen three-case set was rerun three times per case:

- Contextual random-forest query: `3/3 grounded`.
- Frozen bagging control: `3/3 grounded`.
- Current LangGraph API refusal control: `3/3` correct refusals.
- Outcome accuracy: `100%` (before: `33.33%`).
- Answerable grounded rate: `100%` (before: `0%`).
- Known-source hit rate: `100%`; pipeline failure rate: `0%`.
- Status and temporal-status consistency: `100%`.
- Mean latency: `15,206 ms` (before: `29,204 ms`, reduction `47.93%`).
- Model calls: `30` (before: `36`); tokens: `43,328` (before: `57,342`).

Offline gates after remediation: `89 passed, 3 skipped`; the three opt-in PostgreSQL integration
cases also passed. Ruff lint, Ruff format, strict mypy, and `git diff --check` passed. No automatic
retry was introduced, so the improvement comes from corrected scope semantics rather than masking
an initial refusal.

## Scope not claimed

- Unit or local integration evidence is not a full production load/concurrency test.
- Reflection quality is structurally validated; it is not an objective mastery evaluation.
- No automatic plan adaptation or long-term memory promotion is implemented in Stage 6.
- The live smoke validated Qwen routing and runtime wiring only. Because it intentionally used
  `start_session`, it is not evidence of live Agentic RAG answer quality.
