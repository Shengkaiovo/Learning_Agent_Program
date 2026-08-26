# Stage 5: Learning goals, self-assessment, and study plans

## Product boundary

This stage lets the parent LangGraph ReAct Agent maintain one user's learning goal and an explicit,
user-confirmed study plan. It does not generate quizzes, score the learner, or infer objective
mastery. The 0–4 scale is always a self-report:

- `0`: no prior knowledge
- `1`: has heard of the topic
- `2`: understands the basics
- `3`: can apply it with help
- `4`: can apply it independently and explain it

The Agent asks for an overall level, practical experience, and exceptions for concepts that differ
from the overall level. Missing concept-specific values inherit the stated overall value rather
than being silently converted to zero.

## Storage model

PostgreSQL is authoritative for:

- `learning_goals`: pending and confirmed user-owned goals
- `learning_concepts` and `learning_concept_edges`: a versioned controlled concept catalog
- `learner_self_assessments` and items: versioned self-reports, separate from mastery
- `study_plans` and `study_plan_items`: immutable plan versions and mutable item status
- `learning_progress_events`: append-only evidence for explicit progress changes

Mem0/Milvus mirrors only confirmed goal summaries and self-reported gap summaries. A failed vector
write does not erase or roll back the PostgreSQL fact; `memory_sync_status` records the degraded
state. The existing LangGraph checkpoint remains recovery state and is not the planning database.

## Planning algorithm

The packaged `machine_learning_v1` catalog has 14 concepts and explicit prerequisite edges. The
program performs a stable topological sort and rejects cycles or unknown edges. It adjusts each
base duration using the self-reported level (`0/1: 100%`, `2: 75%`, `3: 50%`, `4: 20%`) while
retaining every concept with a minimum duration. It then checks available weekly minutes through
the deadline against the plan plus a 10% buffer and returns an actionable infeasibility error.

Qwen receives the fixed schedule only after these checks. It may write learning objectives,
self-verifiable completion criteria, full-sentence RAG queries, strategies, and assumptions. A
strict validator requires exactly the supplied concept IDs in exactly the supplied order. One
repair call is allowed; a second invalid result fails the operation. Plan drafts remain
`pending_confirmation` until the user explicitly confirms them.

## ReAct tool contract

The parent Agent exposes one bounded `manage_planning` action with explicit commands:

- `create_goal`, `show_goal`, `confirm_goal`
- `save_self_assessment`, `show_self_assessment`
- `generate_plan`, `show_plan`, `confirm_plan`
- `update_progress`

Every repository lookup and mutation filters or verifies `user_id`. The normal planning context is
compact: active goal, active self-assessment, plan counts, and at most three next items. Full plan
items are returned only by an explicit plan operation. The existing passthrough intent-resolver
interface remains unchanged for a later classifier.

Commands that confirm a goal, save a self-assessment, confirm a plan, or update progress must carry
an exact quote copied from the current user message. The graph rejects a paraphrased or fabricated
quote before the planning service can mutate PostgreSQL.

## Verification evidence

On 2026-08-25:

- Alembic offline SQL generation passed and local PostgreSQL migrated from `0005` to `0006`.
- Ruff, formatting, strict mypy, and all 63 unit tests passed.
- A real PostgreSQL lifecycle created and confirmed a goal, stored an assessment, generated and
  confirmed a 14-item plan, updated one item, appended one progress event, then deleted the random
  test user. User-owned goal and plan counts returned to zero; the 14 catalog concepts remained.
- A real `qwen3.7-plus-2026-05-26` structured call returned 14 items with exact IDs and order. The
  call used 1,695 prompt tokens and 2,239 completion tokens (3,934 total).
- A second PostgreSQL check saved only an overall level of 4 with no concept items; all 14 plan
  items inherited that self-rating and the adjusted total changed from 3,180 to 670 minutes.

These are development checks, not evidence that the plan improves learning outcomes. An
independently reviewed plan-quality evaluation remains future work.
