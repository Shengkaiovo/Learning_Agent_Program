# Stage 5 Goals and Planning Test Report

- Final test date: 2026-08-26
- Environment: macOS, Conda `studypilot`, Python 3.12.13
- Model: `qwen3.7-plus-2026-05-26`
- Database: native PostgreSQL, migration `0006_learning_goals_plans`
- Vector store: Milvus Lite
- Verdict: **PASS — Stage 5 engineering acceptance complete**

## Scope

The final run covered code quality gates, the complete goal-to-progress workflow, missing-input
behavior, user isolation, prerequisite integrity, semantic memory recall, LangGraph checkpoints,
and exact cleanup of temporary state. Two random users and two random run IDs were used; their full
identifiers are intentionally omitted.

This report also records the defects found in the 2026-08-25 run and the evidence that closes them.
Independent review of educational quality and actual learning outcomes remains outside this
engineering acceptance.

## Automated quality gates

| Gate | Result | Evidence |
| --- | --- | --- |
| pytest | PASS | 74/74 tests passed |
| Ruff | PASS | no lint errors |
| strict mypy | PASS | 83 source files checked, no issues |
| format check | PASS | 107 files checked |
| Alembic | PASS | database at `0006_learning_goals_plans` |
| planning summary integration | PASS | native PostgreSQL: 14 total items, first 3 returned |

Regression coverage now includes successful planning-result finalization, terminal routing after a
successful mutation, suppression of duplicate generic memory extraction, deterministic resolution
of owned goal/plan/item IDs, progress-status resolution, controlled concept-name normalization,
goal-background preservation, and structured extraction of a missing self-assessment payload.
Additional refactor regressions cover prefetched-context reuse, compact typed planning results,
checkpoint restoration, shared packaged-resource caching, path traversal rejection, and Memory CLI
subcommand registration.

## Final live Agent workflow

Eight completed Agent turns were executed: six turns for the primary user and two negative or
isolation turns for the secondary user.

| Step | Canonical result | User-facing behavior | Result |
| --- | --- | --- | --- |
| Create complete goal | `pending_confirmation`; background retained | displayed draft and requested confirmation | PASS |
| Confirm goal | goal `active`; memory sync `synced` | confirmed activation | PASS |
| Save self-assessment | overall 2/4 plus two controlled overrides | acknowledged save and labeled data as self-report | PASS |
| Generate plan | 14-item draft; 2415 minutes | displayed outline and requested confirmation | PASS |
| Confirm plan | plan changed to `active` | acknowledged activation | PASS |
| Start first item | first item `in_progress`; event appended | acknowledged explicit progress update | PASS |
| Secondary user reads goal | no owned goal returned | correctly reported no goal | PASS |
| Incomplete goal request | no canonical goal created | requested all required fields | PASS |

All 6 intended primary mutations succeeded on their first `manage_planning` tool trace. All 8 final
answers agreed with canonical state. Successful planning mutations were terminal and were not
overwritten by RAG fallback text.

The incomplete secondary request produced one pending `learning_goal` memory candidate. This is
intentional: it is not an active memory or canonical goal and requires user confirmation.

## Stored-data verification

The following was checked directly in PostgreSQL before cleanup:

- Goal: `active`, background `目前只会Python基础`, 600 weekly minutes, 60-minute sessions, memory
  sync `synced`.
- Self-assessment: overall level 2, confidence 1.0, practical experience retained.
- Controlled overrides: `python_data_processing=3`, `probability_statistics=1`.
- Plan: version 1, `active`, 14 items, sequences 1 through 14, 2415 total minutes.
- Plan dates: 2026-08-26 through 2027-01-31.
- Prerequisite-order violations: 0.
- Progress: first item `Python 数据处理` was `in_progress`; one `started` event used source
  `explicit_user_update`.
- Secondary ownership: 0 goals, 0 assessments, and 0 plans.
- LangGraph persistence: 84 checkpoints, 131 blobs, and 273 writes existed for the two exact run
  IDs before cleanup.

The duration adjustment preserved all controlled concepts: the Python concept used the level-3
multiplier, probability/statistics used level 1, and unspecified concepts inherited overall level
2.

## Memory verification

The primary user had exactly two canonical long-term memories:

- one confirmed learning-goal summary;
- one self-reported-gap summary explicitly labeled as a self-report.

There were no generic pending candidates for the primary planning workflow. A complete-sentence
semantic query returned the gap and confirmed goal as the top two results with scores 0.638 and
0.634. PostgreSQL ownership/status validation therefore remained aligned with Milvus semantic
recall.

## Closed findings from the first run

### P1 — successful writes could produce a failure answer: closed

The first run committed the self-assessment and plan confirmation but sometimes returned
`当前可用信息不足`. Successful planning results now route directly to deterministic finalization;
they no longer consume another ReAct step or fall through to the RAG-only fallback. Final live
agreement improved from 6/8 to 8/8.

### P1 — planning arguments were unreliable on the first attempt: closed

The runtime now exposes controlled concepts and resolves the current owned `goal_id`, `plan_id`,
next item, and explicit progress status in code. A narrow structured extractor fills a missing
self-assessment payload. First-attempt planning mutation success improved from 3/6 to 6/6.

### P2 — explicit background was dropped: closed

Conservative enrichment preserves explicit background statements. The final record retained
`目前只会Python基础`, and a regression test covers this behavior.

### P2 — generic memories duplicated canonical planning facts: closed

Handled planning mutations skip generic post-response memory extraction. Canonical goal and gap
memory synchronization remains active, while the final primary workflow produced zero pending
duplicates.

## Remaining operational notes

- Each standalone CLI invocation reloads embedding and reranking weights and emits optional spaCy
  warnings. A persistent API process should own shared models and Milvus connections; either add
  the intended Mem0 NLP extra or silence the warning when that feature is unused.
- Milvus Lite uses an exclusive lock on its local database file. A deliberate parallel two-process
  CLI probe caused one process to fail with `DataDirLockedError`; the same turn passed when run
  sequentially. Production concurrency requires one long-lived owner or migration to Milvus
  Standalone/Distributed.
- Planning results now use a compact typed payload. Generate/show commands include only display
  outline fields; confirm/progress commands omit item lists entirely.
- The CLI does not yet expose aggregate Qwen token usage, so this run is not a cost benchmark.

## Cleanup verification

Cleanup used the application Memory service first so both canonical records and Milvus vectors
were removed. PostgreSQL cleanup was then restricted to the two exact test run IDs and two exact
test user IDs.

Deleted artifacts: 273 checkpoint writes, 131 checkpoint blobs, 84 checkpoints, and 2 temporary
users. Final counts were zero for test users, Agent runs, goals, plans, memories, candidates, and
checkpoint artifacts. The versioned 14-concept catalog was retained.

## Release recommendation

Stage 5 is ready to serve as the accepted learning-goal and study-plan foundation for the next
module. Before a concurrent deployment, replace per-command Milvus Lite ownership with a
persistent single process or a server-backed Milvus deployment. Educational effectiveness should
be evaluated separately with learner-outcome metrics rather than inferred from engineering tests.
