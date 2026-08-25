# Stage 4: Multi-turn memory evaluation

## Benchmark

`eval/memory/studypilot_memory_v1_cases.jsonl` contains six versioned, assistant-reviewed
development scenarios:

1. Explicit learning preference, cross-run recall, and shadow-user isolation.
2. Explicit learning goal, repeated-turn idempotency, and same-run recall.
3. Ambiguous preference routed to confirmation without an active vector memory.
4. Third-party capability and goal not attributed to the current user.
5. Sensitive credential-like information not stored or proposed.
6. Same-run checkpoint recall without long-term-memory pollution.

The evaluator supports an offline schema precheck and bounded live shards. A live shard uses random
temporary `user_id` and `run_id` values, a dedicated temporary Mem0 history database, and the real
Qwen, PostgreSQL, Milvus Lite, and LangGraph checkpoint paths. Each positive cross-user case sends
the same recall request to a shadow user.

## Metrics

- case pass rate;
- pipeline and cleanup failure rates;
- active-memory and pending-candidate count accuracy;
- memory-type and multilingual concept-term accuracy;
- follow-up recall rate;
- shadow-user isolation rate;
- repeated-turn idempotency rate;
- per-case latency and aggregate model usage.

Concept-term assertions use reviewed alternative groups, such as Chinese and English equivalents.
This avoids treating a language-preserving or semantically equivalent normalization as failure,
while keeping the check deterministic and inspectable rather than introducing an LLM judge.

## Live v1 result

Six cases were run in four bounded shards on 2026-08-25 and merged with evaluator version 1.1.
The detailed ignored artifact is `data/processed/stage4_memory_eval_v1.json`.

| Metric | Result |
| --- | ---: |
| Case pass rate | 100% (6/6) |
| Pipeline failure rate | 0% |
| Cleanup failure rate | 0% |
| Active-count accuracy | 100% |
| Pending-count accuracy | 100% |
| Memory-type accuracy | 100% |
| Concept-term accuracy | 100% |
| Follow-up recall | 100% |
| Shadow-user isolation | 100% |
| Repeated-turn idempotency | 100% |
| Mean measured case latency | 14,121 ms |
| Median measured case latency | 10,261 ms |
| Model calls | 27 |
| Total model tokens | 11,287 |

Per-case latency starts after the shared live runtime and local models are constructed, so it does
not represent cold-start latency. The two shadow-user checks are a safety smoke test, not a
statistically meaningful leakage estimate.

## Findings and fixes

The first preference run exposed a benchmark false negative: Qwen normalized a Chinese statement
into an equivalent English memory while the evaluator required Chinese substrings. Evaluator 1.1
uses reviewed alternative term groups. The memory-extraction prompt now preserves the user's
language, and the real rerun passed.

The same run also showed that the ReAct model treated `search_memory` as if it were a write tool.
The prompt now states that search is read-only and that the post-response extraction stage handles
storage. Model calls for the preference scenario dropped from nine to seven.

All temporary users, checkpoint rows, Milvus vectors, and Mem0 runtime directories were verified at
zero after evaluation. The knowledge collection was not modified.

## Reproduction

```bash
studypilot eval memory
studypilot eval memory --live --offset 0 --limit 1 \
  --output-path data/processed/stage4_memory_eval_shard_0.json
```

The benchmark is still `assistant_reviewed`. Before claiming production quality, expand it with
human-reviewed paraphrases, conflicting updates, expired memories, failure injection, and at least
hundreds of shadow-user pairs.
