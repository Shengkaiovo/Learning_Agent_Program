# StudyPilot Agentic RAG evaluation v1

The v1 benchmark contains eight answerable source-first cases and four expected-refusal cases.
Answerable cases reuse frozen source chunks selected before retrieval in the Stage 2 holdout. The
refusal slice covers current software questions, out-of-scope medical advice, and an unresolved
mathematical claim.

Deterministic metrics measure outcome classification, refusal recall, temporal status, citation
resolvability, known-source citation hits, retry counts, failures, and latency. With `--judge`, a
strict structured Qwen evaluator also scores answer correctness, completeness, citation support,
and alignment with the frozen reference passage on a 0–4 scale.

The benchmark is deliberately small and assistant-authored. The answer generator and evaluator
currently use the same model family, so judge scores are development diagnostics, not independent
human adjudication. Expand and blind-review this set before presenting it as final product quality.

Run a bounded smoke test:

```bash
studypilot eval rag --limit 3 --judge
```

Run all cases:

```bash
studypilot eval rag --judge
```

Both commands call the paid model. Detailed reports are written to the ignored
`data/processed/stage3_rag_eval.json` path by default.

## V2 expanded development round

`studypilot_rag_v2_cases.jsonl` contains 36 assistant-reviewed cases: 28 answerable source-first
questions and eight expected refusals. All known evidence IDs are checked against PostgreSQL before
the first paid request. The source audit excludes two defective holdout labels where visual or
formatted content was lost during extraction. `assistant_reviewed` is explicit metadata and must
not be described as human review.

V2 also records model calls and prompt, completion, and total tokens. Use offsets to run resumable
shards with distinct output paths:

```bash
studypilot eval rag \
  --cases-path eval/rag/studypilot_rag_v2_cases.jsonl \
  --offset 0 --limit 6 \
  --output-path data/processed/stage3_rag_v2_shard_00.json \
  --judge
```

Use offsets `0, 6, 12, 18, 24, 30` for six non-overlapping shards. Reports are not automatically
merged yet; do not average shard percentages without weighting them by their applicable case counts.

## Stability evaluation

`studypilot_rag_stability_v1_cases.jsonl` is a small assistant-reviewed diagnostic set for
repeated model-grader behavior. It contains the Stage 6 contextual random-forest false-negative
reproduction, a frozen source-first bagging control, and a current-software refusal control.

Run each frozen case three independent times:

```bash
studypilot eval rag-stability --repetitions 3
```

Run only the false-negative reproduction as a bounded paid check:

```bash
studypilot eval rag-stability --limit 1 --repetitions 3 \
  --output-path data/processed/stage6_rag_stability_random_forest.json
```

The report preserves every `RAGResult` and aggregates status/error distributions, expected-outcome
accuracy, per-case status and temporal consistency, known-source hits, failures, latency, and model
usage. A later successful repetition does not overwrite an earlier refusal. This is a development
stability diagnostic, not a statistically powered production reliability claim.

## False-refusal remediation set

`studypilot_rag_false_refusal_v1_cases.jsonl` preserves links to the four V2 machine-learning
false-negative cases without editing the historical V2 file. Three questions are narrowed to what
their audited source explicitly states; the fourth keeps the original model-shortlisting question
to test cross-round evidence consolidation. A current LangGraph release question remains as the
temporal refusal control.

Run each case three independent times:

```bash
studypilot eval rag-stability \
  --cases-path eval/rag/studypilot_rag_false_refusal_v1_cases.jsonl \
  --repetitions 3 \
  --output-path data/processed/stage3_rag_false_refusal_v1_stability.json
```

This run is accepted only if at least three of four answerable cases are stable grounded, the
refusal control remains `3/3` insufficient evidence, citations resolve, and no more than one run
fails. The command does not retry or replace a failed result.

The 2026-08-29 controlled run failed this gate. Only three of twelve answerable runs were grounded,
the refusal control remained correct `3/3`, and one answer run failed citation validation. The raw
15-run report is retained at the ignored output path above. Cross-round consolidation passed its
deterministic tests, but the live evidence grader still produced over-strict and internally
contradictory sufficiency decisions; do not describe the false-refusal issue as resolved.

Evidence Gate v3 subsequently replaced that single sufficiency output with an Evidence Analyst
Agent, an Evidence Judge Agent that owns answer/search/refusal decisions, and a Consistency Critic
that can return one inconsistent or scope-expanded decision for revision. Code enforces only
mechanical contracts and bounded loops. This implementation has offline regression coverage but no
new paid stability result yet, so the failed 2026-08-29 distribution above remains the live baseline.
Evaluation requests enable a bounded structured `decision_trace` containing only Agent decisions,
evidence aliases, search actions, Critic issues, and fixed summaries. Model-generated free-text
rationales are excluded so hidden reasoning is not retained. Tracing is disabled for ordinary RAG
requests.

On 2026-09-04, the first one-pass five-case v3 smoke exposed two over-strict mechanical failures.
After contract repair, a second independent one-pass smoke produced `5/5` expected outcomes,
`4/4` grounded answerable cases, a correct refusal control, no pipeline failures, and fully
resolvable known-source citations. A separate MobileNet-only check then confirmed the refined
`not_applicable` temporal rule. These are smoke checks, not repeated stability evidence; retain the
existing `5 cases x 3 repetitions` gate before claiming the false-refusal issue resolved.

The frozen `5 x 3` gate was then run on 2026-09-04 and passed: all four answerable cases were
grounded `3/3`, the current-LangGraph refusal control remained insufficient `3/3`, all twelve
grounded runs had resolvable citations and hit their frozen source, temporal outcomes matched all
15 cases, and no pipeline failures occurred. The run used 81 model calls and 203,126 tokens without
an answer Judge. This closes the versioned remediation gate only; it does not replace the full V2
evaluation or establish production accuracy.

The Stage 6 scope-boundary remediation keeps each case's explicit `question` separate from optional
`retrieval_context`. The 2026-08-27 controlled run executed all three cases three times: both
answerable cases were grounded `3/3`, the current-software case refused `3/3`, and all grounded runs
hit their frozen known source. Detailed live outputs remain ignored under `data/processed/`.
