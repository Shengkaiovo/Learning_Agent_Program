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
