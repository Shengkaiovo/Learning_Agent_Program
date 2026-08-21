# StudyPilot retrieval development cases

`studypilot_v1_queries.jsonl` contains 30 answerable questions drawn from subjects that exist in the
ingested UltraTextbooks snapshot: 12 machine-learning, 10 programming, 6 mathematics, and 2
chemistry cases. `studypilot_v1_qrels.jsonl` contains 42 graded `chunk_id` judgments on a 0–3 scale.

The cases are versioned because they are inputs, not generated run output. They contain questions,
IDs, filters, and relevance grades but no copied corpus text.

## Provenance and limitation

This first set was created with model-assisted Hybrid+Reranker candidate pooling followed by
assistant review of source passages. Questions without direct corpus evidence were replaced before
scoring. It is useful for pipeline validation and failure analysis, but it is not an independently
adjudicated holdout set. In particular, it favors the system used to build the candidate pool.

Do not present these numbers as final unbiased retrieval quality.

## Source-first holdout

`studypilot_holdout_v1_queries.jsonl` and `studypilot_holdout_v1_qrels.jsonl` contain a second,
frozen 30-question evaluation. Its source chunks were selected before retrieval, all development
qrel documents were excluded, and every question comes from a distinct source document.
`studypilot_holdout_v1_sources.jsonl` records the source provenance used to verify that separation.

This removes the original candidate-pooling circularity, but it is still an assistant-authored
known-item benchmark with one labeled source chunk per question. Independent human review of a
blinded multi-system candidate pool is still required before treating its metrics as final answer
quality. See `docs/stages/02-retrieval-holdout-evaluation.md` for results and limitations.

## Reproduction

```bash
studypilot eval retrieval
```

The detailed run JSON is written under ignored `data/processed/`; aggregate findings are recorded
in the stage report.
