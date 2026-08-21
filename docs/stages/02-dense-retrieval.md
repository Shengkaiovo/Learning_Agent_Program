# Stage 2: inspectable hybrid retrieval

- Date: 2026-08-20
- Status: native hybrid path complete; initial development evaluation complete

## Scope

This stage retrieves candidates through two independent paths in one Milvus Lite collection. The
dense path embeds a query with the same local `BAAI/bge-m3` model used during ingestion and uses
exact cosine search. The lexical path uses Milvus's built-in BM25 function and sparse inverted
index. It does not call an LLM.

The two candidate rankings are fused by reciprocal-rank fusion with `k=60`; their incomparable raw
scores are never added together. For a final Top-5 request, each retriever returns up to 20
candidates, RRF selects the strongest 10 from the union, and a local `BAAI/bge-reranker-v2-m3`
cross-encoder scores each bounded `(question, title + section + chunk text)` pair. Candidate pools
are capped for larger Top-K requests, and final document diversification happens after reranking.

Milvus stores reconstructable dense and sparse vectors, searchable text, and candidate metadata.
PostgreSQL remains authoritative
for chunk text, titles, section paths, content types, subjects, source names, and lifecycle status.
The service drops stale or ineligible candidates before returning the final Top-K.

## Command

```bash
studypilot retrieve "QUESTION" --top-k 5
```

Optional filters:

```bash
studypilot retrieve "QUESTION" --top-k 5 --domain stem --subject machine_learning
```

The default human-readable output includes IDs, metadata, native RRF score, reranker score, and a
bounded source-text preview. `--full-text` prints complete chunks; `--json`
returns complete structured results. `--mode dense|lexical|hybrid` and `--no-rerank` expose each
stage independently for debugging and later evaluation.

## First live check

Query:

```text
What is gradient descent and how does it update model parameters?
```

With `--subject machine_learning`, dense retrieval first returned five relevant results. After the
hybrid and reranker implementation, the final first three results directly explain iterative loss
reduction, trainable-weight updates, and the explicit weight-and-bias update equations. The live
reranker scores for these results were 0.994291, 0.949288, and 0.929053.

The live check also demonstrated why the stages remain inspectable: lexical retrieval surfaced a
GraphSAGE passage because it contains the exact terms for stochastic-gradient parameter updates.
The full PostgreSQL chunk confirmed that this was not a broken ID join; it is relevant but less
direct evidence, and the cross-encoder placed it fifth.

## Current boundary

The initial 30-query development evaluation and failure analysis are recorded in
`02-retrieval-evaluation.md`. Independent holdout adjudication, T2Retrieval, repeated latency
benchmarking, citation assembly, context budgeting, and LLM generation remain unfinished.
