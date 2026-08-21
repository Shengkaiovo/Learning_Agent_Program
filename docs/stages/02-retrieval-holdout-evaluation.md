# Stage 2 source-first retrieval holdout

- Date: 2026-08-21
- Corpus: 215,853 chunks from 5,000 accepted documents
- Cases: 30 questions, 30 source chunks, and 30 distinct source documents
- Development-document overlap: 0
- Status: frozen source-first holdout complete; independent human adjudication pending

## Construction protocol

The source passages were selected directly from PostgreSQL before any retrieval run. All 36
documents represented in the development qrels were excluded, and each holdout question used a
different accepted, indexed source document. Questions and exact-chunk qrels were then frozen
before the four retrieval systems were run for the first time.

The split contains 12 machine-learning, 10 programming, 6 mathematics, and 2 chemistry questions.
`studypilot_holdout_v1_sources.jsonl` preserves the source-document audit trail without copying
corpus text into Git.

Frozen file hashes:

| File | SHA-256 |
|---|---|
| Queries | `9ff6f968fed4cc6429511b521d9363a8e59e848e0ec05f7a67d09d06e3ae8509` |
| Qrels | `8a63d1aed99a3095beaaaa1db4d7a638a528c36c91c4e8697c69f35272cf20f7` |
| Sources | `343f504b84a05f71318ee4027e4aed20402e77aa069c1a25adc60d9ddd1e7a54` |

## Systems

Dense and BM25 each return 20 candidates. Native Milvus RRF with `k=60` retains 10 candidates.
The final system reranks those 10 with `BAAI/bge-reranker-v2-m3`. PostgreSQL supplies the
authoritative text and the service allows at most two returned chunks from one document.

| System | Pipeline |
|---|---|
| BM25 | Milvus BM25 Top-20, report Top-10 |
| Dense | BGE-M3 cosine Top-20, report Top-10 |
| Hybrid | Dense 20 + BM25 20, native RRF Top-10 |
| Hybrid+Reranker | Dense 20 + BM25 20, RRF 10, cross-encoder Top-10 |

## First-run exact-chunk results

| System | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Precision@5 | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.367 | 0.567 | 0.600 | 0.700 | 0.485 | 0.537 | 0.120 | 147.6 | 520.3 |
| Dense | 0.433 | 0.667 | 0.767 | 0.767 | 0.555 | 0.608 | 0.153 | 129.1 | 407.3 |
| Hybrid | 0.367 | 0.567 | 0.633 | 0.733 | 0.483 | 0.543 | 0.127 | 245.6 | 700.5 |
| Hybrid+Reranker | 0.567 | 0.733 | 0.833 | 0.833 | 0.664 | 0.706 | 0.167 | 744.4 | 1148.0 |

Because every question has exactly one labeled chunk, Recall@K here is a known-item hit rate and
Precision@5 cannot exceed 0.2. These values must not be interpreted as exhaustively judged passage
recall or answer correctness.

The Hybrid+Reranker exact-chunk Recall@5 by subject was 11/12 for machine learning, 7/10 for
programming, 6/6 for mathematics, and 1/2 for chemistry. The chemistry slice is too small for a
stable subject-level conclusion.

## Provenance-level diagnostic

UltraTextbooks contains many duplicate or near-duplicate explanations. As a secondary diagnostic,
matching any returned chunk from the source document gives these document hit rates:

| System | Doc Hit@1 | Doc Hit@3 | Doc Hit@5 | Doc Hit@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.567 | 0.733 | 0.767 | 0.900 |
| Dense | 0.633 | 0.800 | 0.900 | 0.967 |
| Hybrid | 0.600 | 0.767 | 0.867 | 0.933 |
| Hybrid+Reranker | 0.733 | 0.800 | 0.933 | 0.933 |

Document hit is not a replacement for passage relevance: another chunk from the same document may
still lack the answer. It only shows that exact-chunk scoring is sensitive to chunk boundaries.

## Failure analysis

1. RRF can discard strong evidence supported by only one branch. For the deep-Q experience-replay
   question, the selected evidence was Dense rank 1 but outside BM25 Top-20 and therefore outside
   RRF Top-10. The AJAX evidence was Dense rank 2, absent from BM25 Top-20, and also removed by
   RRF. Equal-weight fusion rewards cross-branch agreement more than a single very strong rank.
2. Exact-chunk qrels undercount answer-equivalent passages. For the array-versus-linked-list
   question, the labeled chunk was outside both Top-20 pools, but Hybrid+Reranker rank 1 directly
   explained that arrays shift later elements while linked lists support efficient insertion. The
   AJAX query showed the same pattern: several higher-ranked chunks answered the question even
   though the selected source chunk was absent.
3. Chunk boundaries and diversification affect exact scoring. The selected React.memo chunk was
   absent, while rank 1 from the same document directly stated that unchanged props reuse the
   previous render. The selected limiting-reagent chunk was omitted, while rank 1 from the same
   document directly stated that calculations start from the limiting reagent.
4. Reranking can repair diversification order. For the covariance, derivative-continuity, and dice
   questions, the selected chunks were present in raw RRF Top-10. Reranking moved them ahead of
   competing sibling chunks before the two-chunks-per-document rule was applied.
5. Native Hybrid without reranking was weaker than Dense on exact Recall@5 (0.633 versus 0.767).
   Fusion is therefore not automatically beneficial at the current equal weighting and RRF-10
   cutoff; the cross-encoder is doing material work rather than adding a cosmetic final stage.

## Interpretation and next gate

This holdout is independent of retrieval candidate pooling and is suitable for detecting
development-set overfitting. It is not yet independently adjudicated: the questions and initial
qrels were assistant-authored, and only one known source chunk was labeled per query.

Before using a result as a resume claim, a human reviewer should judge a blinded pool containing
the union of all systems' Top-10 passages, including answer-equivalent chunks from other documents.
System names and ranks must be hidden during review. After the expanded qrels are frozen, metrics
should be recomputed without tuning against this holdout. Warm latency should also be measured in a
persistent process rather than through repeated local-client setup.

## Reproduction

```bash
studypilot eval retrieval \
  --queries-path eval/retrieval/studypilot_holdout_v1_queries.jsonl \
  --qrels-path eval/retrieval/studypilot_holdout_v1_qrels.jsonl \
  --output-path data/processed/stage2_retrieval_holdout_eval.json
```

The detailed run remains under ignored `data/processed/`.
