# Stage 2 retrieval development evaluation

- Date: 2026-08-21
- Corpus: 215,853 chunks from 5,000 accepted documents
- Cases: 30 queries and 42 graded qrels
- Status: development diagnostic complete; source-first holdout reported separately

## Systems

All systems use the same subject filters, PostgreSQL eligibility checks, and final output cutoffs.
Dense and BM25 each retrieve 20 candidates. Native Milvus RRF with `k=60` retains 10. The reranker
is local `BAAI/bge-reranker-v2-m3`. PostgreSQL supplies final authoritative text.

| System | Pipeline |
|---|---|
| BM25 | Milvus BM25 Top-20, report Top-10 |
| Dense | BGE-M3 cosine Top-20, report Top-10 |
| Hybrid | Dense 20 + BM25 20, native RRF Top-10 |
| Hybrid+Reranker | Dense 20 + BM25 20, RRF 10, cross-encoder Top-10 |

## Initial results

| System | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Precision@5 | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.350 | 0.450 | 0.500 | 0.583 | 0.513 | 0.465 | 0.133 | 128.5 | 373.1 |
| Dense | 0.350 | 0.800 | 0.850 | 0.950 | 0.665 | 0.713 | 0.240 | 124.0 | 421.5 |
| Hybrid | 0.433 | 0.667 | 0.783 | 0.950 | 0.664 | 0.699 | 0.220 | 232.9 | 666.8 |
| Hybrid+Reranker | 0.717 | 0.950 | 1.000 | 1.000 | 0.928 | 0.917 | 0.280 | 708.3 | 1076.1 |

Model construction happened before the per-query timers. These timings still include local client,
collection-load, search, PostgreSQL lookup, and inference overhead and are not a repeated warm
service benchmark.

## Interpretation

Dense was substantially stronger than BM25 on this conceptual and paraphrased set. Native RRF
improved Recall@1 over Dense but was slightly worse at Recall@3/5 and nDCG, showing that equal-weight
fusion plus a ten-candidate cutoff can move some strong dense evidence downward. The cross-encoder
then improved early rank quality and recovered all labeled evidence by rank five on this set.

The Hybrid+Reranker result is not an unbiased quality estimate. Candidate pooling used that same
system before assistant review, so its perfect Recall@5 is partly circular. These numbers validate
the implementation and expose stage behavior; they must not be used as a final resume metric.

## Failure analysis

1. `sp-ml-011` (attention): BM25 missed the labeled chunks in its Top-10; Dense ranked one at 3,
   RRF at 7, and the reranker moved the direct explanation to rank 1. This is a paraphrase weakness
   for lexical search.
2. `sp-prog-001` (list vs tuple): BM25 missed the selected direct passage amid many near-duplicate
   textbook explanations; Dense ranked it 3, RRF 8, and reranking promoted it to 1.
3. `sp-prog-004` (INNER vs LEFT JOIN): Dense placed the direct comparison first, while native RRF
   placed it seventh because both branches returned many lexical duplicates. Reranking restored it
   to first.
4. `sp-math-002` (eigenvector equation): the direct formula was absent from the diversified final
   Dense and Hybrid Top-10 but available in the RRF candidate set; reranking moved it to rank 2
   before document diversification. Formula-only chunks need structural context and careful
   diversification order.
5. `sp-ml-006` (backpropagation chain rule): BM25 and Hybrid ranked the direct passage first while
   Dense ranked it ninth. Exact technical terminology was useful lexical evidence.
6. `sp-prog-008` (inheritance): both single retrievers ranked the selected passage sixth; RRF moved
   it to third and reranking to first, illustrating genuine complementary fusion.

## Next acceptance gate

A source-first holdout has now been frozen and evaluated in
`docs/stages/02-retrieval-holdout-evaluation.md`. The remaining gate is blinded human adjudication
of pooled candidates. Only that result, plus repeated warm latency measurements and T2Retrieval,
can support a quantitative project claim.
