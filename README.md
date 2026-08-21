# StudyPilot

StudyPilot is a CLI-first learning Agent project built in explicit, testable stages. The current
checkout contains the local knowledge-data foundation, an inspectable hybrid-retrieval path, and
a bounded Agentic RAG sub-agent. Learner models, the parent teaching workflow, checkpoints, and
long-term memory remain deferred.

## Current scope: knowledge ingestion, retrieval, and cited Agentic RAG

- Python 3.12 in the `studypilot` Conda environment.
- Native local PostgreSQL as the factual source of truth.
- Milvus Lite as a reconstructable semantic index; Docker is not required.
- A pinned UltraTextbooks-2.0 snapshot processed deterministically without an LLM.
- 5,000 complete source documents and 215,853 source-traceable chunks in PostgreSQL.
- 215,853 normalized, 1,024-dimensional BGE-M3 dense vectors in Milvus Lite.
- Milvus-native BGE-M3 Dense and BM25 retrieval, native RRF fusion, and local cross-encoder
  reranking, with authoritative chunk lookup in PostgreSQL.
- A 30-query, 42-qrel StudyPilot development evaluation with four-system comparison.
- A LangGraph Agentic RAG sub-agent with evidence grading, temporal grading, one bounded query
  rewrite, citation validation, and evidence-insufficient refusal.
- Alibaba Model Studio Qwen through its OpenAI-compatible API, pinned by default to
  `qwen3.7-plus-2026-05-26` with thinking disabled for deterministic structured outputs.
- Alembic migrations, strict mypy, Ruff, and pytest quality gates.

This stage does not yet implement an independently adjudicated answer-quality benchmark, web
freshness fallback, learner personalization, or the parent learning Agent.

## Local setup

Prerequisites are Conda and a native PostgreSQL server. Create or refresh the environment:

```bash
conda env create -f environment.yml
conda activate studypilot
python -m pip install -e ".[dev]"
```

Create a local `.env` from `.env.example`, set the PostgreSQL password, and keep the Milvus URI as
a local `.db` path. Then apply migrations and check both dependencies:

```bash
studypilot db migrate
studypilot health
```

## Rebuild the knowledge stores

The raw dataset must exist at `data/raw/huggingface/ultratextbooks-2.0/` with all 13 verified
Parquet shards. Runtime datasets, model weights, manifests, and database files are ignored by Git.

```bash
studypilot data ingest-postgres --target-documents 5000
studypilot data index-milvus --batch-size 64
studypilot data migrate-hybrid-milvus --batch-size 256
```

The first command writes complete source documents plus exact-offset chunks to PostgreSQL. The
second embeds PostgreSQL rows with `BAAI/bge-m3`, idempotently upserts Milvus, and marks each row
`indexed` only after the vector write succeeds. The third reuses those dense vectors and builds the
Milvus-native BM25 sparse index without re-embedding the corpus.

## Inspect retrieval

Run a real semantic query without calling an LLM:

```bash
studypilot retrieve \
  "What is gradient descent and how does it update model parameters?" \
  --top-k 5 \
  --subject machine_learning
```

The default mode runs Milvus-native Dense and BM25 retrieval, fuses their rankings with RRF, selects a bounded
fusion pool, and applies the local `BAAI/bge-reranker-v2-m3` cross-encoder. For Top-5, the default
funnel is Dense Top-20 + Lexical Top-20 → RRF Top-10 → Reranker Top-5. The terminal view shows every
component score and a bounded text preview. Use `--full-text` for complete chunks, `--json` for
machine-readable full results, or `--mode dense|lexical|hybrid` with `--no-rerank` to inspect
individual stages. Optional `--domain` and `--subject` filters are applied during both candidate
searches before PostgreSQL returns the source-of-truth text and metadata.

## Evaluate retrieval

Run the versioned StudyPilot development cases without calling an LLM:

```bash
studypilot eval retrieval
```

This compares BM25, Dense, Hybrid, and Hybrid+Reranker at identical cutoffs and writes detailed
ignored runtime results under `data/processed/`. The current 30-case set is model-assisted and
assistant-reviewed, so it is a development diagnostic rather than an independent holdout result;
see the stage evaluation report before citing its metrics.

The reranker model is a runtime artifact excluded from Git. Reproduce the local model directory
with:

```bash
hf download BAAI/bge-reranker-v2-m3 \
  --local-dir data/models/bge-reranker-v2-m3
```

Evaluate the complete live Agentic RAG, including expected refusals and a structured answer judge:

```bash
studypilot eval rag --limit 3 --judge
studypilot eval rag --judge
```

These commands call the paid Qwen model. The versioned cases live under `eval/rag/`, detailed
ignored results are written under `data/processed/`, and the reviewed first-run findings are in the
Stage 3 RAG evaluation report.

The expanded 36-case v2 can be run in resumable paid shards:

```bash
studypilot eval rag \
  --cases-path eval/rag/studypilot_rag_v2_cases.jsonl \
  --offset 0 --limit 6 \
  --output-path data/processed/stage3_rag_v2_shard_00.json \
  --judge
```

## Ask the Agentic RAG

Set `DASHSCOPE_API_KEY` in the ignored local `.env`, then run:

```bash
studypilot rag ask \
  "Why can bagging reduce prediction variance?" \
  --subject machine_learning
```

The sub-agent always searches the local textbook corpus first. It returns a validated answer with
real chunk citations and a temporal status, or a structured refusal when relevance, coverage, or
freshness is insufficient. The first version has no web-search fallback: a current or
version-specific question is refused when the textbook evidence cannot establish the requested
date or version. Use `--json` for the complete machine-readable result.

## Quality checks

```bash
make check
```

The unit suite does not call a paid model and does not require live databases. Live PostgreSQL and
Milvus Lite verification is explicit through the CLI.

## Repository policy

Source, tests, migrations, documentation, and configuration examples are versioned. Secrets,
downloaded corpora, local model weights, generated reports, Milvus files, logs, IDE metadata, and
local Agent metadata are excluded. Commit and push remain separate, explicit actions.
