# StudyPilot

StudyPilot is a CLI-first learning Agent project built in explicit, testable stages. The current
checkout contains the local knowledge-data foundation, an inspectable hybrid-retrieval path, and
a bounded Agentic RAG sub-agent plus a memory-aware parent Learning Agent. It also includes a
versioned learning-goal, self-assessment, and study-plan workflow for the first machine-learning
track.

## Current scope: cited RAG, learner memory, and confirmed study plans

- Python 3.12 in the `studypilot` Conda environment.
- Native local PostgreSQL as the factual source of truth.
- Milvus Lite as a reconstructable semantic index; Docker is not required.
- A pinned UltraTextbooks-2.0 snapshot processed deterministically without an LLM.
- 5,000 complete source documents and 215,853 source-traceable chunks in PostgreSQL.
- 215,853 normalized, 1,024-dimensional BGE-M3 dense vectors in Milvus Lite.
- Milvus-native BGE-M3 Dense and BM25 retrieval, native RRF fusion, and local cross-encoder
  reranking, with authoritative chunk lookup in PostgreSQL.
- A 30-query, 42-qrel StudyPilot development evaluation with four-system comparison.
- A LangGraph Agentic RAG sub-agent with separate Evidence Analyst, Evidence Judge, and Consistency
  Critic roles; the Judge owns answer/search/refusal decisions, while code enforces bounded search,
  temporal checks, citation validation, and explicit failure contracts.
- A bounded parent ReAct graph with an explicit future intent-resolver interface, user-scoped
  long- and short-term memory, and PostgreSQL-backed checkpoint recovery.
- Mem0 over the same normalized BGE-M3 embedder and a dedicated Milvus collection, with
  PostgreSQL as the canonical memory and operation-audit store.
- Explicit learner `user_id`, resumable `run_id`, fixed `agent_id`, memory CRUD/history, expiry
  cleanup, and confirmation before uncertain memories become searchable.
- PostgreSQL-canonical learning goals, 0–4 user self-assessments, a versioned 14-concept machine-
  learning prerequisite graph, confirmed plan versions, and append-only explicit progress events.
- Deterministic prerequisite ordering, self-assessment-based duration adjustment, deadline capacity
  checks with a 10% buffer, and a strict Qwen boundary that cannot change concept IDs or order.
- Alibaba Model Studio Qwen through its OpenAI-compatible API, pinned by default to
  `qwen3.7-plus-2026-05-26` with thinking disabled for deterministic structured outputs.
- Alembic migrations, strict mypy, Ruff, and pytest quality gates.

This stage does not yet implement an independently adjudicated Learning-Agent benchmark, web
freshness fallback, intent classification, or objective mastery measurement. A self-assessment is
always labeled as the learner's own report, never as a measured mastery score.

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
date or version. Dataset revision and download time support reproducibility but are not treated as
content publication dates. Use `--json` for the complete machine-readable result.

## Use the memory-aware Learning Agent

Create one stable learner identity, then keep the returned `user_id`:

```bash
studypilot user create
```

Start a ReAct session. The command prints a generated `run_id`; reuse it for follow-up turns and
checkpoint recovery:

```bash
studypilot agent ask \
  "我偏好先看 Python 示例，再学习理论。请解释梯度下降。" \
  --user-id <user_id> \
  --subject machine_learning
```

The parent Agent can search only the current user's memories and can call the cited RAG sub-agent.
Grounded RAG text is preserved without parent-model rewriting. Short-term conversation remains in
the checkpoint; when bounded message/token thresholds are exceeded, older turns are summarized
into an expiring session memory. Uncertain long-term candidates stay in PostgreSQL until confirmed.

The same conversation can create and confirm a learning goal, collect the learner's perceived
overall 0–4 level plus exceptions for specific concepts, generate a plan draft, confirm it, and
record explicit progress. Required goal fields are never guessed. Unspecified concept ratings
inherit the user's overall rating, and plan/progress records remain authoritative in PostgreSQL;
Mem0 stores only a searchable summary of confirmed goals and self-reported gaps. See
[Stage 5 goals and planning](docs/stages/05-goals-planning.md) for the detailed contract.

Inspect and maintain one user's memory explicitly:

```bash
studypilot memory search "用户希望采用什么方式学习新概念？" --user-id <user_id>
studypilot memory list --user-id <user_id>
studypilot memory pending --user-id <user_id>
studypilot memory confirm <candidate_id> --user-id <user_id>
studypilot memory update <memory_id> "修正后的记忆" --user-id <user_id>
studypilot memory history <memory_id> --user-id <user_id>
studypilot memory cleanup --user-id <user_id> --dry-run
```

`memory delete` performs a scoped soft delete in PostgreSQL and removes the matching Mem0 vector.
All semantic results are joined back to active, owned PostgreSQL rows before the Agent can use them.

Precheck the versioned multi-turn memory benchmark without calling a model or databases:

```bash
studypilot eval memory
```

Run a bounded paid shard against Qwen, PostgreSQL, and Milvus Lite:

```bash
studypilot eval memory --live --offset 0 --limit 2
```

The live evaluator creates random temporary users and run IDs, records detailed ignored reports,
removes their vectors and checkpoints, and then deletes the temporary users. The v1 benchmark is
assistant-reviewed and therefore remains a development benchmark rather than an independent
product-quality claim.

## Quality checks

```bash
make check
```

The Makefile runs every command inside the `studypilot` Conda environment, even when the current
shell is not activated. Override `CONDA_ENV` or `PYTHON` only when intentionally testing another
environment. The unit suite does not call a paid model and does not require live databases. Live
PostgreSQL and Milvus Lite verification is explicit through the CLI.

## Repository policy

Source, tests, migrations, documentation, and configuration examples are versioned. Secrets,
downloaded corpora, local model weights, generated reports, Milvus files, logs, IDE metadata, and
local Agent metadata are excluded. Commit and push remain separate, explicit actions.
