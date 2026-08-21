# Stage 0: project scaffold and local infrastructure

- Date: 2026-08-17
- Status: complete

> The initial Docker experiment described in early verification notes was later removed by owner
> decision. The accepted local topology is native PostgreSQL plus Milvus Lite; see ADR 0002.

## 1. Completed work

- Created a Python 3.12 `src`-layout package managed through a dedicated Conda environment.
- Added runtime and development dependency declarations in `pyproject.toml`.
- Added validated Pydantic settings with secret-safe PostgreSQL configuration.
- Established native local PostgreSQL and file-backed Milvus Lite. Docker deployment is deferred.
- Added SQLAlchemy's declarative metadata root and an Alembic baseline revision. The baseline
  creates only Alembic's version table and no learning business tables.
- Added `studypilot health` and `studypilot health --json` for bounded PostgreSQL and Milvus
  checks, plus `studypilot db migrate`.
- Added Make targets, setup documentation, safe ignore rules, and a Conda decision ADR.
- Initialized local Git on `main` and configured the supplied empty GitHub repository as
  `origin`. No commit or push was performed.

## 2. Core design reasons

- Conda owns the Python interpreter and environment boundary. The pip installation inside that
  isolated environment installs this project and its declared dependencies; the system Python
  remains untouched.
- Configuration is validated at process startup. The database URL is a `SecretStr`, and health
  failures report exception types rather than raw exception messages so credentials and hosts do
  not leak.
- Health probes are short lived: PostgreSQL runs `SELECT 1` through a disposable engine, while
  Milvus lists collections through a disposable SDK client.
- The Alembic baseline intentionally contains no business schema. Dataset documents, chunks,
  goals, mastery, checkpoints, and memory belong to later stages.
- Ignored runtime paths keep local state outside Git. PostgreSQL remains the source of truth;
  Milvus remains a reconstructable vector index.

## 3. Verification results

| Check | Result |
|---|---|
| Conda environment | Python 3.12.13 |
| Unit tests | 12 passed |
| Ruff lint | passed |
| Ruff format check | 16 files formatted |
| mypy strict mode | passed, 10 files checked |
| Alembic offline PostgreSQL SQL | passed; baseline creates `alembic_version` only |
| CLI command discovery | passed; only `health` and `db` are present |
| Final runtime topology | native PostgreSQL plus Milvus Lite; no Docker |
| Alembic online migration | passed; `0001_stage0 (head)` |
| Live PostgreSQL/Milvus health | passed; both services reported `ok` |

## 4. Failures and limitations

- The first Conda solve stalled while fetching the full `repodata.json`. Retrying with the
  smaller `current_repodata.json` succeeded. This was an environment setup delay, not a code
  failure.
- Docker was evaluated initially, then intentionally removed after the owner selected native
  PostgreSQL and Milvus Lite for local development.
- The first online migration attempt ran inside a restricted command sandbox and was denied
  access to localhost. Repeating the same command with local-network permission passed. This was
  an execution-boundary limitation rather than an application failure.
- Conda does not provide a `uv.lock`. This intentional blueprint deviation is recorded in ADR
  0001. A resolved environment export should be refreshed after dependency sets stabilize.

## 5. Code the project owner should understand

1. `src/studypilot/config.py`: how environment variables become validated settings and why the
   database URL is secret-wrapped.
2. `src/studypilot/health.py`: lifecycle, timeout, redaction, and test injection for both health
   checks.
3. `src/studypilot/cli.py`: command boundaries, exit codes, JSON output, and migration entrypoint.
4. `migrations/env.py` and `migrations/versions/0001_stage0_baseline.py`: how Alembic connects to
   configuration and why stage 0 has no business tables.
5. `tests/unit/`: how successful and failed dependencies are simulated without real services.

## 6. Knowledge required before stage 1

- Be able to activate the Conda environment and explain why the project pins Python 3.12.
- Understand `.env` versus `.env.example` and why secrets must never enter Git or logs.
- Understand why native PostgreSQL and Milvus Lite are sufficient locally and remain migratable.
- Understand that Alembic revisions version schema changes; models alone do not migrate a
  database.
- Be able to trace `studypilot health` from CLI command to settings to PostgreSQL/Milvus probe.
- Reconfirm that later owner approval expanded the original stage boundary to local embedding and
  Milvus indexing, while retrieval, LLM teaching, LangGraph, and memory remain excluded.
