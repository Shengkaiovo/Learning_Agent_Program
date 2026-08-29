from __future__ import annotations

import asyncio
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import typer
from alembic import command
from alembic.config import Config
from pydantic import ValidationError

from studypilot.commands.common import json_default
from studypilot.commands.common import load_settings_or_exit as _load_settings_or_exit
from studypilot.commands.memory import memory_app
from studypilot.db.session import managed_db_engine
from studypilot.evaluation.memory import (
    MemoryEvaluationReport,
    evaluate_memory,
    load_memory_cases,
    write_memory_report,
)
from studypilot.evaluation.memory_live import LiveMemoryEvaluationTarget
from studypilot.evaluation.rag import (
    evaluate_rag,
    evaluate_rag_stability,
    load_rag_cases,
    write_rag_report,
    write_rag_stability_report,
)
from studypilot.evaluation.retrieval import (
    EvidenceCase,
    Retriever,
    evaluate_system,
    load_evidence_cases,
    load_qrels,
    write_reports,
)
from studypilot.health import health_is_ok, health_payload, run_health_checks
from studypilot.ingestion.hybrid_milvus import migrate_dense_to_hybrid
from studypilot.ingestion.milvus import SentenceTransformerEmbedder, index_pending_chunks
from studypilot.ingestion.postgres import ingest_postgres, write_ingestion_report
from studypilot.learning.factory import live_learning_agent, live_learning_runtime
from studypilot.learning.schemas import LearningRequest, LearningResponse
from studypilot.memory.repository import PostgresIdentityRepository
from studypilot.rag.factory import build_live_rag_agent
from studypilot.rag.model import QwenOpenAICompatibleModel
from studypilot.rag.schemas import RAGRequest, RAGStatus
from studypilot.retrieval.postgres import PostgresChunkRepository
from studypilot.retrieval.reranker import CrossEncoderReranker
from studypilot.retrieval.service import RetrievalService
from studypilot.retrieval.types import RetrievalMode, RetrievedChunk
from studypilot.retrieval.vector import MilvusHybridSearcher

app = typer.Typer(help="StudyPilot learning Agent command line interface.", no_args_is_help=True)
db_app = typer.Typer(help="Database infrastructure commands.", no_args_is_help=True)
data_app = typer.Typer(help="Deterministic textbook ingestion commands.", no_args_is_help=True)
eval_app = typer.Typer(help="Retrieval and Agentic RAG evaluation commands.", no_args_is_help=True)
rag_app = typer.Typer(help="Bounded, cited Agentic RAG commands.", no_args_is_help=True)
user_app = typer.Typer(help="Stable learner identity commands.", no_args_is_help=True)
agent_app = typer.Typer(help="Memory-aware ReAct Learning Agent commands.", no_args_is_help=True)
app.add_typer(db_app, name="db")
app.add_typer(data_app, name="data")
app.add_typer(eval_app, name="eval")
app.add_typer(rag_app, name="rag")
app.add_typer(user_app, name="user")
app.add_typer(agent_app, name="agent")
app.add_typer(memory_app, name="memory")

_DEFAULT_TEXT_PREVIEW_CHARS = 700


def _json_default(value: object) -> str:
    """Backward-compatible CLI export for tests and external command helpers."""

    return json_default(value)


def _text_preview(text: str, *, max_chars: int = _DEFAULT_TEXT_PREVIEW_CHARS) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return f"{normalized[:max_chars].rstrip()}..."


@app.command()
def health(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Render a machine-readable JSON result."),
    ] = False,
) -> None:
    """Check PostgreSQL and Milvus without exposing connection credentials."""
    settings = _load_settings_or_exit()
    results = run_health_checks(settings)

    if as_json:
        typer.echo(json.dumps(health_payload(results), ensure_ascii=False))
    else:
        for result in results:
            typer.echo(
                f"{result.service}: {result.status.value} "
                f"({result.latency_ms:.2f} ms) - {result.detail}"
            )

    if not health_is_ok(results):
        raise typer.Exit(code=1)


@db_app.command("migrate")
def migrate() -> None:
    """Apply all Alembic migrations to the configured PostgreSQL database."""
    _load_settings_or_exit()
    config_path = Path(__file__).resolve().parents[2] / "alembic.ini"
    command.upgrade(Config(str(config_path)), "head")
    typer.echo("Database migrations are up to date.")


@data_app.command("ingest-postgres")
def ingest_postgres_command(
    dataset_root: Annotated[
        Path,
        typer.Option(help="Verified UltraTextbooks dataset directory."),
    ] = Path("data/raw/huggingface/ultratextbooks-2.0"),
    target_documents: Annotated[
        int,
        typer.Option(min=1, help="Number of quality-filtered documents to persist."),
    ] = 5000,
    manifest_path: Annotated[
        Path,
        typer.Option(help="Raw-text-free selected-document manifest."),
    ] = Path("data/processed/stage1_manifest.jsonl"),
    report_path: Annotated[
        Path,
        typer.Option(help="Machine-readable ingestion report."),
    ] = Path("data/processed/stage1_ingestion_report.json"),
) -> None:
    """Select, chunk, validate, and persist textbook documents in PostgreSQL."""

    settings = _load_settings_or_exit()
    with managed_db_engine(settings) as engine:
        report = ingest_postgres(
            engine,
            dataset_root,
            target_documents=target_documents,
            manifest_path=manifest_path,
        )
        write_ingestion_report(report_path, report)
        typer.echo(json.dumps(asdict(report), ensure_ascii=False))


@data_app.command("index-milvus")
def index_milvus_command(
    batch_size: Annotated[
        int,
        typer.Option(min=1, max=128, help="Embedding and upsert batch size."),
    ] = 16,
    max_chunks: Annotated[
        int | None,
        typer.Option(min=1, help="Optional bounded smoke-test chunk count."),
    ] = None,
) -> None:
    """Embed pending PostgreSQL chunks and upsert them into Milvus Lite."""

    settings = _load_settings_or_exit()
    with managed_db_engine(settings) as engine:
        count = index_pending_chunks(
            engine,
            milvus_uri=settings.milvus_uri,
            batch_size=batch_size,
            max_chunks=max_chunks,
        )
        typer.echo(f"Indexed {count} chunks into Milvus.")


@data_app.command("migrate-hybrid-milvus")
def migrate_hybrid_milvus_command(
    batch_size: Annotated[
        int,
        typer.Option(min=1, max=1000, help="Dense-vector reuse and BM25 upsert batch size."),
    ] = 256,
    max_chunks: Annotated[
        int | None,
        typer.Option(min=1, help="Optional bounded smoke-test chunk count."),
    ] = None,
) -> None:
    """Build the native Dense plus BM25 collection from authoritative source data."""

    settings = _load_settings_or_exit()
    with managed_db_engine(settings) as engine:
        count = migrate_dense_to_hybrid(
            engine,
            milvus_uri=settings.milvus_uri,
            batch_size=batch_size,
            max_chunks=max_chunks,
        )
        typer.echo(f"Migrated {count} chunks into the native hybrid Milvus collection.")


def _case_retriever(
    service: RetrievalService,
    mode: RetrievalMode,
) -> Retriever:
    def retrieve_case(case: EvidenceCase, top_k: int) -> list[RetrievedChunk]:
        return service.retrieve(
            case.question,
            top_k=top_k,
            domain=case.domain,
            primary_subject=case.primary_subject,
            mode=mode,
        )

    return retrieve_case


@eval_app.command("retrieval")
def evaluate_retrieval_command(
    queries_path: Annotated[
        Path,
        typer.Option(help="Versioned StudyPilot evidence-case queries JSONL."),
    ] = Path("eval/retrieval/studypilot_v1_queries.jsonl"),
    qrels_path: Annotated[
        Path,
        typer.Option(help="Reviewed graded qrels JSONL."),
    ] = Path("eval/retrieval/studypilot_v1_qrels.jsonl"),
    output_path: Annotated[
        Path,
        typer.Option(help="Ignored detailed evaluation run output."),
    ] = Path("data/processed/stage2_retrieval_eval.json"),
) -> None:
    """Compare BM25, Dense, Hybrid, and Hybrid plus reranker on fixed qrels."""

    settings = _load_settings_or_exit()
    cases = load_evidence_cases(queries_path)
    qrels = load_qrels(qrels_path)
    with managed_db_engine(settings) as engine:
        embedder = SentenceTransformerEmbedder()
        searcher = MilvusHybridSearcher(settings.milvus_uri)
        repository = PostgresChunkRepository(engine)
        baseline = RetrievalService(
            embedder=embedder,
            vector_searcher=searcher,
            chunk_repository=repository,
        )
        reranked = RetrievalService(
            embedder=embedder,
            vector_searcher=searcher,
            chunk_repository=repository,
            reranker=CrossEncoderReranker(),
        )
        systems = [
            ("bm25", baseline, RetrievalMode.LEXICAL),
            ("dense", baseline, RetrievalMode.DENSE),
            ("hybrid", baseline, RetrievalMode.HYBRID),
            ("hybrid_reranker", reranked, RetrievalMode.HYBRID),
        ]
        reports = [
            evaluate_system(
                name,
                cases,
                qrels,
                _case_retriever(service, mode),
                top_k=10,
            )
            for name, service, mode in systems
        ]
        write_reports(output_path, reports)
        summary = [
            {
                "system": report.system,
                "query_count": report.query_count,
                "metrics": report.metrics,
                "latency_ms": report.latency_ms,
            }
            for report in reports
        ]
        typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@eval_app.command("rag")
def evaluate_rag_command(
    cases_path: Annotated[
        Path,
        typer.Option(help="Versioned Agentic RAG evaluation cases JSONL."),
    ] = Path("eval/rag/studypilot_rag_v1_cases.jsonl"),
    output_path: Annotated[
        Path,
        typer.Option(help="Ignored detailed Agentic RAG evaluation output."),
    ] = Path("data/processed/stage3_rag_eval.json"),
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Optional bounded number of cases for a paid smoke test."),
    ] = None,
    offset: Annotated[
        int,
        typer.Option(min=0, help="Zero-based case offset for resumable paid evaluation shards."),
    ] = 0,
    judge: Annotated[
        bool,
        typer.Option("--judge/--no-judge", help="Run the paid structured Qwen answer judge."),
    ] = True,
) -> None:
    """Evaluate live Agentic RAG outcomes, citations, temporal behavior, and answers."""

    settings = _load_settings_or_exit()
    cases = load_rag_cases(cases_path)
    cases = cases[offset:]
    if limit is not None:
        cases = cases[:limit]
    if not cases:
        typer.echo("No RAG evaluation cases selected.", err=True)
        raise typer.Exit(code=2)
    with managed_db_engine(settings) as engine:
        generation_model = QwenOpenAICompatibleModel(settings)
        judge_model = QwenOpenAICompatibleModel(settings) if judge else None
        report = evaluate_rag(
            benchmark=cases_path.stem,
            cases=cases,
            agent=build_live_rag_agent(settings, engine, model=generation_model),
            chunk_repository=PostgresChunkRepository(engine),
            judge_model=judge_model,
            usage_providers=[
                generation_model,
                *([judge_model] if judge_model is not None else []),
            ],
        )
        write_rag_report(output_path, report)
        typer.echo(
            json.dumps(
                {
                    "benchmark": report.benchmark,
                    "case_count": report.case_count,
                    "judge_enabled": report.judge_enabled,
                    "metrics": report.metrics,
                    "output_path": str(output_path),
                },
                ensure_ascii=False,
                indent=2,
            )
        )


@eval_app.command("rag-stability")
def evaluate_rag_stability_command(
    cases_path: Annotated[
        Path,
        typer.Option(help="Versioned RAG stability cases JSONL."),
    ] = Path("eval/rag/studypilot_rag_stability_v1_cases.jsonl"),
    output_path: Annotated[
        Path,
        typer.Option(help="Ignored detailed RAG stability output."),
    ] = Path("data/processed/stage6_rag_stability.json"),
    repetitions: Annotated[
        int,
        typer.Option(min=2, max=10, help="Independent runs per frozen case."),
    ] = 3,
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Optional bounded number of paid stability cases."),
    ] = None,
    offset: Annotated[
        int,
        typer.Option(min=0, help="Zero-based case offset."),
    ] = 0,
) -> None:
    """Measure repeated Agentic RAG outcome stability without masking false negatives."""

    settings = _load_settings_or_exit()
    cases = load_rag_cases(cases_path)[offset:]
    if limit is not None:
        cases = cases[:limit]
    if not cases:
        typer.echo("No RAG stability cases selected.", err=True)
        raise typer.Exit(code=2)
    with managed_db_engine(settings) as engine:
        model = QwenOpenAICompatibleModel(settings)
        report = evaluate_rag_stability(
            benchmark=cases_path.stem,
            cases=cases,
            repetitions=repetitions,
            agent=build_live_rag_agent(settings, engine, model=model),
            chunk_repository=PostgresChunkRepository(engine),
            usage_providers=[model],
        )
        write_rag_stability_report(output_path, report)
        typer.echo(
            json.dumps(
                {
                    "benchmark": report.benchmark,
                    "case_count": report.case_count,
                    "repetitions": report.repetitions,
                    "total_runs": report.total_runs,
                    "metrics": report.metrics,
                    "cases": [
                        {
                            "case_id": item.case_id,
                            "status_counts": item.status_counts,
                            "expected_outcome_rate": item.expected_outcome_rate,
                            "status_consistent": item.status_consistent,
                        }
                        for item in report.cases
                    ],
                    "output_path": str(output_path),
                },
                ensure_ascii=False,
                indent=2,
            )
        )


@eval_app.command("memory")
def evaluate_memory_command(
    cases_path: Annotated[
        Path,
        typer.Option(help="Versioned multi-turn memory evaluation cases JSONL."),
    ] = Path("eval/memory/studypilot_memory_v1_cases.jsonl"),
    output_path: Annotated[
        Path,
        typer.Option(help="Ignored detailed memory evaluation output."),
    ] = Path("data/processed/stage4_memory_eval.json"),
    limit: Annotated[
        int | None,
        typer.Option(min=1, help="Optional bounded number of live cases."),
    ] = None,
    offset: Annotated[
        int,
        typer.Option(min=0, help="Zero-based case offset for resumable live shards."),
    ] = 0,
    live: Annotated[
        bool,
        typer.Option("--live", help="Call Qwen and real local stores; otherwise precheck only."),
    ] = False,
) -> None:
    """Precheck or run isolated multi-turn memory and personalization scenarios."""

    cases = load_memory_cases(cases_path)[offset:]
    if limit is not None:
        cases = cases[:limit]
    if not cases:
        typer.echo("No memory evaluation cases selected.", err=True)
        raise typer.Exit(code=2)
    if not live:
        typer.echo(
            json.dumps(
                {
                    "benchmark": cases_path.stem,
                    "mode": "precheck",
                    "case_count": len(cases),
                    "case_ids": [case.case_id for case in cases],
                    "review_statuses": sorted({case.review_status.value for case in cases}),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    settings = _load_settings_or_exit()
    runtime_dir = Path("data/processed") / f"memory_eval_runtime_{uuid4()}"
    runtime_dir.mkdir(parents=True, exist_ok=False)
    eval_settings = settings.model_copy(
        update={"memory_history_path": runtime_dir / "mem0_history.db"}
    )
    try:
        with managed_db_engine(eval_settings) as engine:
            model = QwenOpenAICompatibleModel(eval_settings)

            async def run_live_evaluation() -> MemoryEvaluationReport:
                usage_before = model.usage_snapshot()
                async with live_learning_runtime(eval_settings, engine, model=model) as runtime:
                    return await evaluate_memory(
                        benchmark=cases_path.stem,
                        cases=cases,
                        target=LiveMemoryEvaluationTarget(runtime),
                        usage_before=usage_before,
                        usage_after=model.usage_snapshot,
                    )

            report = asyncio.run(run_live_evaluation())
            write_memory_report(output_path, report)
            typer.echo(
                json.dumps(
                    {
                        "benchmark": report.benchmark,
                        "mode": "live",
                        "case_count": report.case_count,
                        "metrics": report.metrics,
                        "usage": asdict(report.usage) if report.usage is not None else None,
                        "output_path": str(output_path),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            if report.metrics.get("cleanup_failure_rate", 0) > 0:
                raise typer.Exit(code=1)
    finally:
        if runtime_dir.exists():
            shutil.rmtree(runtime_dir)


@app.command()
def retrieve(
    question: Annotated[str, typer.Argument(help="Natural-language retrieval query.")],
    top_k: Annotated[
        int,
        typer.Option("--top-k", min=1, max=50, help="Number of final chunks to return."),
    ] = 5,
    domain: Annotated[
        str | None,
        typer.Option(help="Optional broad-domain filter, for example: stem."),
    ] = None,
    subject: Annotated[
        str | None,
        typer.Option(help="Optional primary-subject filter, for example: machine_learning."),
    ] = None,
    mode: Annotated[
        RetrievalMode,
        typer.Option(help="Candidate retrieval strategy: dense, lexical, or hybrid."),
    ] = RetrievalMode.HYBRID,
    rerank: Annotated[
        bool,
        typer.Option("--rerank/--no-rerank", help="Apply the local cross-encoder reranker."),
    ] = True,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Render full results as JSON."),
    ] = False,
    full_text: Annotated[
        bool,
        typer.Option("--full-text", help="Print complete chunk text instead of a preview."),
    ] = False,
) -> None:
    """Retrieve source chunks without calling an LLM."""

    settings = _load_settings_or_exit()
    with managed_db_engine(settings) as engine:
        use_dense = mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID)
        service = RetrievalService(
            embedder=SentenceTransformerEmbedder() if use_dense else None,
            vector_searcher=MilvusHybridSearcher(settings.milvus_uri),
            chunk_repository=PostgresChunkRepository(engine),
            reranker=CrossEncoderReranker() if rerank else None,
        )
        try:
            results = service.retrieve(
                question,
                top_k=top_k,
                domain=domain,
                primary_subject=subject,
                mode=mode,
            )
        except ValueError as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from None

        if as_json:
            typer.echo(
                json.dumps(
                    [asdict(result) for result in results],
                    ensure_ascii=False,
                    default=_json_default,
                )
            )
            return

        typer.echo(f"Query: {question.strip()}")
        typer.echo(f"Mode: {mode.value} rerank={'on' if rerank else 'off'}")
        typer.echo(f"Results: {len(results)}")
        for result in results:
            section = " > ".join(result.section_path) or "(root)"
            typer.echo("")
            typer.echo(
                f"#{result.rank} score={result.score:.6f} "
                f"subject={result.primary_subject} type={result.content_type}"
            )
            component_scores = [
                f"dense={result.dense_score:.6f}" if result.dense_score is not None else None,
                (
                    f"lexical={result.lexical_score:.6f}"
                    if result.lexical_score is not None
                    else None
                ),
                f"rrf={result.fusion_score:.6f}" if result.fusion_score is not None else None,
                (
                    f"reranker={result.reranker_score:.6f}"
                    if result.reranker_score is not None
                    else None
                ),
            ]
            typer.echo("scores: " + " ".join(score for score in component_scores if score))
            typer.echo(f"title: {result.title or '(untitled)'}")
            typer.echo(f"section: {section}")
            typer.echo(f"chunk_id: {result.chunk_id}")
            typer.echo(f"document_id: {result.document_id}")
            typer.echo("text:" if full_text else "text preview:")
            typer.echo(result.chunk_text.strip() if full_text else _text_preview(result.chunk_text))


@rag_app.command("ask")
def rag_ask(
    question: Annotated[str, typer.Argument(help="Textbook-grounded question.")],
    subject: Annotated[
        str | None,
        typer.Option(help="Optional primary-subject filter."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Render the structured RAG result as JSON."),
    ] = False,
) -> None:
    """Run one stateless Agentic RAG request using local evidence and Qwen."""

    settings = _load_settings_or_exit()
    try:
        request = RAGRequest(question=question, primary_subject=subject)  # type: ignore[arg-type]
    except ValidationError as error:
        typer.echo(f"Invalid RAG request: {error.errors()[0]['msg']}", err=True)
        raise typer.Exit(code=2) from None

    with managed_db_engine(settings) as engine:
        try:
            result = build_live_rag_agent(settings, engine).invoke(request)
        except ValueError as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from None

        if as_json:
            typer.echo(result.model_dump_json())
        else:
            typer.echo(f"Status: {result.status.value}")
            typer.echo(f"Temporal status: {result.temporal_status.value}")
            if result.answer:
                typer.echo("")
                typer.echo(result.answer)
            if result.citations:
                typer.echo("")
                typer.echo("Citations:")
                for citation in result.citations:
                    section = " > ".join(citation.section_path) or "(root)"
                    typer.echo(
                        f"[{citation.alias}] {citation.title or '(untitled)'} | "
                        f"{section} | chunk_id={citation.chunk_id}"
                    )
            if result.freshness_notes:
                typer.echo("")
                typer.echo("Freshness notes:")
                for note in result.freshness_notes:
                    typer.echo(f"- {note}")
            if result.status is not RAGStatus.GROUNDED:
                error_code = result.error_code.value if result.error_code else "none"
                typer.echo(f"Error code: {error_code}")


@user_app.command("create")
def user_create(
    user_id: Annotated[
        str | None,
        typer.Option(help="Optional caller-supplied UUID; generated when omitted."),
    ] = None,
) -> None:
    """Create or idempotently confirm one stable learner identity."""

    settings = _load_settings_or_exit()
    with managed_db_engine(settings) as engine:
        try:
            created = PostgresIdentityRepository(engine).create_user(user_id)
        except ValueError as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from None
        typer.echo(created)


@agent_app.command("ask")
def learning_agent_ask(
    message: Annotated[str, typer.Argument(help="Current user request for the ReAct Agent.")],
    user_id: Annotated[str, typer.Option(help="Existing learner UUID.")],
    run_id: Annotated[
        str | None,
        typer.Option(help="Existing run UUID to resume; generated when omitted."),
    ] = None,
    subject: Annotated[
        str | None,
        typer.Option(help="Optional textbook primary-subject filter."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Render the structured Learning Agent result."),
    ] = False,
) -> None:
    """Run or resume one memory-aware, bounded ReAct learning session."""

    settings = _load_settings_or_exit()
    effective_run_id = run_id or str(uuid4())
    try:
        request = LearningRequest(
            user_id=user_id,
            run_id=effective_run_id,
            message=message,
            primary_subject=subject,  # type: ignore[arg-type]
        )
    except ValidationError as error:
        typer.echo(f"Invalid Learning Agent request: {error.errors()[0]['msg']}", err=True)
        raise typer.Exit(code=2) from None
    with managed_db_engine(settings) as engine:

        async def invoke() -> LearningResponse:
            async with live_learning_agent(settings, engine) as agent:
                return await agent.ainvoke(request)

        try:
            result = asyncio.run(invoke())
            if as_json:
                typer.echo(result.model_dump_json())
                return
            typer.echo(f"Run ID: {effective_run_id}")
            typer.echo(result.answer)
            for citation in result.citations:
                typer.echo(
                    f"[{citation.alias}] {citation.title or '(untitled)'} | {citation.chunk_id}"
                )
            for candidate in result.pending_confirmations:
                typer.echo(f"Pending memory {candidate.candidate_id}: {candidate.proposed_content}")
        except ValueError as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(code=2) from None
        except TimeoutError:
            typer.echo(
                f"Learning Agent exceeded {settings.learning_agent_timeout_seconds:g} seconds; "
                f"resume with run ID {effective_run_id}.",
                err=True,
            )
            raise typer.Exit(code=1) from None
