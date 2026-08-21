from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from typing import Annotated

import typer
from alembic import command
from alembic.config import Config
from pydantic import ValidationError

from studypilot.config import Settings, get_settings
from studypilot.db.session import create_db_engine
from studypilot.evaluation.rag import evaluate_rag, load_rag_cases, write_rag_report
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
app.add_typer(db_app, name="db")
app.add_typer(data_app, name="data")
app.add_typer(eval_app, name="eval")
app.add_typer(rag_app, name="rag")

_DEFAULT_TEXT_PREVIEW_CHARS = 700


def _json_default(value: object) -> str:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _text_preview(text: str, *, max_chars: int = _DEFAULT_TEXT_PREVIEW_CHARS) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return normalized
    return f"{normalized[:max_chars].rstrip()}..."


def _load_settings_or_exit() -> Settings:
    try:
        return get_settings()
    except ValidationError:
        typer.echo(
            "Configuration is invalid or incomplete. Copy .env.example to .env and review it.",
            err=True,
        )
        raise typer.Exit(code=2) from None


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
    engine = create_db_engine(settings)
    try:
        report = ingest_postgres(
            engine,
            dataset_root,
            target_documents=target_documents,
            manifest_path=manifest_path,
        )
        write_ingestion_report(report_path, report)
        typer.echo(json.dumps(asdict(report), ensure_ascii=False))
    finally:
        engine.dispose()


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
    engine = create_db_engine(settings)
    try:
        count = index_pending_chunks(
            engine,
            milvus_uri=settings.milvus_uri,
            batch_size=batch_size,
            max_chunks=max_chunks,
        )
        typer.echo(f"Indexed {count} chunks into Milvus.")
    finally:
        engine.dispose()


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
    engine = create_db_engine(settings)
    try:
        count = migrate_dense_to_hybrid(
            engine,
            milvus_uri=settings.milvus_uri,
            batch_size=batch_size,
            max_chunks=max_chunks,
        )
        typer.echo(f"Migrated {count} chunks into the native hybrid Milvus collection.")
    finally:
        engine.dispose()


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
    engine = create_db_engine(settings)
    try:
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
    finally:
        engine.dispose()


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
    engine = create_db_engine(settings)
    try:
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
    finally:
        engine.dispose()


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
    engine = create_db_engine(settings)
    try:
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
    finally:
        engine.dispose()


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

    engine = create_db_engine(settings)
    try:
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
    finally:
        engine.dispose()
