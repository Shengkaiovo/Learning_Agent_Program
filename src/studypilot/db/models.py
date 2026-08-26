from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from studypilot.db.base import Base


class DatasetVersion(Base):
    """One immutable upstream dataset snapshot."""

    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint("dataset_name", "revision", name="uq_dataset_revision"),
        CheckConstraint(
            "status IN ('downloaded', 'verified', 'processing', 'ready', 'failed')",
            name="ck_dataset_status",
        ),
    )

    dataset_version_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_name: Mapped[str] = mapped_column(String(200), nullable=False)
    revision: Mapped[str] = mapped_column(String(100), nullable=False)
    license: Mapped[str | None] = mapped_column(String(100))
    upstream_url: Mapped[str | None] = mapped_column(Text)
    local_path: Mapped[str] = mapped_column(Text, nullable=False)
    total_files: Mapped[int | None] = mapped_column(Integer)
    total_rows: Mapped[int | None] = mapped_column(BigInteger)
    total_bytes: Mapped[int | None] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    downloaded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    documents: Mapped[list[KnowledgeDocument]] = relationship(back_populates="dataset_version")


class Subject(Base):
    """Controlled primary-subject vocabulary used by PostgreSQL and Milvus."""

    __tablename__ = "subjects"
    __table_args__ = (
        CheckConstraint(
            "domain IN ('stem', 'humanities', 'social_science', 'other')",
            name="ck_subject_domain",
        ),
    )

    subject_id: Mapped[int] = mapped_column(SmallInteger, Identity(start=1), primary_key=True)
    domain: Mapped[str] = mapped_column(String(50), nullable=False)
    subject_code: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    display_name: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    chunks: Mapped[list[KnowledgeChunk]] = relationship(back_populates="primary_subject")


class KnowledgeDocument(Base):
    """Complete source article retained independently of all derived chunks."""

    __tablename__ = "knowledge_documents"
    __table_args__ = (
        UniqueConstraint(
            "dataset_version_id",
            "source_shard",
            "source_row_index",
            name="uq_document_source_row",
        ),
        CheckConstraint(
            "quality_status IN ('candidate', 'accepted', 'review_required', 'rejected')",
            name="ck_document_quality",
        ),
        CheckConstraint(
            "parse_status IN ('pending', 'parsed', 'partial', 'failed')",
            name="ck_document_parse",
        ),
        Index("ix_documents_dataset", "dataset_version_id"),
        Index("ix_documents_source", "source_name"),
        Index("ix_documents_quality", "quality_status"),
    )

    document_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_version_id: Mapped[str] = mapped_column(
        ForeignKey("dataset_versions.dataset_version_id"), nullable=False
    )
    source_name: Mapped[str] = mapped_column(String(200), nullable=False)
    source_shard: Mapped[str] = mapped_column(String(100), nullable=False)
    source_row_index: Mapped[int] = mapped_column(BigInteger, nullable=False)
    title: Mapped[str | None] = mapped_column(Text)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    raw_text_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    quality_status: Mapped[str] = mapped_column(String(30), nullable=False)
    rejection_reason: Mapped[str | None] = mapped_column(String(100))
    parse_status: Mapped[str] = mapped_column(String(30), nullable=False)
    attributes: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    dataset_version: Mapped[DatasetVersion] = relationship(back_populates="documents")
    chunks: Mapped[list[KnowledgeChunk]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class KnowledgeChunk(Base):
    """A stable, source-traceable retrieval unit derived from one document."""

    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "chunk_index", "chunker_version", name="uq_document_chunk_version"
        ),
        CheckConstraint(
            "content_type IN "
            "('prose', 'qa', 'multiple_choice', 'table', 'code', 'formula', 'mixed')",
            name="ck_chunk_type",
        ),
        CheckConstraint("start_char >= 0 AND end_char > start_char", name="ck_chunk_offsets"),
        CheckConstraint("token_count > 0", name="ck_chunk_token_count"),
        CheckConstraint(
            "index_status IN ('pending', 'indexed', 'failed')",
            name="ck_chunk_index_status",
        ),
        Index("ix_chunks_document", "document_id"),
        Index("ix_chunks_subject", "primary_subject_id"),
        Index("ix_chunks_index_status", "index_status"),
        Index(
            "ix_chunks_pending",
            "chunk_id",
            postgresql_where=text("index_status IN ('pending', 'failed')"),
        ),
        Index(
            "ix_chunks_pending_length",
            "token_count",
            "chunk_id",
            postgresql_where=text("index_status IN ('pending', 'failed')"),
        ),
    )

    chunk_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("knowledge_documents.document_id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    section_path: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False, default=list)
    topic: Mapped[str | None] = mapped_column(String(100))
    content_type: Mapped[str] = mapped_column(String(30), nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', coalesce(chunk_text, ''))", persisted=True),
        nullable=False,
    )
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    primary_subject_id: Mapped[int] = mapped_column(
        ForeignKey("subjects.subject_id"), nullable=False
    )
    chunk_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    chunker_version: Mapped[str] = mapped_column(String(50), nullable=False)
    index_status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    index_error: Mapped[str | None] = mapped_column(Text)
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attributes: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    document: Mapped[KnowledgeDocument] = relationship(back_populates="chunks")
    primary_subject: Mapped[Subject] = relationship(back_populates="chunks")


class LearnerUser(Base):
    """One stable learner identity; display names never serve as ownership keys."""

    __tablename__ = "learner_users"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'disabled', 'deleted')", name="ck_learner_user_status"
        ),
    )

    user_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class AgentRun(Base):
    """A user-owned temporary ReAct run, also used as the LangGraph thread ID."""

    __tablename__ = "agent_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'completed', 'failed', 'cancelled')",
            name="ck_agent_run_status",
        ),
        Index("ix_agent_runs_user", "user_id", "started_at"),
    )

    run_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        ForeignKey("learner_users.user_id", ondelete="CASCADE"), nullable=False
    )
    agent_id: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="running")
    error_code: Mapped[str | None] = mapped_column(String(100))
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class MemoryRecord(Base):
    """Canonical user-owned memory; Mem0/Milvus is its semantic index."""

    __tablename__ = "memory_records"
    __table_args__ = (
        CheckConstraint("memory_scope IN ('session', 'long_term')", name="ck_memory_record_scope"),
        CheckConstraint(
            "memory_type IN ('profile', 'preference', 'learning_goal', "
            "'self_reported_gap', 'learning_event', 'session_summary')",
            name="ck_memory_record_type",
        ),
        CheckConstraint(
            "status IN ('index_pending', 'active', 'needs_review', 'superseded', "
            "'expired', 'deleted', 'index_failed')",
            name="ck_memory_record_status",
        ),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_memory_confidence"),
        CheckConstraint("importance >= 0 AND importance <= 1", name="ck_memory_importance"),
        Index("ix_memory_records_user_status", "user_id", "status"),
        Index("ix_memory_records_expiry", "expires_at"),
        Index("ix_memory_records_mem0_id", "mem0_id", unique=True),
    )

    memory_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    mem0_id: Mapped[str | None] = mapped_column(String(100))
    user_id: Mapped[str] = mapped_column(
        ForeignKey("learner_users.user_id", ondelete="CASCADE"), nullable=False
    )
    run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.run_id", ondelete="SET NULL"))
    agent_id: Mapped[str] = mapped_column(String(100), nullable=False)
    memory_scope: Mapped[str] = mapped_column(String(20), nullable=False)
    memory_type: Mapped[str] = mapped_column(String(30), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    subject: Mapped[str | None] = mapped_column(String(100))
    topic: Mapped[str | None] = mapped_column(String(100))
    scene: Mapped[str | None] = mapped_column(String(100))
    source: Mapped[str] = mapped_column(String(50), nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="index_pending")
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    importance: Mapped[float] = mapped_column(Float, nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attributes: Mapped[dict[str, object]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class MemoryCandidate(Base):
    """Unconfirmed memory candidate that is deliberately absent from Milvus."""

    __tablename__ = "memory_candidates"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'confirmed', 'corrected', 'rejected', 'expired')",
            name="ck_memory_candidate_status",
        ),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_candidate_confidence"),
        UniqueConstraint("user_id", "content_fingerprint", name="uq_candidate_fingerprint"),
        Index("ix_memory_candidates_user_status", "user_id", "status"),
        Index("ix_memory_candidates_expiry", "expires_at"),
    )

    candidate_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        ForeignKey("learner_users.user_id", ondelete="CASCADE"), nullable=False
    )
    run_id: Mapped[str] = mapped_column(
        ForeignKey("agent_runs.run_id", ondelete="CASCADE"), nullable=False
    )
    agent_id: Mapped[str] = mapped_column(String(100), nullable=False)
    proposed_type: Mapped[str] = mapped_column(String(30), nullable=False)
    proposed_content: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_quote: Mapped[str] = mapped_column(Text, nullable=False)
    reason_for_confirmation: Mapped[str] = mapped_column(Text, nullable=False)
    content_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class MemoryOperation(Base):
    """Idempotency and compensation ledger for external Mem0 side effects."""

    __tablename__ = "memory_operations"
    __table_args__ = (
        CheckConstraint(
            "operation_type IN ('add', 'update', 'delete')", name="ck_memory_operation_type"
        ),
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')",
            name="ck_memory_operation_status",
        ),
        Index("ix_memory_operations_user", "user_id", "created_at"),
    )

    operation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        ForeignKey("learner_users.user_id", ondelete="CASCADE"), nullable=False
    )
    run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.run_id", ondelete="SET NULL"))
    memory_id: Mapped[str | None] = mapped_column(
        ForeignKey("memory_records.memory_id", ondelete="SET NULL")
    )
    agent_id: Mapped[str] = mapped_column(String(100), nullable=False)
    operation_type: Mapped[str] = mapped_column(String(20), nullable=False)
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error_detail: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class LearningGoal(Base):
    """A user-confirmed learning objective; Mem0 only mirrors its summary."""

    __tablename__ = "learning_goals"
    __table_args__ = (
        CheckConstraint(
            "status IN ('draft', 'pending_confirmation', 'active', 'paused', "
            "'completed', 'cancelled')",
            name="ck_learning_goal_status",
        ),
        CheckConstraint("weekly_minutes > 0", name="ck_learning_goal_weekly_minutes"),
        CheckConstraint("preferred_session_minutes > 0", name="ck_learning_goal_session_minutes"),
        CheckConstraint(
            "memory_sync_status IN ('pending', 'synced', 'failed', 'not_required')",
            name="ck_learning_goal_memory_sync",
        ),
        Index("ix_learning_goals_user_status", "user_id", "status"),
    )

    goal_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        ForeignKey("learner_users.user_id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    subject: Mapped[str] = mapped_column(String(100), nullable=False)
    target_outcome: Mapped[str] = mapped_column(Text, nullable=False)
    current_background: Mapped[str | None] = mapped_column(Text)
    deadline: Mapped[date] = mapped_column(Date, nullable=False)
    weekly_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    preferred_session_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    priority: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=3)
    constraints: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False, default=dict)
    memory_sync_status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class LearningConcept(Base):
    """Controlled, versioned learning concept available to deterministic plans."""

    __tablename__ = "learning_concepts"
    __table_args__ = (
        CheckConstraint("difficulty BETWEEN 1 AND 5", name="ck_learning_concept_difficulty"),
        CheckConstraint("estimated_minutes > 0", name="ck_learning_concept_minutes"),
        CheckConstraint("status IN ('active', 'deprecated')", name="ck_learning_concept_status"),
        Index("ix_learning_concepts_subject", "subject", "status"),
    )

    concept_id: Mapped[str] = mapped_column(String(100), primary_key=True)
    subject: Mapped[str] = mapped_column(String(100), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    difficulty: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    estimated_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    version: Mapped[str] = mapped_column(String(30), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class LearningConceptEdge(Base):
    """Directed prerequisite and grouping relation between controlled concepts."""

    __tablename__ = "learning_concept_edges"
    __table_args__ = (
        CheckConstraint(
            "relation_type IN ('prerequisite', 'related', 'part_of')",
            name="ck_learning_concept_edge_relation",
        ),
        CheckConstraint("weight > 0 AND weight <= 1", name="ck_learning_concept_edge_weight"),
    )

    parent_concept_id: Mapped[str] = mapped_column(
        ForeignKey("learning_concepts.concept_id", ondelete="CASCADE"), primary_key=True
    )
    child_concept_id: Mapped[str] = mapped_column(
        ForeignKey("learning_concepts.concept_id", ondelete="CASCADE"), primary_key=True
    )
    relation_type: Mapped[str] = mapped_column(String(30), primary_key=True)
    weight: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)


class LearnerSelfAssessment(Base):
    """One versioned self-report, deliberately distinct from measured mastery."""

    __tablename__ = "learner_self_assessments"
    __table_args__ = (
        CheckConstraint("overall_level BETWEEN 0 AND 4", name="ck_self_assessment_level"),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1", name="ck_self_assessment_confidence"
        ),
        CheckConstraint(
            "status IN ('active', 'superseded', 'expired')",
            name="ck_self_assessment_status",
        ),
        Index("ix_self_assessments_user_goal", "user_id", "goal_id", "status"),
    )

    assessment_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        ForeignKey("learner_users.user_id", ondelete="CASCADE"), nullable=False
    )
    goal_id: Mapped[str] = mapped_column(
        ForeignKey("learning_goals.goal_id", ondelete="CASCADE"), nullable=False
    )
    subject: Mapped[str] = mapped_column(String(100), nullable=False)
    overall_level: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    practical_experience: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    superseded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class LearnerSelfAssessmentItem(Base):
    """A self-reported level for one controlled concept."""

    __tablename__ = "learner_self_assessment_items"
    __table_args__ = (
        CheckConstraint("self_reported_level BETWEEN 0 AND 4", name="ck_assessment_item_level"),
        CheckConstraint(
            "confidence >= 0 AND confidence <= 1", name="ck_assessment_item_confidence"
        ),
        UniqueConstraint("assessment_id", "concept_id", name="uq_assessment_concept"),
    )

    assessment_item_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    assessment_id: Mapped[str] = mapped_column(
        ForeignKey("learner_self_assessments.assessment_id", ondelete="CASCADE"), nullable=False
    )
    concept_id: Mapped[str] = mapped_column(
        ForeignKey("learning_concepts.concept_id"), nullable=False
    )
    self_reported_level: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    evidence_note: Mapped[str | None] = mapped_column(Text)
    source_quote: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class StudyPlan(Base):
    """An immutable-version learning plan generated from a goal and self-report."""

    __tablename__ = "study_plans"
    __table_args__ = (
        CheckConstraint(
            "status IN ('draft', 'pending_confirmation', 'active', 'paused', "
            "'completed', 'superseded', 'cancelled')",
            name="ck_study_plan_status",
        ),
        CheckConstraint("version > 0", name="ck_study_plan_version"),
        CheckConstraint("total_estimated_minutes > 0", name="ck_study_plan_minutes"),
        UniqueConstraint("goal_id", "version", name="uq_study_plan_goal_version"),
        Index("ix_study_plans_user_status", "user_id", "status"),
    )

    plan_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    goal_id: Mapped[str] = mapped_column(
        ForeignKey("learning_goals.goal_id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        ForeignKey("learner_users.user_id", ondelete="CASCADE"), nullable=False
    )
    assessment_id: Mapped[str] = mapped_column(
        ForeignKey("learner_self_assessments.assessment_id"), nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    generation_source: Mapped[str] = mapped_column(String(50), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(50), nullable=False)
    input_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    total_estimated_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    target_end_date: Mapped[date] = mapped_column(Date, nullable=False)
    supersedes_plan_id: Mapped[str | None] = mapped_column(
        ForeignKey("study_plans.plan_id", ondelete="SET NULL")
    )
    assumptions: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class StudyPlanItem(Base):
    """One concept-level item in an immutable plan version."""

    __tablename__ = "study_plan_items"
    __table_args__ = (
        CheckConstraint("sequence > 0", name="ck_study_plan_item_sequence"),
        CheckConstraint("estimated_minutes > 0", name="ck_study_plan_item_minutes"),
        CheckConstraint(
            "status IN ('not_started', 'in_progress', 'completed', 'skipped', "
            "'blocked', 'cancelled')",
            name="ck_study_plan_item_status",
        ),
        UniqueConstraint("plan_id", "sequence", name="uq_study_plan_item_sequence"),
        UniqueConstraint("plan_id", "concept_id", name="uq_study_plan_item_concept"),
        Index("ix_study_plan_items_plan_status", "plan_id", "status"),
    )

    plan_item_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    plan_id: Mapped[str] = mapped_column(
        ForeignKey("study_plans.plan_id", ondelete="CASCADE"), nullable=False
    )
    concept_id: Mapped[str] = mapped_column(
        ForeignKey("learning_concepts.concept_id"), nullable=False
    )
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    learning_objective: Mapped[str] = mapped_column(Text, nullable=False)
    estimated_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    scheduled_date: Mapped[date] = mapped_column(Date, nullable=False)
    status: Mapped[str] = mapped_column(String(30), nullable=False, default="not_started")
    completion_criteria: Mapped[str] = mapped_column(Text, nullable=False)
    resource_query: Mapped[str] = mapped_column(Text, nullable=False)
    strategy: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class LearningProgressEvent(Base):
    """Append-only evidence for explicit learner progress changes."""

    __tablename__ = "learning_progress_events"
    __table_args__ = (
        CheckConstraint(
            "event_type IN ('started', 'completed', 'skipped', 'blocked', "
            "'rescheduled', 'user_feedback', 'plan_revised')",
            name="ck_learning_progress_event_type",
        ),
        Index("ix_learning_progress_user_created", "user_id", "created_at"),
    )

    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        ForeignKey("learner_users.user_id", ondelete="CASCADE"), nullable=False
    )
    goal_id: Mapped[str] = mapped_column(
        ForeignKey("learning_goals.goal_id", ondelete="CASCADE"), nullable=False
    )
    plan_id: Mapped[str] = mapped_column(
        ForeignKey("study_plans.plan_id", ondelete="CASCADE"), nullable=False
    )
    plan_item_id: Mapped[str | None] = mapped_column(
        ForeignKey("study_plan_items.plan_item_id", ondelete="CASCADE")
    )
    event_type: Mapped[str] = mapped_column(String(30), nullable=False)
    source: Mapped[str] = mapped_column(String(50), nullable=False)
    event_data: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class LearningSession(Base):
    """One bounded attempt to execute a canonical study-plan item."""

    __tablename__ = "learning_sessions"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'completed', 'blocked', 'abandoned')",
            name="ck_learning_session_status",
        ),
        Index("ix_learning_sessions_user_started", "user_id", "started_at"),
        Index(
            "uq_learning_sessions_user_active",
            "user_id",
            unique=True,
            postgresql_where=text("status = 'active'"),
        ),
    )

    session_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        ForeignKey("learner_users.user_id", ondelete="CASCADE"), nullable=False
    )
    run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.run_id", ondelete="SET NULL"))
    goal_id: Mapped[str] = mapped_column(
        ForeignKey("learning_goals.goal_id", ondelete="CASCADE"), nullable=False
    )
    plan_id: Mapped[str] = mapped_column(
        ForeignKey("study_plans.plan_id", ondelete="CASCADE"), nullable=False
    )
    plan_item_id: Mapped[str] = mapped_column(
        ForeignKey("study_plan_items.plan_item_id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class LearningSessionEvent(Base):
    """Typed append-only evidence produced during one learning session."""

    __tablename__ = "learning_session_events"
    __table_args__ = (
        CheckConstraint(
            "event_type IN ('started', 'rag_answer', 'rag_failed', 'reflection', "
            "'completed', 'blocked', 'abandoned')",
            name="ck_learning_session_event_type",
        ),
        UniqueConstraint("session_id", "idempotency_key", name="uq_session_event_idempotency"),
        Index("ix_learning_session_events_session_created", "session_id", "created_at"),
    )

    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("learning_sessions.session_id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        ForeignKey("learner_users.user_id", ondelete="CASCADE"), nullable=False
    )
    event_type: Mapped[str] = mapped_column(String(30), nullable=False)
    event_data: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(100), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
