from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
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
