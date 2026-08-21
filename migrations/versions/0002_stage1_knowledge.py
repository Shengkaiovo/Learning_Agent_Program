"""Create stage 1 textbook document and chunk tables.

Revision ID: 0002_stage1
Revises: 0001_stage0
Create Date: 2026-08-19
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_stage1"
down_revision: str | None = "0001_stage0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "dataset_versions",
        sa.Column("dataset_version_id", sa.String(length=64), nullable=False),
        sa.Column("dataset_name", sa.String(length=200), nullable=False),
        sa.Column("revision", sa.String(length=100), nullable=False),
        sa.Column("license", sa.String(length=100), nullable=True),
        sa.Column("upstream_url", sa.Text(), nullable=True),
        sa.Column("local_path", sa.Text(), nullable=False),
        sa.Column("total_files", sa.Integer(), nullable=True),
        sa.Column("total_rows", sa.BigInteger(), nullable=True),
        sa.Column("total_bytes", sa.BigInteger(), nullable=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("downloaded_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "status IN ('downloaded', 'verified', 'processing', 'ready', 'failed')",
            name="ck_dataset_status",
        ),
        sa.PrimaryKeyConstraint("dataset_version_id"),
        sa.UniqueConstraint("dataset_name", "revision", name="uq_dataset_revision"),
    )

    subjects = op.create_table(
        "subjects",
        sa.Column("subject_id", sa.SmallInteger(), sa.Identity(start=1), nullable=False),
        sa.Column("domain", sa.String(length=50), nullable=False),
        sa.Column("subject_code", sa.String(length=100), nullable=False),
        sa.Column("display_name", sa.String(length=100), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("is_active", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "domain IN ('stem', 'humanities', 'social_science', 'other')",
            name="ck_subject_domain",
        ),
        sa.PrimaryKeyConstraint("subject_id"),
        sa.UniqueConstraint("subject_code"),
    )
    op.bulk_insert(
        subjects,
        [
            {
                "subject_id": 1,
                "domain": "stem",
                "subject_code": "programming",
                "display_name": "Programming",
            },
            {
                "subject_id": 2,
                "domain": "stem",
                "subject_code": "machine_learning",
                "display_name": "Machine Learning",
            },
            {
                "subject_id": 3,
                "domain": "stem",
                "subject_code": "mathematics",
                "display_name": "Mathematics",
            },
            {
                "subject_id": 4,
                "domain": "stem",
                "subject_code": "chemistry",
                "display_name": "Chemistry",
            },
            {
                "subject_id": 5,
                "domain": "stem",
                "subject_code": "medicine",
                "display_name": "Medicine",
            },
            {
                "subject_id": 6,
                "domain": "stem",
                "subject_code": "science",
                "display_name": "Science",
            },
            {"subject_id": 7, "domain": "other", "subject_code": "other", "display_name": "Other"},
        ],
    )

    op.create_table(
        "knowledge_documents",
        sa.Column("document_id", sa.String(length=64), nullable=False),
        sa.Column("dataset_version_id", sa.String(length=64), nullable=False),
        sa.Column("source_name", sa.String(length=200), nullable=False),
        sa.Column("source_shard", sa.String(length=100), nullable=False),
        sa.Column("source_row_index", sa.BigInteger(), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("raw_text_sha256", sa.String(length=64), nullable=False),
        sa.Column("quality_status", sa.String(length=30), nullable=False),
        sa.Column("rejection_reason", sa.String(length=100), nullable=True),
        sa.Column("parse_status", sa.String(length=30), nullable=False),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "quality_status IN ('candidate', 'accepted', 'review_required', 'rejected')",
            name="ck_document_quality",
        ),
        sa.CheckConstraint(
            "parse_status IN ('pending', 'parsed', 'partial', 'failed')",
            name="ck_document_parse",
        ),
        sa.ForeignKeyConstraint(["dataset_version_id"], ["dataset_versions.dataset_version_id"]),
        sa.PrimaryKeyConstraint("document_id"),
        sa.UniqueConstraint(
            "dataset_version_id", "source_shard", "source_row_index", name="uq_document_source_row"
        ),
    )
    op.create_index("ix_documents_dataset", "knowledge_documents", ["dataset_version_id"])
    op.create_index("ix_documents_source", "knowledge_documents", ["source_name"])
    op.create_index("ix_documents_quality", "knowledge_documents", ["quality_status"])

    op.create_table(
        "knowledge_chunks",
        sa.Column("chunk_id", sa.String(length=64), nullable=False),
        sa.Column("document_id", sa.String(length=64), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("section_path", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("topic", sa.String(length=100), nullable=True),
        sa.Column("content_type", sa.String(length=30), nullable=False),
        sa.Column("chunk_text", sa.Text(), nullable=False),
        sa.Column("start_char", sa.Integer(), nullable=False),
        sa.Column("end_char", sa.Integer(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("primary_subject_id", sa.SmallInteger(), nullable=False),
        sa.Column("chunk_sha256", sa.String(length=64), nullable=False),
        sa.Column("chunker_version", sa.String(length=50), nullable=False),
        sa.Column("index_status", sa.String(length=20), nullable=False),
        sa.Column("index_error", sa.Text(), nullable=True),
        sa.Column("indexed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "content_type IN "
            "('prose', 'qa', 'multiple_choice', 'table', 'code', 'formula', 'mixed')",
            name="ck_chunk_type",
        ),
        sa.CheckConstraint("start_char >= 0 AND end_char > start_char", name="ck_chunk_offsets"),
        sa.CheckConstraint("token_count > 0", name="ck_chunk_token_count"),
        sa.CheckConstraint(
            "index_status IN ('pending', 'indexed', 'failed')",
            name="ck_chunk_index_status",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"], ["knowledge_documents.document_id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["primary_subject_id"], ["subjects.subject_id"]),
        sa.PrimaryKeyConstraint("chunk_id"),
        sa.UniqueConstraint(
            "document_id", "chunk_index", "chunker_version", name="uq_document_chunk_version"
        ),
    )
    op.create_index("ix_chunks_document", "knowledge_chunks", ["document_id"])
    op.create_index("ix_chunks_subject", "knowledge_chunks", ["primary_subject_id"])
    op.create_index("ix_chunks_index_status", "knowledge_chunks", ["index_status"])
    op.create_index(
        "ix_chunks_pending",
        "knowledge_chunks",
        ["chunk_id"],
        postgresql_where=sa.text("index_status IN ('pending', 'failed')"),
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_pending", table_name="knowledge_chunks")
    op.drop_index("ix_chunks_index_status", table_name="knowledge_chunks")
    op.drop_index("ix_chunks_subject", table_name="knowledge_chunks")
    op.drop_index("ix_chunks_document", table_name="knowledge_chunks")
    op.drop_table("knowledge_chunks")
    op.drop_index("ix_documents_quality", table_name="knowledge_documents")
    op.drop_index("ix_documents_source", table_name="knowledge_documents")
    op.drop_index("ix_documents_dataset", table_name="knowledge_documents")
    op.drop_table("knowledge_documents")
    op.drop_table("subjects")
    op.drop_table("dataset_versions")
