from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import Engine, Select, or_, select
from sqlalchemy.orm import Session

from studypilot.db.models import (
    AgentRun,
    LearnerUser,
    MemoryCandidate,
    MemoryOperation,
    MemoryRecord,
)
from studypilot.memory.schemas import (
    MemoryCandidatePayload,
    MemoryHit,
    MemoryOperationType,
    MemoryScope,
    MemoryStatus,
    MemoryType,
    MemoryWrite,
    PendingMemoryCandidate,
)


def validate_uuid(value: str, *, field_name: str) -> str:
    try:
        parsed = UUID(value)
    except ValueError as error:
        raise ValueError(f"{field_name} must be a UUID") from error
    return str(parsed)


class PostgresIdentityRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def create_user(self, user_id: str | None = None) -> str:
        normalized = validate_uuid(user_id, field_name="user_id") if user_id else str(uuid4())
        with Session(self._engine) as session, session.begin():
            if session.get(LearnerUser, normalized) is None:
                session.add(LearnerUser(user_id=normalized, status="active"))
        return normalized

    def ensure_run(self, *, user_id: str, run_id: str, agent_id: str) -> None:
        normalized_user = validate_uuid(user_id, field_name="user_id")
        normalized_run = validate_uuid(run_id, field_name="run_id")
        with Session(self._engine) as session, session.begin():
            user = session.get(LearnerUser, normalized_user)
            if user is None or user.status != "active":
                raise ValueError("user_id does not identify an active learner")
            run = session.get(AgentRun, normalized_run)
            if run is None:
                session.add(
                    AgentRun(
                        run_id=normalized_run,
                        user_id=normalized_user,
                        agent_id=agent_id,
                        status="running",
                    )
                )
            elif run.user_id != normalized_user or run.agent_id != agent_id:
                raise ValueError("run_id belongs to a different user or agent")
            else:
                run.status = "running"
                run.error_code = None
                run.completed_at = None

    def finish_run(self, *, run_id: str, succeeded: bool, error_code: str | None = None) -> None:
        normalized_run = validate_uuid(run_id, field_name="run_id")
        with Session(self._engine) as session, session.begin():
            run = session.get(AgentRun, normalized_run)
            if run is None:
                raise ValueError("run_id does not identify an Agent run")
            run.status = "completed" if succeeded else "failed"
            run.error_code = error_code[:100] if error_code else None
            run.completed_at = datetime.now(UTC)

    def delete_user(self, user_id: str) -> bool:
        normalized = validate_uuid(user_id, field_name="user_id")
        with Session(self._engine) as session, session.begin():
            user = session.get(LearnerUser, normalized)
            if user is None:
                return False
            session.delete(user)
        return True


class PostgresMemoryRepository:
    """Canonical memory store and external-side-effect ledger."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def create_pending(
        self,
        *,
        memory_id: str,
        user_id: str,
        run_id: str | None,
        agent_id: str,
        write: MemoryWrite,
    ) -> MemoryRecord:
        record = MemoryRecord(
            memory_id=memory_id,
            user_id=user_id,
            run_id=run_id,
            agent_id=agent_id,
            memory_scope=write.memory_scope.value,
            memory_type=write.memory_type.value,
            content=write.content,
            subject=write.subject,
            topic=write.topic,
            scene=write.scene,
            source=write.source,
            status=MemoryStatus.INDEX_PENDING.value,
            confidence=write.confidence,
            importance=write.importance,
            expires_at=write.expires_at,
            attributes=write.attributes,
        )
        with Session(self._engine) as session, session.begin():
            existing = session.get(MemoryRecord, memory_id)
            if existing is not None:
                session.expunge(existing)
                return existing
            session.add(record)
            session.flush()
            session.refresh(record)
            session.expunge(record)
        return record

    def get_owned(self, *, memory_id: str, user_id: str, agent_id: str) -> MemoryRecord:
        with Session(self._engine) as session:
            record = session.get(MemoryRecord, memory_id)
            if record is None or record.user_id != user_id or record.agent_id != agent_id:
                raise ValueError("memory does not belong to the current user and agent")
            session.expunge(record)
        return record

    def fetch_active_by_mem0_ids(
        self,
        *,
        mem0_ids: list[str],
        user_id: str,
        agent_id: str,
        scope: MemoryScope,
        run_id: str | None,
    ) -> dict[str, MemoryRecord]:
        if not mem0_ids:
            return {}
        now = datetime.now(UTC)
        statement = select(MemoryRecord).where(
            MemoryRecord.mem0_id.in_(mem0_ids),
            MemoryRecord.user_id == user_id,
            MemoryRecord.agent_id == agent_id,
            MemoryRecord.memory_scope == scope.value,
            MemoryRecord.status == MemoryStatus.ACTIVE.value,
            or_(MemoryRecord.expires_at.is_(None), MemoryRecord.expires_at > now),
        )
        if scope is MemoryScope.SESSION:
            if run_id is None:
                raise ValueError("run_id is required for session memory search")
            statement = statement.where(MemoryRecord.run_id == run_id)
        with Session(self._engine) as session:
            records = list(session.scalars(statement))
            for record in records:
                session.expunge(record)
        return {record.mem0_id: record for record in records if record.mem0_id is not None}

    def mark_indexed(self, *, memory_id: str, mem0_id: str) -> MemoryRecord:
        with Session(self._engine) as session, session.begin():
            record = session.get(MemoryRecord, memory_id)
            if record is None:
                raise ValueError("memory record disappeared before indexing completed")
            record.mem0_id = mem0_id
            record.status = MemoryStatus.ACTIVE.value
            session.flush()
            session.refresh(record)
            session.expunge(record)
        return record

    def mark_index_failed(self, *, memory_id: str) -> None:
        with Session(self._engine) as session, session.begin():
            record = session.get(MemoryRecord, memory_id)
            if record is not None:
                record.status = MemoryStatus.INDEX_FAILED.value

    def prepare_update(self, *, memory_id: str, write: MemoryWrite) -> MemoryRecord:
        with Session(self._engine) as session, session.begin():
            record = session.get(MemoryRecord, memory_id)
            if record is None:
                raise ValueError("memory record does not exist")
            record.content = write.content
            record.memory_scope = write.memory_scope.value
            record.memory_type = write.memory_type.value
            record.subject = write.subject
            record.topic = write.topic
            record.scene = write.scene
            record.source = write.source
            record.confidence = write.confidence
            record.importance = write.importance
            record.expires_at = write.expires_at
            record.attributes = write.attributes
            record.status = MemoryStatus.INDEX_PENDING.value
            session.flush()
            session.refresh(record)
            session.expunge(record)
        return record

    def mark_deleted(self, *, memory_id: str) -> None:
        with Session(self._engine) as session, session.begin():
            record = session.get(MemoryRecord, memory_id)
            if record is None:
                raise ValueError("memory record does not exist")
            record.status = MemoryStatus.DELETED.value

    def list_records(
        self,
        *,
        user_id: str,
        agent_id: str,
        scope: MemoryScope | None = None,
        include_inactive: bool = False,
    ) -> list[MemoryHit]:
        statement = select(MemoryRecord).where(
            MemoryRecord.user_id == user_id,
            MemoryRecord.agent_id == agent_id,
        )
        if scope is not None:
            statement = statement.where(MemoryRecord.memory_scope == scope.value)
        if not include_inactive:
            statement = statement.where(MemoryRecord.status == MemoryStatus.ACTIVE.value)
        statement = statement.order_by(MemoryRecord.updated_at.desc(), MemoryRecord.memory_id)
        with Session(self._engine) as session:
            records = list(session.scalars(statement))
        return [memory_record_to_hit(record, score=None) for record in records]

    def start_operation(
        self,
        *,
        operation_id: str,
        user_id: str,
        run_id: str | None,
        memory_id: str | None,
        agent_id: str,
        operation_type: MemoryOperationType,
        payload_hash: str,
    ) -> bool:
        with Session(self._engine) as session, session.begin():
            operation = session.get(MemoryOperation, operation_id)
            if operation is not None and operation.status == "completed":
                return False
            if operation is None:
                operation = MemoryOperation(
                    operation_id=operation_id,
                    user_id=user_id,
                    run_id=run_id,
                    memory_id=memory_id,
                    agent_id=agent_id,
                    operation_type=operation_type.value,
                    payload_hash=payload_hash,
                    status="running",
                    attempt_count=1,
                )
                session.add(operation)
            else:
                operation.status = "running"
                operation.attempt_count += 1
                operation.error_detail = None
        return True

    def finish_operation(
        self, *, operation_id: str, succeeded: bool, error_detail: str | None = None
    ) -> None:
        with Session(self._engine) as session, session.begin():
            operation = session.get(MemoryOperation, operation_id)
            if operation is None:
                raise ValueError("memory operation does not exist")
            operation.status = "completed" if succeeded else "failed"
            operation.error_detail = error_detail[:1000] if error_detail else None
            operation.completed_at = datetime.now(UTC) if succeeded else None

    def save_candidate(
        self,
        *,
        user_id: str,
        run_id: str,
        agent_id: str,
        candidate: MemoryCandidatePayload,
        expires_at: datetime,
    ) -> PendingMemoryCandidate | None:
        normalized = " ".join(candidate.proposed_content.lower().split())
        fingerprint = hashlib.sha256(
            f"{user_id}|{candidate.memory_type.value}|{normalized}".encode()
        ).hexdigest()
        with Session(self._engine) as session, session.begin():
            existing = session.scalar(
                select(MemoryCandidate).where(
                    MemoryCandidate.user_id == user_id,
                    MemoryCandidate.content_fingerprint == fingerprint,
                )
            )
            if existing is not None:
                if existing.status in {"pending", "rejected"}:
                    return None
                existing.status = "pending"
                existing.expires_at = expires_at
                row = existing
            else:
                row = MemoryCandidate(
                    candidate_id=str(uuid4()),
                    user_id=user_id,
                    run_id=run_id,
                    agent_id=agent_id,
                    proposed_type=candidate.memory_type.value,
                    proposed_content=candidate.proposed_content,
                    evidence_quote=candidate.evidence_quote,
                    reason_for_confirmation=candidate.reason,
                    content_fingerprint=fingerprint,
                    confidence=candidate.confidence,
                    status="pending",
                    expires_at=expires_at,
                )
                session.add(row)
            session.flush()
            result = PendingMemoryCandidate(
                candidate_id=row.candidate_id,
                memory_type=MemoryType(row.proposed_type),
                proposed_content=row.proposed_content,
                evidence_quote=row.evidence_quote,
                reason=row.reason_for_confirmation,
                expires_at=row.expires_at,
            )
        return result

    def list_pending_candidates(
        self, *, user_id: str, agent_id: str
    ) -> list[PendingMemoryCandidate]:
        now = datetime.now(UTC)
        statement = (
            select(MemoryCandidate)
            .where(
                MemoryCandidate.user_id == user_id,
                MemoryCandidate.agent_id == agent_id,
                MemoryCandidate.status == "pending",
                MemoryCandidate.expires_at > now,
            )
            .order_by(MemoryCandidate.created_at, MemoryCandidate.candidate_id)
        )
        with Session(self._engine) as session:
            rows = list(session.scalars(statement))
        return [
            PendingMemoryCandidate(
                candidate_id=row.candidate_id,
                memory_type=MemoryType(row.proposed_type),
                proposed_content=row.proposed_content,
                evidence_quote=row.evidence_quote,
                reason=row.reason_for_confirmation,
                expires_at=row.expires_at,
            )
            for row in rows
        ]

    def get_pending_candidate(
        self, *, candidate_id: str, user_id: str, agent_id: str
    ) -> tuple[MemoryCandidatePayload, str]:
        with Session(self._engine) as session:
            row = session.get(MemoryCandidate, candidate_id)
            if (
                row is None
                or row.user_id != user_id
                or row.agent_id != agent_id
                or row.status != "pending"
                or row.expires_at <= datetime.now(UTC)
            ):
                raise ValueError("pending memory candidate does not exist for this user")
            payload = MemoryCandidatePayload(
                memory_type=MemoryType(row.proposed_type),
                proposed_content=row.proposed_content,
                evidence_quote=row.evidence_quote,
                confidence=row.confidence,
                requires_confirmation=True,
                reason=row.reason_for_confirmation,
            )
            return payload, row.run_id

    def resolve_candidate(
        self, *, candidate_id: str, user_id: str, agent_id: str, status: str
    ) -> None:
        if status not in {"confirmed", "corrected", "rejected"}:
            raise ValueError("invalid candidate resolution status")
        with Session(self._engine) as session, session.begin():
            row = session.get(MemoryCandidate, candidate_id)
            if row is None or row.user_id != user_id or row.agent_id != agent_id:
                raise ValueError("memory candidate does not belong to this user")
            if row.status != "pending":
                raise ValueError("memory candidate has already been resolved")
            row.status = status
            row.resolved_at = datetime.now(UTC)

    def expire_due(self, *, user_id: str | None, agent_id: str) -> list[MemoryRecord]:
        statement = self._due_statement(user_id=user_id, agent_id=agent_id)
        with Session(self._engine) as session, session.begin():
            records = list(session.scalars(statement.with_for_update()))
            for record in records:
                record.status = MemoryStatus.EXPIRED.value
            session.flush()
            for record in records:
                session.expunge(record)
        return records

    def list_due(self, *, user_id: str | None, agent_id: str) -> list[MemoryRecord]:
        statement = self._due_statement(user_id=user_id, agent_id=agent_id).order_by(
            MemoryRecord.expires_at, MemoryRecord.memory_id
        )
        with Session(self._engine) as session:
            records = list(session.scalars(statement))
            for record in records:
                session.expunge(record)
        return records

    @staticmethod
    def _due_statement(*, user_id: str | None, agent_id: str) -> Select[tuple[MemoryRecord]]:
        statement = select(MemoryRecord).where(
            MemoryRecord.agent_id == agent_id,
            MemoryRecord.status == MemoryStatus.ACTIVE.value,
            MemoryRecord.expires_at.is_not(None),
            MemoryRecord.expires_at <= datetime.now(UTC),
        )
        if user_id is not None:
            statement = statement.where(MemoryRecord.user_id == user_id)
        return statement


def memory_record_to_hit(record: MemoryRecord, *, score: float | None) -> MemoryHit:
    return MemoryHit(
        memory_id=record.memory_id,
        content=record.content,
        memory_scope=MemoryScope(record.memory_scope),
        memory_type=MemoryType(record.memory_type),
        score=score,
        subject=record.subject,
        topic=record.topic,
        source=record.source,
        created_at=record.created_at,
        updated_at=record.updated_at,
        expires_at=record.expires_at,
    )
