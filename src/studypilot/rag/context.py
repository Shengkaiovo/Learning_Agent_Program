from __future__ import annotations

import re
from collections.abc import Sequence

from studypilot.rag.schemas import Citation, Evidence, GroundedAnswerDraft

_CITATION_PATTERN = re.compile(r"\[(C[1-9][0-9]*)\]")


def format_evidence(evidence: Sequence[Evidence]) -> str:
    """Format bounded, clearly delimited evidence without flattening source structure."""

    sections: list[str] = []
    for item in evidence:
        section = " > ".join(item.section_path) or "(root)"
        metadata = [
            f"alias: {item.alias}",
            f"chunk_id: {item.chunk_id}",
            f"document_id: {item.document_id}",
            f"title: {item.title or '(untitled)'}",
            f"section: {section}",
            f"content_type: {item.content_type}",
            f"source_name: {item.source_name}",
            f"dataset_revision: {item.dataset_revision or 'unknown'}",
            f"dataset_downloaded_at: {item.dataset_downloaded_at or 'unknown'}",
            f"published_at: {item.published_at or 'unknown'}",
            f"source_updated_at: {item.source_updated_at or 'unknown'}",
            f"software_version: {item.software_version or 'unknown'}",
        ]
        sections.append(
            "<evidence>\n"
            + "\n".join(metadata)
            + "\ncontent:\n"
            + item.text.strip()
            + "\n</evidence>"
        )
    return "\n\n".join(sections)


def validate_and_build_citations(
    draft: GroundedAnswerDraft,
    evidence: Sequence[Evidence],
    *,
    allowed_aliases: set[str],
) -> tuple[list[Citation], str | None]:
    """Reject invented, missing, or out-of-scope citation aliases."""

    evidence_by_alias = {item.alias: item for item in evidence}
    cited_in_answer = set(_CITATION_PATTERN.findall(draft.answer))
    declared = set(draft.citation_aliases)
    if not cited_in_answer:
        return [], "answer does not contain a citation alias"
    if cited_in_answer != declared:
        return [], "citation_aliases must exactly match citations used in answer"
    if not cited_in_answer.issubset(allowed_aliases):
        return [], "answer cites evidence rejected by an assessment gate"
    if not cited_in_answer.issubset(evidence_by_alias):
        return [], "answer contains an unknown citation alias"

    citations = []
    for alias in sorted(cited_in_answer, key=lambda value: int(value[1:])):
        item = evidence_by_alias[alias]
        citations.append(
            Citation(
                alias=alias,
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                title=item.title,
                section_path=item.section_path,
            )
        )
    return citations, None
