from __future__ import annotations

import hashlib
import heapq
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq  # type: ignore[import-untyped]

from studypilot.ingestion.types import SelectedDocument, SourceRecord

ULTRATEXTBOOKS_DATASET = "Locutusque/UltraTextbooks-2.0"
ULTRATEXTBOOKS_REVISION = "dd25c8f276f4b3d461794ab4e2835520f9c75ab5"
DATASET_VERSION_ID = hashlib.sha256(
    f"{ULTRATEXTBOOKS_DATASET}:{ULTRATEXTBOOKS_REVISION}".encode()
).hexdigest()

DEFAULT_SOURCE_QUOTAS: Mapping[str, int] = {
    "vikp/textbook_quality_programming": 2800,
    "vikp/clean_notebooks_filtered": 1200,
    "Locutusque/prepared-automathtext": 750,
    "Hack90/libre_chem_textbooks": 250,
}

_ML_TERMS = re.compile(
    r"\b(machine learning|deep learning|neural network|tensorflow|pytorch|scikit-learn|"
    r"classification|regression|clustering|transformer|embedding|language model|"
    r"gradient descent)\b",
    re.IGNORECASE,
)
_PROGRAMMING_TERMS = re.compile(
    r"\b(python|programming|function|class|algorithm|data structure|numpy|pandas|sql|"
    r"javascript|java|c\+\+|rust|golang|api|software|code)\b",
    re.IGNORECASE,
)
_MARKDOWN_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_SETEXT_UNDERLINE = re.compile(r"^\s*(?:=+|-+)\s*$")


@dataclass(frozen=True)
class SelectionReport:
    scanned_rows: int
    considered_rows: int
    selected_rows: int
    fallback_rows: int
    selected_by_source: dict[str, int]
    selected_by_subject: dict[str, int]
    rejection_counts: dict[str, int]


def iter_source_records(parquet_root: Path) -> Iterator[SourceRecord]:
    """Stream all source rows in stable shard and row order."""

    for shard in sorted(parquet_root.glob("train-*-of-00013.parquet")):
        parquet = pq.ParquetFile(shard)
        row_offset = 0
        for batch in parquet.iter_batches(batch_size=4096, columns=["text", "source"]):
            texts = batch.column("text").to_pylist()
            sources = batch.column("source").to_pylist()
            for local_index, (text, source_name) in enumerate(zip(texts, sources, strict=True)):
                yield SourceRecord(
                    source_name=source_name or "",
                    source_shard=shard.name,
                    source_row_index=row_offset + local_index,
                    text=text or "",
                )
            row_offset += batch.num_rows


def extract_title(text: str) -> str | None:
    """Extract a conservative title candidate without rewriting source text."""

    lines = text.splitlines()
    nonempty = [(index, line.strip()) for index, line in enumerate(lines) if line.strip()]
    if not nonempty:
        return None

    first_index, first = nonempty[0]
    heading = _MARKDOWN_HEADING.match(first)
    if heading:
        candidate = heading.group(1).strip()
        return candidate[:300] if candidate else None

    if len(nonempty) > 1 and nonempty[1][0] == first_index + 1:
        if _SETEXT_UNDERLINE.match(nonempty[1][1]):
            return first[:300]

    if (
        4 <= len(first) <= 160
        and not first.startswith(("```", "<", "{", "[", "(", "$", "\\"))
        and not first.lower().startswith(("http://", "https://", "import ", "from "))
    ):
        return first
    return None


def classify_subject(record: SourceRecord) -> str | None:
    """Assign one broad primary subject from trusted source and topic rules."""

    if record.source_name == "vikp/textbook_quality_programming":
        return "programming"
    if record.source_name == "Locutusque/prepared-automathtext":
        return "mathematics"
    if record.source_name == "Hack90/libre_chem_textbooks":
        return "chemistry"
    if record.source_name == "vikp/clean_notebooks_filtered":
        sample = record.text[:12000]
        if _ML_TERMS.search(sample):
            return "machine_learning"
        if _PROGRAMMING_TERMS.search(sample):
            return "programming"
    return None


def quality_rejection_reason(record: SourceRecord, title: str | None) -> str | None:
    """Return a deterministic rejection code or None for an accepted candidate."""

    text = record.text
    stripped = text.strip()
    if not stripped:
        return "empty_text"
    if len(stripped) < 600:
        return "too_short"
    if len(stripped) > 40000:
        return "too_long"
    if title is None:
        return "missing_title"

    nonspace = sum(not char.isspace() for char in stripped)
    alphabetic = sum(char.isalpha() for char in stripped)
    if nonspace == 0 or alphabetic / nonspace < 0.25:
        return "low_alphabetic_ratio"

    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if len(lines) >= 10:
        repeated = len(lines) - len(set(lines))
        if repeated / len(lines) > 0.45:
            return "excessive_repetition"

    if record.source_name == "vikp/clean_notebooks_filtered":
        code_fences = stripped.count("```")
        if code_fences >= 2 and alphabetic / nonspace < 0.4:
            return "code_without_explanation"
    return None


def _stable_score(record: SourceRecord) -> int:
    key = (
        f"{ULTRATEXTBOOKS_REVISION}:{record.source_shard}:{record.source_row_index}:"
        f"{record.source_name}"
    )
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def _document_id(record: SourceRecord, raw_sha256: str) -> str:
    key = (
        f"{DATASET_VERSION_ID}:{record.source_shard}:{record.source_row_index}:"
        f"{record.source_name}:{raw_sha256}"
    )
    return hashlib.sha256(key.encode()).hexdigest()


def scaled_quotas(target_documents: int) -> dict[str, int]:
    """Scale the reviewed 5,000-document source mix to a smaller test target."""

    if target_documents <= 0:
        raise ValueError("target_documents must be positive")
    base_total = sum(DEFAULT_SOURCE_QUOTAS.values())
    exact = {
        source: target_documents * quota / base_total
        for source, quota in DEFAULT_SOURCE_QUOTAS.items()
    }
    quotas = {source: int(value) for source, value in exact.items()}
    remainder = target_documents - sum(quotas.values())
    source_order = {source: index for index, source in enumerate(DEFAULT_SOURCE_QUOTAS)}
    ranked = sorted(
        exact,
        key=lambda source: (-(exact[source] - quotas[source]), source_order[source]),
    )
    for source in ranked[:remainder]:
        quotas[source] += 1
    return quotas


def select_documents(
    parquet_root: Path,
    *,
    target_documents: int = 5000,
) -> tuple[list[SelectedDocument], SelectionReport]:
    """Select a stable, source-stratified and quality-filtered stage 1 corpus."""

    quotas = scaled_quotas(target_documents)
    heaps: dict[str, list[tuple[int, str, int, SourceRecord, str, str]]] = {
        source: [] for source in quotas
    }
    rejections: Counter[str] = Counter()
    scanned_rows = 0
    considered_rows = 0

    for record in iter_source_records(parquet_root):
        scanned_rows += 1
        quota = quotas.get(record.source_name)
        if not quota:
            continue
        considered_rows += 1
        title = extract_title(record.text)
        rejection = quality_rejection_reason(record, title)
        if rejection:
            rejections[rejection] += 1
            continue
        subject = classify_subject(record)
        if subject is None:
            rejections["unsupported_subject"] += 1
            continue

        score = _stable_score(record)
        item = (-score, record.source_shard, record.source_row_index, record, title or "", subject)
        heap = heaps[record.source_name]
        if len(heap) < target_documents:
            heapq.heappush(heap, item)
        elif score < -heap[0][0]:
            heapq.heapreplace(heap, item)

    selected_items: list[tuple[int, str, int, SourceRecord, str, str, bool]] = []
    fallback_items: list[tuple[int, str, int, SourceRecord, str, str]] = []
    for source, heap in heaps.items():
        candidates = sorted(heap, key=lambda item: (-item[0], item[1], item[2]))
        quota = quotas[source]
        selected_items.extend((*item, False) for item in candidates[:quota])
        fallback_items.extend(candidates[quota:])

    deficit = target_documents - len(selected_items)
    fallback_items.sort(key=lambda item: (-item[0], item[3].source_name, item[1], item[2]))
    selected_items.extend((*item, True) for item in fallback_items[:deficit])

    selected: list[SelectedDocument] = []
    for neg_score, _shard, _row, record, title, subject, is_fallback in selected_items:
        raw_sha256 = hashlib.sha256(record.text.encode()).hexdigest()
        selected.append(
            SelectedDocument(
                document_id=_document_id(record, raw_sha256),
                source=record,
                title=title,
                raw_sha256=raw_sha256,
                subject_code=subject,
                quality_attributes={
                    "selection_score": -neg_score,
                    "quota_fallback": is_fallback,
                },
            )
        )

    selected.sort(
        key=lambda document: (
            document.source.source_name,
            document.source.source_shard,
            document.source.source_row_index,
        )
    )
    source_counts = Counter(document.source.source_name for document in selected)
    subject_counts = Counter(document.subject_code for document in selected)
    report = SelectionReport(
        scanned_rows=scanned_rows,
        considered_rows=considered_rows,
        selected_rows=len(selected),
        fallback_rows=sum(
            bool(document.quality_attributes["quota_fallback"]) for document in selected
        ),
        selected_by_source=dict(sorted(source_counts.items())),
        selected_by_subject=dict(sorted(subject_counts.items())),
        rejection_counts=dict(sorted(rejections.items())),
    )
    return selected, report
