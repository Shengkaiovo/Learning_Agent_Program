from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from studypilot.ingestion.types import ChunkDraft, SelectedDocument

CHUNKER_VERSION = "paragraph-aware-v1"

_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_QUESTION = re.compile(r"(?im)^\s*(?:q(?:uestion)?\s*[:.]|(?:what|why|how|when|where|which)\b)")
_ANSWER = re.compile(r"(?im)^\s*(?:a(?:nswer)?\s*[:.]|solution\s*[:.]|explanation\s*[:.])")
_MULTIPLE_CHOICE = re.compile(r"(?m)^\s*[A-D][).]\s+.+$")


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class RegexTokenCounter:
    """Deterministic test and fallback counter; production uses the BGE tokenizer."""

    _token = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def count(self, text: str) -> int:
        return len(self._token.findall(text))


class HuggingFaceTokenCounter:
    """Count tokens with the exact tokenizer used by the configured embedding model."""

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Counting may inspect a whole source block before it is split. No model
        # inference happens here, so the embedding context limit is not applicable.
        self._tokenizer.model_max_length = 1_000_000_000

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False))


@dataclass(frozen=True)
class _Block:
    start: int
    end: int
    kind: str
    section_path: tuple[str, ...]


def _line_spans(text: str) -> list[tuple[int, int, str]]:
    return [
        (match.start(), match.end(), match.group())
        for match in re.finditer(r".*(?:\n|$)", text)
        if match.group()
    ]


def _is_table_separator(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return len(cells) >= 2 and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def _classify_prose(text: str) -> str:
    if _MULTIPLE_CHOICE.search(text):
        return "multiple_choice"
    if _QUESTION.search(text) and _ANSWER.search(text):
        return "qa"
    if re.search(r"\\begin\{(?:equation|align|array|tabular)\}|\$\$", text):
        return "formula"
    return "prose"


def parse_blocks(text: str) -> list[_Block]:
    """Parse headings and protected Markdown code/table blocks into exact spans."""

    lines = _line_spans(text)
    blocks: list[_Block] = []
    sections: list[str] = []
    paragraph_start: int | None = None
    paragraph_end: int | None = None
    index = 0

    def flush_paragraph() -> None:
        nonlocal paragraph_start, paragraph_end
        if paragraph_start is not None and paragraph_end is not None:
            value = text[paragraph_start:paragraph_end]
            if value.strip():
                blocks.append(
                    _Block(
                        paragraph_start,
                        paragraph_end,
                        _classify_prose(value),
                        tuple(sections),
                    )
                )
        paragraph_start = None
        paragraph_end = None

    while index < len(lines):
        start, end, line = lines[index]
        stripped = line.strip()
        heading = _HEADING.match(stripped)
        if heading:
            flush_paragraph()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            sections[:] = sections[: level - 1]
            sections.append(title)
            index += 1
            continue

        if stripped.startswith("```") or stripped.startswith("~~~"):
            flush_paragraph()
            fence = stripped[:3]
            block_start = start
            block_end = end
            index += 1
            while index < len(lines):
                _next_start, next_end, next_line = lines[index]
                block_end = next_end
                index += 1
                if next_line.strip().startswith(fence):
                    break
            blocks.append(_Block(block_start, block_end, "code", tuple(sections)))
            continue

        if "|" in line and index + 1 < len(lines) and _is_table_separator(lines[index + 1][2]):
            flush_paragraph()
            block_start = start
            block_end = lines[index + 1][1]
            index += 2
            while index < len(lines) and "|" in lines[index][2] and lines[index][2].strip():
                block_end = lines[index][1]
                index += 1
            blocks.append(_Block(block_start, block_end, "table", tuple(sections)))
            continue

        if not stripped:
            flush_paragraph()
            index += 1
            continue

        if paragraph_start is None:
            paragraph_start = start
        paragraph_end = end
        index += 1

    flush_paragraph()
    return blocks


def _split_oversized_span(
    text: str,
    block: _Block,
    counter: TokenCounter,
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> list[_Block]:
    """Split one oversized block on line/sentence boundaries with exact offsets."""

    value = text[block.start : block.end]
    boundary_matches = list(re.finditer(r"(?:\n+|(?<=[.!?])\s+)", value))
    boundaries = [0, *(match.end() for match in boundary_matches), len(value)]
    boundaries = sorted(set(boundaries))
    pieces: list[_Block] = []
    start_index = 0

    while start_index < len(boundaries) - 1:
        chosen_index = start_index + 1
        for candidate_index in range(start_index + 1, len(boundaries)):
            candidate = value[boundaries[start_index] : boundaries[candidate_index]]
            if counter.count(candidate) > max_tokens:
                break
            chosen_index = candidate_index

        if (
            chosen_index == start_index + 1
            and counter.count(value[boundaries[start_index] : boundaries[chosen_index]])
            > max_tokens
        ):
            segment_start = boundaries[start_index]
            segment_end = boundaries[chosen_index]
            while segment_start < segment_end:
                low = segment_start + 1
                high = segment_end
                best = low
                while low <= high:
                    middle = (low + high) // 2
                    if counter.count(value[segment_start:middle]) <= max_tokens:
                        best = middle
                        low = middle + 1
                    else:
                        high = middle - 1
                pieces.append(
                    _Block(
                        block.start + segment_start,
                        block.start + best,
                        block.kind,
                        block.section_path,
                    )
                )
                segment_start = best
            start_index = chosen_index
            continue

        piece_start = boundaries[start_index]
        piece_end = boundaries[chosen_index]
        pieces.append(
            _Block(
                block.start + piece_start,
                block.start + piece_end,
                block.kind,
                block.section_path,
            )
        )
        if chosen_index >= len(boundaries) - 1:
            break

        overlap_index = chosen_index
        while overlap_index > start_index + 1:
            overlap = value[boundaries[overlap_index - 1] : boundaries[chosen_index]]
            if counter.count(overlap) > overlap_tokens:
                break
            overlap_index -= 1
        start_index = max(start_index + 1, overlap_index)

    return pieces


def _chunk_id(document_id: str, start: int, end: int, chunk_sha256: str) -> str:
    value = f"{document_id}:{CHUNKER_VERSION}:{start}:{end}:{chunk_sha256}"
    return hashlib.sha256(value.encode()).hexdigest()


def chunk_document(
    document: SelectedDocument,
    counter: TokenCounter,
    *,
    max_tokens: int = 350,
    overlap_tokens: int = 50,
) -> list[ChunkDraft]:
    """Create stable, paragraph-aware chunks that are exact slices of source text."""

    if max_tokens <= 0 or overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("invalid max_tokens or overlap_tokens")

    raw = document.source.text
    parsed = parse_blocks(raw)
    blocks: list[_Block] = []
    for block in parsed:
        if counter.count(raw[block.start : block.end]) <= max_tokens:
            blocks.append(block)
        else:
            blocks.extend(
                _split_oversized_span(
                    raw,
                    block,
                    counter,
                    max_tokens=max_tokens,
                    overlap_tokens=overlap_tokens,
                )
            )

    grouped: list[list[_Block]] = []
    current: list[_Block] = []
    for block in blocks:
        if not current:
            current = [block]
            continue
        same_section = block.section_path == current[-1].section_path
        same_kind = block.kind == current[-1].kind
        candidate_text = raw[current[0].start : block.end]
        if same_section and same_kind and counter.count(candidate_text) <= max_tokens:
            current.append(block)
            continue
        grouped.append(current)
        overlap: list[_Block] = []
        if same_section and same_kind:
            for previous in reversed(current):
                candidate = [previous, *overlap]
                if counter.count(raw[candidate[0].start : candidate[-1].end]) > overlap_tokens:
                    break
                overlap = candidate
            while overlap and counter.count(raw[overlap[0].start : block.end]) > max_tokens:
                overlap.pop(0)
        current = [*overlap, block]
    if current:
        grouped.append(current)

    drafts: list[ChunkDraft] = []
    for chunk_index, group in enumerate(grouped):
        start = group[0].start
        end = group[-1].end
        chunk_text = raw[start:end]
        if not chunk_text.strip():
            continue
        kinds = {block.kind for block in group}
        content_type = next(iter(kinds)) if len(kinds) == 1 else "mixed"
        chunk_sha256 = hashlib.sha256(chunk_text.encode()).hexdigest()
        drafts.append(
            ChunkDraft(
                chunk_id=_chunk_id(document.document_id, start, end, chunk_sha256),
                document_id=document.document_id,
                chunk_index=chunk_index,
                section_path=group[-1].section_path,
                content_type=content_type,
                text=chunk_text,
                start_char=start,
                end_char=end,
                token_count=counter.count(chunk_text),
                sha256=chunk_sha256,
                attributes={"block_count": len(group)},
            )
        )
    return drafts


def validate_chunks(
    raw_text: str,
    chunks: Sequence[ChunkDraft],
    *,
    max_tokens: int,
) -> None:
    """Reject invalid offsets, hashes, ordering, or token limits before persistence."""

    previous_start = -1
    for expected_index, chunk in enumerate(chunks):
        if chunk.chunk_index != expected_index:
            raise ValueError("chunk indexes are not contiguous")
        if chunk.start_char < previous_start:
            raise ValueError("chunk offsets are not ordered")
        if raw_text[chunk.start_char : chunk.end_char] != chunk.text:
            raise ValueError("chunk text does not match source offsets")
        if hashlib.sha256(chunk.text.encode()).hexdigest() != chunk.sha256:
            raise ValueError("chunk hash mismatch")
        if chunk.token_count > max_tokens:
            raise ValueError("chunk exceeds token limit")
        previous_start = chunk.start_char
