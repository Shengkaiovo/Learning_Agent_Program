# Stage 1: textbook processing and local knowledge stores

- Date: 2026-08-19
- Status: complete

## Scope

This stage deterministically processes a pinned UltraTextbooks-2.0 snapshot, stores full source
documents and chunks in PostgreSQL, and builds the local Milvus Lite dense index. No LLM is used in
selection or chunking. Query routing, retrieval, reranking, answer generation, and LLM settings are
explicitly outside this stage.

## Source and selection

- Dataset: `Locutusque/UltraTextbooks-2.0`
- Revision: `dd25c8f276f4b3d461794ab4e2835520f9c75ab5`
- Licence recorded from the dataset snapshot: `CC-BY-SA-4.0`
- Local snapshot: 13 Parquet shards, 3,220,278 rows, 6,139,964,227 bytes
- Selected corpus: 5,000 documents with stable source-row IDs and SHA-256 hashes

The selector scans every row but accepts only reviewed sources, extractable titles, supported
subjects, bounded document lengths, and basic text-quality checks. The chemistry source contains
many useful passages but usually lacks recoverable titles; only 14 chemistry documents passed the
same title rule. The resulting 236-row source-quota deficit was filled deterministically from
other already accepted candidates, without weakening quality rules or inventing titles.

## PostgreSQL result

PostgreSQL stores the dataset snapshot, subject vocabulary, complete original documents, and exact
source-span chunks. It is the factual and lifecycle source.

| Metric | Result |
|---|---:|
| Complete documents | 5,000 |
| Chunks | 215,853 |
| Programming chunks | 184,015 |
| Machine-learning chunks | 18,932 |
| Mathematics chunks | 12,738 |
| Chemistry chunks | 168 |
| Prose | 143,963 |
| Code | 65,555 |
| Formula | 4,766 |
| Multiple choice | 1,013 |
| Table | 555 |
| QA | 1 |
| Token range | 1–350 |
| Source-offset mismatches | 0 |
| Duplicate source rows | 0 |

Headings become `section_path` context. Tables, fenced code, QA, multiple-choice, formula, and prose
are recognized by deterministic program rules and are not merged across content types. Every
chunk remains an exact substring of the complete PostgreSQL document.

## Milvus Lite result

- Collection: `knowledge_chunk_vectors`
- Model: `BAAI/bge-m3`
- Representation: normalized 1,024-dimensional dense vectors
- Index: exact `FLAT`, metric `COSINE`
- Fields: `chunk_id`, `embedding`, `document_id`, `domain`, `primary_subject`
- Rows: 215,853
- Dynamic fields: disabled

Embedding input adds document title and section context, but PostgreSQL keeps the untouched chunk
text. PostgreSQL is marked `indexed` only after a successful Milvus upsert. Final verification
found 215,853 PostgreSQL chunks, 215,853 indexed statuses, and 215,853 Milvus entities.

## Reproduction

```bash
studypilot db migrate
studypilot data ingest-postgres --target-documents 5000
studypilot data index-milvus --batch-size 64
```

The generated selection manifest, ingestion report, raw corpus, local BGE-M3 weights, and Milvus
database are runtime artifacts excluded from Git. Re-running the commands is deterministic and
idempotent for the pinned inputs.
