# ADR 0002: Use native PostgreSQL and Milvus Lite locally

- Status: accepted
- Date: 2026-08-19

## Context

This repository is an interview-ready local project with a moderate sampled corpus. Running
PostgreSQL, etcd, MinIO, and Milvus Standalone through Docker adds operational weight before a
deployment target exists.

## Decision

Use the native local PostgreSQL server for authoritative documents, chunks, lifecycle state, and
future learner data. Use file-backed Milvus Lite for the reconstructable dense-vector index. Keep
PyMilvus APIs and collection fields portable to Milvus Standalone or Distributed.

## Consequences

- Local development does not require Docker.
- PostgreSQL backup and lifecycle rules remain independent from Milvus.
- Deleting the Milvus Lite directory does not destroy authoritative text; vectors can be rebuilt.
- A later deployment may replace only the Milvus URI and infrastructure, not chunk identifiers or
  database ownership boundaries.
