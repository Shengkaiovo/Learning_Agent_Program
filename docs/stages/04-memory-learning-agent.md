# Stage 4: Memory-aware Learning Agent

## Outcome

Stage 4 adds a bounded LangGraph ReAct parent Agent around the existing Agentic RAG. PostgreSQL is
the canonical identity, run, memory, confirmation, and operation-audit store. Mem0 uses a dedicated
Milvus collection only as a rebuildable semantic index. The RAG and memory paths share one local,
normalized BGE-M3 instance per Agent process.

The intent-recognition seam already exists as `IntentResolver`; the current passthrough resolver
routes every valid request into ReAct and performs no classification.

## Identity and isolation

- `user_id`: stable UUID and mandatory ownership boundary.
- `run_id`: temporary conversation UUID and LangGraph `thread_id`.
- `agent_id`: fixed versioned namespace, currently `studypilot_learning_agent_v1`.
- Every Milvus search includes user, Agent, scope, and active-status filters.
- Every hit is joined to an active, unexpired PostgreSQL record with the same ownership fields.

## Memory lifecycle

Long-term memory accepts concrete profile, preference, learning-goal, self-reported-gap, and
learning-event facts. Exact user evidence is required. Only explicit, high-confidence preferences
or goals can be auto-saved; ambiguous candidates remain outside Milvus until the user confirms or
corrects them. Rejected fingerprints are suppressed.

Short-term turns live in the checkpoint. At the configured message or token bound, older turns are
converted to a structured summary while the most recent turns remain verbatim. The summary is also
stored as an expiring, run-scoped session memory. Chain-of-thought is never stored; tool traces keep
only action summaries and bounded observations.

Writes use deterministic operation IDs and a PostgreSQL side-effect ledger. PostgreSQL transitions
through index-pending/active/failed states around Mem0 operations. Search cache keys include user,
Agent, run, filters, query, limit, and threshold; any write invalidates that user's cache.

## Agent flow

1. Validate `user_id` and create or resume `run_id`.
2. Restore the PostgreSQL checkpoint and append the new user turn.
3. Call the passthrough intent interface.
4. Compact short-term state if its bounds are exceeded.
5. Prefetch long-term and run-scoped session memory.
6. Run at most four ReAct decisions: memory search, Agentic RAG, or final.
7. Extract durable memory candidates and request at most one confirmation per response.
8. Preserve a grounded RAG answer and citations exactly, then checkpoint the response.

The graph has a configurable whole-invocation timeout. A timeout or failure marks the operational
run failed while retaining its checkpoint; reuse the same `run_id` to retry. A successful turn marks
the run completed, and a later follow-up can set it running again.

## Verification evidence

- Alembic revision `0005_learning_memory` was applied to the local PostgreSQL database.
- Real Mem0 add, cross-process search, update, history, and ownership-filter paths were exercised.
- The real parent graph recovered typed Pydantic state from PostgreSQL checkpoints.
- A live run retrieved the user's preference, called RAG with bounded actions, and persisted a
  structured final response. The tested random-forest question correctly returned insufficient
  textbook evidence rather than fabricating an answer.
- Unit tests cover ownership-filtered canonical joins, Milvus Lite load-before-operation behavior,
  serializer allowlisting, intent passthrough, grounded-answer preservation, and multi-turn
  checkpoint state.

The live evidence above is a development smoke test, not a completed Learning-Agent quality
benchmark. Stage 5 should add versioned multi-turn memory and answer evaluations before reporting
product-level quality.
