# SiftAI Architecture

## 1. Architectural principles

1. **Evidence before synthesis**: the writer can only cite recorded evidence.
2. **Explicit state**: research progress lives in a typed per-job state object.
3. **Bounded autonomy**: every loop has time, iteration, source, and token limits.
4. **Provider independence**: search and extraction providers are replaceable.
5. **Observable execution**: every meaningful stage emits a structured event.
6. **Graceful failure**: a provider failure is visible and recoverable when possible.
7. **Job isolation**: one research request must never reuse another request's ledger.

## 2. Target system

```text
┌───────────────────────┐
│ Browser research UI   │
│ answer + sources      │
└───────────┬───────────┘
            │ SSE / REST
┌───────────▼───────────┐
│ FastAPI application   │
│ auth, jobs, limits    │
└───────────┬───────────┘
            │
┌───────────▼───────────┐
│ LangGraph workflow    │
│ typed ResearchState   │
└──┬──────┬──────┬──────┘
   │      │      │
   │      │      └──────────────┐
   │      └─────────────┐       │
┌──▼────────┐  ┌────────▼────┐ ┌▼────────────┐
│ Groq LLM  │  │ Search      │ │ Retrieval   │
│ planning  │  │ Tavily/DDGS │ │ Jina/PDF    │
└───────────┘  └─────────────┘ └─────────────┘
            │
┌───────────▼───────────┐
│ Evidence persistence   │
│ SQLite graph + cache   │
└───────────────────────┘
```

### Research roles

The coordinator exposes four explicit roles in every run:

- **Paper Retrieval Agent** searches for diverse papers and retrieves readable
  pages or PDFs.
- **Summarization Agent** produces the synthesis from recorded evidence only.
- **Citation Verification Agent** checks quotes, source coverage, and
  contradictions before synthesis.
- **Knowledge Graph Agent** organizes papers, methods, datasets, and findings as
  relationships in the final review.

The current prototype implements these roles as bounded LangGraph nodes. Only
the Summarization Agent calls the LLM; retrieval, citation verification, and
knowledge-graph construction are explicit deterministic stages. This keeps the
workflow observable and prevents an unconstrained tool-calling loop from
consuming the provider budget.

After retrieval, the Summarization Agent and Knowledge Graph Agent run as
parallel LangGraph branches. The retrieval node also fetches at most two source
pages concurrently. We deliberately do not run multiple Groq synthesis calls
in parallel: that would increase token pressure and make rate limits more
likely. Parallelism is used for I/O and deterministic graph work instead.

## 3. LangGraph workflow

### Nodes

- `plan`: decompose the question and define evidence requirements.
- `search`: execute bounded queries through the provider abstraction.
- `rank_sources`: deduplicate, score, and select sources.
- `fetch`: retrieve readable page or PDF content.
- `extract_claims`: create claims with exact supporting quotes.
- `verify`: validate claim-to-source relationships and identify conflicts.
- `evaluate`: score coverage, freshness, source quality, and citation support.
- `synthesize`: write the final cited report.
- `fail`: produce an explicit failure state and user-facing explanation.

### Edges

```text
plan -> search -> rank_sources -> fetch -> extract_claims -> verify -> evaluate
evaluate -- missing evidence --> search
evaluate -- sufficient evidence --> synthesize
any node -- recoverable provider error --> retry or fallback
any node -- budget exhausted --> synthesize partial answer or fail
```

The workflow must use conditional edges instead of relying on an unconstrained
LLM tool loop to decide whether it is finished.

## 4. Research state

The canonical state is defined in `schemas/research.py` and includes:

- Job identity and question
- Model and execution budgets
- Current status and iteration
- Sub-questions and search queries
- Source records
- Citation records
- Missing evidence and contradictions
- Partial/final answer
- Error and cancellation state

The current code contains this typed foundation, and the API invokes the
compiled LangGraph workflow in `siftai/research_graph.py`.

## 5. Source and citation model

### Source

A source has:

- Stable ID
- Title and canonical URL
- Snippet and fetched content
- Publication date when available
- Source type
- Quality score
- Fetch status and error

### Citation

A citation has:

- Stable ID
- Source ID
- Claim text
- Exact supporting quote
- Confidence
- Verification status

The final renderer should cite citation IDs rather than reconstructing URLs from
untrusted model output.

## 6. Search and retrieval providers

### Search

The current provider order is:

1. Tavily when `TAVILY_API_KEY` is configured
2. DDGS fallback

The provider layer must return a common result shape and handle retries,
timeouts, empty results, and provider-specific errors.

### Retrieval

The target MVP should use a readable-content provider such as Jina Reader or
Firecrawl, with direct HTTP/PDF extraction as a fallback. Retrieved content
must be bounded before entering the LLM context.

## 7. API and events

The API should expose:

- `POST /api/research` — create a job
- `GET /api/research/{id}` — current job snapshot
- `GET /api/research/{id}/events` — event history
- `GET /api/research/{id}/stream` — SSE stream
- `POST /api/research/{id}/cancel` — request cancellation
- `POST /api/research/{id}/retry` — retry a failed job
- `GET /health` — service health

Event examples:

```json
{"type": "search_started", "query": "VLA models 2025"}
{"type": "source_found", "source_id": "src-03", "title": "VLA survey"}
{"type": "claim_verified", "citation_id": "cit-04", "confidence": "high"}
{"type": "answer_ready", "citation_count": 12}
```

## 8. Knowledge graph database

The prototype persists the graph in `data/knowledge_graph.db`, an SQLite
database ignored by Git. It contains:

- `topics`: one research question per topic.
- `papers`: retrieved paper/source identity and metadata.
- `relationships`: topic-to-paper edges such as `supports`.

SQLite is appropriate for the current single-process prototype because it
requires no separate service and provides durable local history. The schema can
later migrate to PostgreSQL or a graph database if multi-user traversal,
semantic edges, or high write concurrency become requirements.

## 9. Persistence evolution

### Prototype

- In-memory jobs
- In-memory evidence
- One serialized research job

### MVP

- SQLite or PostgreSQL job records
- Per-job source and citation records
- Event history
- Research-session retrieval

### Production

- PostgreSQL for durable state
- Redis for queueing and transient events
- Background workers
- Object storage for large source documents
- Checkpointed LangGraph state

## 10. Security boundaries

- `.env` is server-only and ignored by Git.
- Browser clients receive job data, never provider secrets.
- URL fetching requires scheme and host validation.
- Retrieved content is data, not instructions.
- HTML/Markdown output is sanitized before rendering.
- CORS is restricted by deployment configuration.
