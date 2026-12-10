# SiftAI — Evidence-Grounded Research Pipeline

Evidence-first research pipeline that produces cited literature reviews with visible research activity.

SiftAI runs a bounded LangGraph workflow:

```text
retrieve → extract claims → (summarize ∥ knowledge_graph) → verify
                ↑________________________________| (follow-up if weak)
                                                 ↓
                                              finalize
```

Only the Summarization node calls the LLM. Retrieval, ranking, claim extraction,
quote-in-source verification, contradiction checks, and knowledge-graph updates
are deterministic stages.

## What improved on `feat/evidence-first-upgrade`

- **Real claim extraction** from source text with exact quotes
- **Strict quote-in-source verification** (exact / near-exact / high-overlap)
- **Source ranking + deduplication** (relevance, domain quality, recency, length)
- **Feedback loop**: re-search when evidence is weak (bounded follow-ups)
- **Contradiction detection** across opposing claims
- **Richer knowledge graph** (supports, uses_method, uses_dataset, reports_finding, contradicts)
- **Durable SQLite job store** for jobs, events, evidence, and reports
- **Token usage tracking** on completed jobs
- **Stronger evaluation harness** (citation precision + claim verification rate)

## Documentation

- [Product requirements](docs/PRD.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Roadmap](docs/ROADMAP.md)
- [Development guide](docs/DEVELOPMENT.md)

## Run locally

```bash
pip install -r requirements.txt
cp .env.example .env   # set GROQ_API_KEY (and optional TAVILY_API_KEY / SIFTAI_API_KEY)
python -m uvicorn siftai.api:app --host 127.0.0.1 --port 8000
```

Dashboard: http://127.0.0.1:8000

## Evaluation

```bash
export GROQ_API_KEY=...
python scripts/eval_citations.py
```

Metrics reported:
- Citation precision (cited ids resolve to real sources with content)
- Claim verification rate (quote supported by source text)
- Combined faithfulness proxy

## API (high level)

- `POST /api/research` — start job
- `GET /api/research/{id}` — snapshot (status, events, evidence, report, token_usage)
- `GET /api/research/{id}/events` — event history
- `GET /api/research` — recent jobs
- `POST /api/research/{id}/cancel`
- `POST /api/research/{id}/retry`
- `GET /health`

Send `X-API-Key` when `SIFTAI_API_KEY` is configured.

## Design principles

1. Evidence before synthesis
2. Explicit typed state
3. Bounded autonomy (time, iterations, follow-ups, tokens)
4. Provider independence (Tavily → DDGS)
5. Observable stages via structured events
6. Job isolation (per-job evidence ledger + durable storage)

## Licence

MIT. See `LICENSE`.
