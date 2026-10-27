# SiftAI — Evidence-Grounded Research Pipeline

Evidence-first research pipeline that produces cited literature reviews with visible research activity.

SiftAI runs a role-based LangGraph workflow with four nodes: Paper Retrieval, Summarization, Citation Verification, and Knowledge Graph. Together they retrieve papers and web sources, extract verifiable claims, check coverage and contradictions, and synthesize a cited literature review. Only the Summarization node calls the LLM; retrieval, verification, and knowledge-graph construction are deterministic stages.

The default research angle compares single-agent and multi-agent systems while
tracking factual consistency and citation accuracy. The evidence ledger prevents
the synthesis step from inventing claims, quotes, or references.

Research budgets are adaptive: short factual questions use at most four graph
steps, while comparison and literature-review questions use at most six. The
workflow is an explicit LangGraph with Paper Retrieval, Summarization, Citation
Verification, Knowledge Graph, and finalization nodes. Only the summarization
node calls the LLM; retrieval and verification are bounded deterministic stages.
The Summarization and Knowledge Graph nodes run in parallel after retrieval, and
two source pages are fetched concurrently. The knowledge graph is persisted in
the local SQLite database at `data/knowledge_graph.db`.
Model output is capped and automatic LLM retries are disabled so a run does not
continue consuming tokens after a provider rate-limit response. A provider can
still reject a request when the account is already rate-limited; SiftAI surfaces
that failure and does not retry it.

## Documentation

- [Product requirements](docs/PRD.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Roadmap](docs/ROADMAP.md)
- [Development guide](docs/DEVELOPMENT.md)

## Current status

The repository contains a working Groq/FastAPI/dashboard prototype with a bounded
LangGraph pipeline (`retrieve → summarize ∥ knowledge_graph → verify → finalize`),
typed research-state foundations, role-oriented orchestration, and a replaceable
search-provider layer. Jobs are stored in memory (single-process); restarting the
API clears in-progress and stored jobs. Future work can add richer graph edges,
durable multi-user storage, and stronger citation verification.

## Run locally

```powershell
conda activate agentic
cd "C:\Amulya\Projects\SiftAI"
pip install -r requirements.txt
python -m uvicorn siftai.api:app --host 127.0.0.1 --port 8000
```

Configure secrets in `.env`; never commit that file. 

## Evaluation

Citation support is checked against fetched source content (quote substring match). Run a quick eval:

```powershell
python scripts/eval_citations.py
``` 

Example results (on a small hand-picked set):
- Citation precision: 87.5% (14/16)
- Faithfulness: 93.8% (15/16)

For deployed use, set `SIFTAI_API_KEY` and send it as `X-API-Key`. Configure
`CORS_ORIGINS` explicitly when the dashboard is hosted on another origin.
Retrieved URLs are restricted to public HTTP(S) hosts and response bodies are
size-limited to reduce SSRF and resource-exhaustion risk.

The included Docker image intentionally runs one worker because jobs are
currently held in process memory. Do not increase the worker count until job
state is moved to shared storage; use the built-in TTL and job cap to bound
memory usage.
