# SiftAI Roadmap

## Completed on `feat/evidence-first-upgrade`

- LangGraph nodes with conditional follow-up retrieval
- Per-job evidence ledger + quote-in-source claim verification
- Source ranking and deduplication
- Contradiction detection
- Knowledge graph relations beyond flat `supports`
- SQLite durable jobs / events / evidence
- Token usage tracking
- Expanded evaluation harness

## Next (still open)

### Retrieval depth
- Jina Reader / Firecrawl integration
- Better PDF section extraction
- Canonical URL handling and stronger domain allow/deny lists

### Verification quality
- Optional embedding similarity layer for paraphrase support
- LLM-as-judge verifier with a strict, citation-only prompt
- Per-sentence citation alignment in the final report

### Product surface
- True SSE streaming endpoint
- Dashboard showing live stages, evidence ledger, and verification badges
- Clear incomplete / low-confidence UI states

### Scale
- PostgreSQL + Redis worker queue
- LangGraph checkpoints / resume
- Multi-user auth isolation

## Definition of done for a strong portfolio version

- Every displayed factual claim maps to a verified quote
- Weak evidence triggers bounded follow-up search
- Evaluation suite (≥20 questions) reports citation + claim metrics honestly
- Jobs survive process restart
- UI exposes stages, sources, and verification status
