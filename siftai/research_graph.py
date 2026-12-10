from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from .config import DEFAULT_GROQ_MODEL, DEFAULT_MAX_OUTPUT_TOKENS
from .knowledge_graph import save_research_graph
from schemas.research import ResearchState
from tools.contradictions import contradiction_summary
from tools.evaluation import evaluate_answer, finalize_report
from tools.extraction import (
    extract_claims,
    extract_claims_from_source,
    get_evidence_ledger,
    set_job_evidence_ledger,
    verify_claim_against_sources,
)
from tools.ranking import rank_and_dedupe_sources
from tools.retrieval import fetch_page
from tools.search import web_search

EventSink = Callable[[str, Dict[str, Any]], None]


def _emit(sink: EventSink, event_type: str, data: Dict[str, Any]) -> None:
    sink(event_type, data)


def _accumulate_tokens(state: ResearchState, response: Any) -> Dict[str, int]:
    usage = dict(state.get("token_usage") or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
    meta = getattr(response, "response_metadata", None) or {}
    token_usage = meta.get("token_usage") or meta.get("usage") or {}
    in_tok = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
    out_tok = int(token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0)
    usage["input_tokens"] = usage.get("input_tokens", 0) + in_tok
    usage["output_tokens"] = usage.get("output_tokens", 0) + out_tok
    usage["total_tokens"] = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
    return usage


def build_research_graph(
    model_name: str = DEFAULT_GROQ_MODEL,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    event_sink: EventSink | None = None,
):
    sink = event_sink or (lambda _event_type, _data: None)
    llm = ChatGroq(
        model=model_name,
        temperature=0.0,
        max_tokens=max_output_tokens,
        timeout=30,
        max_retries=0,
    )

    def retrieve(state: ResearchState) -> Dict[str, Any]:
        question = state["question"]
        followup = state.get("followup_rounds", 0)
        _emit(sink, "agent_started", {"agent": "Paper Retrieval Agent", "followup": followup})

        # Targeted follow-up queries when previous evidence was weak.
        missing = state.get("missing_evidence") or []
        if followup and missing:
            query = f"{question} {missing[0][:80]}"
        else:
            query = question

        search_result = web_search.invoke({"query": query, "max_results": 5})
        results = search_result.get("results", [])
        existing = list(state.get("sources") or [])
        existing_urls = {s.get("url") for s in existing}

        candidates: List[Tuple[int, Dict[str, Any]]] = []
        offset = len(existing)
        for index, result in enumerate(results[:5], 1):
            url = result.get("url")
            if not url or url in existing_urls:
                continue
            candidates.append((offset + index, result))

        def fetch_candidate(candidate: Tuple[int, Dict[str, Any]]):
            index, result = candidate
            fetched = fetch_page.invoke({"url": result["url"]})
            return index, result, fetched

        sources = list(existing)
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="paper-fetch") as pool:
            fetched_candidates = list(pool.map(fetch_candidate, candidates))

        for index, result, fetched in fetched_candidates:
            url = result.get("url", "")
            if not url:
                continue
            _emit(sink, "source_found", {"title": result.get("title", ""), "url": url})
            content = fetched.get("text") or result.get("snippet", "")
            sources.append(
                {
                    "id": f"src-{index}",
                    "title": result.get("title", ""),
                    "url": url,
                    "content": content[:5000],
                    "snippet": result.get("snippet", ""),
                    "published": result.get("published", "Unknown"),
                    "fetched": bool(content),
                }
            )

        ranked = rank_and_dedupe_sources(question, sources, max_keep=6)
        # Re-assign stable ids after ranking
        for i, src in enumerate(ranked, 1):
            src["id"] = f"src-{i}"

        _emit(
            sink,
            "agent_completed",
            {
                "agent": "Paper Retrieval Agent",
                "sources": len(ranked),
                "provider": search_result.get("provider"),
            },
        )
        queries = list(state.get("search_queries") or [])
        queries.append(query)
        return {
            "status": "searching",
            "sources": ranked,
            "search_queries": queries,
            "iteration": state.get("iteration", 0) + 1,
        }

    def extract(state: ResearchState) -> Dict[str, Any]:
        _emit(sink, "agent_started", {"agent": "Claim Extraction Agent"})
        question = state["question"]
        sources = state.get("sources") or []
        claims: List[Dict[str, Any]] = []

        for source in sources:
            extracted = extract_claims_from_source(source, question, max_claims=2)
            for claim in extracted:
                verified = verify_claim_against_sources(claim, sources)
                claims.append(verified)

        # Prefer verified claims; keep a few unverified for transparency.
        verified = [c for c in claims if c.get("verified")]
        unverified = [c for c in claims if not c.get("verified")]
        selected = verified[:8] + unverified[:2]

        # Record into the evidence ledger for downstream tools.
        if selected:
            extract_claims.invoke({"claims": selected})

        _emit(
            sink,
            "agent_completed",
            {
                "agent": "Claim Extraction Agent",
                "claims": len(selected),
                "verified": len(verified),
            },
        )
        return {"status": "extracting", "claims": selected}

    def summarize(state: ResearchState) -> Dict[str, Any]:
        _emit(sink, "agent_started", {"agent": "Summarization Agent"})
        claims = state.get("claims") or []
        verified_claims = [c for c in claims if c.get("verified")]
        evidence_blocks = verified_claims or claims

        if not evidence_blocks:
            # Fallback to ranked source snippets if extraction found nothing.
            evidence = "\n\n".join(
                f"Source {s['id']} ({s['url']}): {(s.get('content') or s.get('snippet') or '')[:1200]}"
                for s in (state.get("sources") or [])[:4]
            )
            constraint = (
                "Answer using only the supplied source content. "
                "Cite sources as [src-1], [src-2]. Do not invent facts."
            )
        else:
            evidence = "\n\n".join(
                f"[{c.get('source_id') or 'src'}] Claim: {c.get('claim')}\n"
                f"Quote: \"{c.get('quote')}\"\nURL: {c.get('source_url')}"
                for c in evidence_blocks[:8]
            )
            constraint = (
                "Answer the research question using ONLY the verified claims and quotes below. "
                "Cite with the source ids present in the evidence (e.g. [src-1]). "
                "Do not invent metrics, quotes, or citations. If evidence is incomplete, say so."
            )

        if not evidence.strip():
            draft = "No source content was retrieved."
            usage = state.get("token_usage") or {}
        else:
            response = llm.invoke(
                [
                    SystemMessage(content=f"You are the Summarization Agent. {constraint}"),
                    HumanMessage(content=f"Question: {state['question']}\n\nEvidence:\n{evidence}"),
                ]
            )
            draft = response.content if isinstance(response.content, str) else str(response.content)
            usage = _accumulate_tokens(state, response)

        _emit(sink, "agent_completed", {"agent": "Summarization Agent"})
        return {"status": "synthesizing", "answer": draft, "token_usage": usage}

    def verify(state: ResearchState) -> Dict[str, Any]:
        _emit(sink, "agent_started", {"agent": "Citation Verification Agent"})
        import re

        answer = state.get("answer", "") or ""
        sources = state.get("sources", []) or []
        claims = state.get("claims", []) or []
        source_map = {s.get("id"): s for s in sources}

        cited_ids = set(re.findall(r"\[([^\]\s]+)\]", answer))
        missing_evidence: List[str] = []
        unsupported: List[str] = []

        for cid in sorted(cited_ids):
            src = source_map.get(cid)
            if not src:
                unsupported.append(f"Citation {cid} references unknown source")
                continue
            content = (src.get("content") or "") + " " + (src.get("snippet") or "")
            if len(content.strip()) < 20:
                unsupported.append(f"Citation {cid} has insufficient source content")

        # Claim-level verification summary
        verified_claims = [c for c in claims if c.get("verified")]
        if claims and len(verified_claims) == 0:
            missing_evidence.append("No claims passed quote-in-source verification.")

        contradictions = contradiction_summary(claims)
        contradiction_msgs = contradictions.get("messages") or []

        evaluation = evaluate_answer.invoke(
            {
                "draft_summary": answer,
                "sub_questions_covered": [state["question"]],
            }
        )
        missing = list(evaluation.get("missing_evidence") or [])
        missing.extend(missing_evidence)
        missing.extend(unsupported)

        verdict = evaluation.get("verdict", "revise")
        if unsupported or (claims and not verified_claims):
            verdict = "revise"

        _emit(
            sink,
            "agent_completed",
            {
                "agent": "Citation Verification Agent",
                "verdict": verdict,
                "unsupported_citations": len(unsupported),
                "verified_claims": len(verified_claims),
                "contradictions": contradictions.get("count", 0),
                "citation_precision": evaluation.get("citation_precision", 0.0),
            },
        )
        return {
            "status": "verifying",
            "missing_evidence": missing,
            "contradictions": contradiction_msgs,
        }

    def knowledge_graph(state: ResearchState) -> Dict[str, Any]:
        _emit(sink, "agent_started", {"agent": "Knowledge Graph Agent"})
        claims = state.get("claims") or []
        # Build contradiction payload from messages already computed if present.
        contra_items = []
        for msg in state.get("contradictions") or []:
            contra_items.append({"claim_a": msg, "claim_b": "", "source_a": "unknown"})

        save_research_graph(
            state["question"],
            state.get("sources", []),
            claims=claims,
            contradictions=contra_items,
        )
        relationships = [
            f"- `{source['id']}` supports the research topic via `{source.get('title', '')}` "
            f"(rank={source.get('rank_score', 0):.2f})."
            for source in state.get("sources", [])
        ]
        for claim in claims[:6]:
            relationships.append(
                f"- `{claim.get('source_id')}` reports finding: {claim.get('claim', '')[:140]}"
            )
        _emit(
            sink,
            "agent_completed",
            {"agent": "Knowledge Graph Agent", "nodes": len(relationships)},
        )
        return {"status": "synthesizing", "search_queries": state.get("search_queries", []) + relationships}

    def maybe_followup(state: ResearchState) -> str:
        """Conditional edge: re-retrieve when evidence is weak and budget remains."""
        missing = state.get("missing_evidence") or []
        followups = state.get("followup_rounds", 0)
        max_followups = state.get("max_followups", 2)
        iteration = state.get("iteration", 0)
        max_iterations = state.get("max_iterations", 6)

        needs_more = any(
            key in m.lower()
            for m in missing
            for key in (
                "at least two",
                "multiple distinct",
                "no claims passed",
                "insufficient",
                "unverified",
            )
        )
        if needs_more and followups < max_followups and iteration < max_iterations:
            return "retrieve"
        return "finalize"

    def mark_followup(state: ResearchState) -> Dict[str, Any]:
        return {"followup_rounds": state.get("followup_rounds", 0) + 1, "status": "searching"}

    def finalize(state: ResearchState) -> Dict[str, Any]:
        limitations = "; ".join(state.get("missing_evidence", [])) or (
            "Evidence was checked with quote-in-source verification before synthesis."
        )
        if state.get("contradictions"):
            limitations += " Possible contradictions were flagged: " + "; ".join(
                state.get("contradictions", [])[:3]
            )

        report = finalize_report.invoke(
            {
                "synthesis": state.get("answer", ""),
                "comparison_table_markdown": "\n".join(
                    [
                        q
                        for q in (state.get("search_queries") or [])
                        if q.startswith("-")
                    ][:12]
                ),
                "limitations_analysis": limitations,
            }
        )
        _emit(
            sink,
            "answer_ready",
            {
                "citation_count": len(state.get("sources", [])),
                "verified_claims": len([c for c in (state.get("claims") or []) if c.get("verified")]),
                "token_usage": state.get("token_usage") or {},
            },
        )
        return {"status": "completed", "answer": report}

    graph = StateGraph(ResearchState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("extract", extract)
    graph.add_node("summarize", summarize)
    graph.add_node("verify", verify)
    graph.add_node("knowledge_graph", knowledge_graph)
    graph.add_node("mark_followup", mark_followup)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "extract")
    graph.add_edge("extract", "summarize")
    graph.add_edge("extract", "knowledge_graph")
    graph.add_edge("summarize", "verify")
    graph.add_edge("knowledge_graph", "verify")
    graph.add_conditional_edges(
        "verify",
        maybe_followup,
        {
            "retrieve": "mark_followup",
            "finalize": "finalize",
        },
    )
    graph.add_edge("mark_followup", "retrieve")
    graph.add_edge("finalize", END)
    return graph.compile()


def run_research_graph(
    question: str,
    model_name: str = DEFAULT_GROQ_MODEL,
    max_iterations: int = 6,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    max_followups: int = 2,
    event_sink: EventSink | None = None,
) -> ResearchState:
    # Ensure each run has an isolated evidence ledger.
    set_job_evidence_ledger([])

    graph = build_research_graph(
        model_name=model_name,
        max_output_tokens=max_output_tokens,
        event_sink=event_sink,
    )
    state: ResearchState = {
        "question": question,
        "status": "queued",
        "sources": [],
        "claims": [],
        "citations": [],
        "search_queries": [],
        "missing_evidence": [],
        "contradictions": [],
        "answer": "",
        "iteration": 0,
        "max_iterations": max_iterations,
        "followup_rounds": 0,
        "max_followups": max_followups,
        "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }
    return graph.invoke(state, config={"recursion_limit": max_iterations + 4})
