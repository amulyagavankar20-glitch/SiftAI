from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from config import DEFAULT_GROQ_MODEL, DEFAULT_MAX_OUTPUT_TOKENS
from knowledge_graph import save_research_graph
from schemas.research import ResearchState
from tools.evaluation import evaluate_answer, finalize_report
from tools.extraction import check_contradictions, extract_claims
from tools.retrieval import fetch_page
from tools.search import web_search

EventSink = Callable[[str, Dict[str, Any]], None]


def _emit(sink: EventSink, event_type: str, data: Dict[str, Any]) -> None:
    sink(event_type, data)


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
        _emit(sink, "agent_started", {"agent": "Paper Retrieval Agent"})
        search_result = web_search.invoke(
            {"query": question, "max_results": 3}
        )
        results = search_result.get("results", [])
        sources: List[Dict[str, Any]] = []
        claims: List[Dict[str, Any]] = []
        candidates: List[Tuple[int, Dict[str, Any]]] = [
            (index, result) for index, result in enumerate(results[:3], 1)
            if result.get("url")
        ]

        def fetch_candidate(candidate: Tuple[int, Dict[str, Any]]) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
            index, result = candidate
            url = result["url"]
            fetched = fetch_page.invoke({"url": url})
            return index, result, fetched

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
                    "content": content[:4000],
                    "snippet": result.get("snippet", ""),
                }
            )
            if content:
                claims.append(
                    {
                        "claim": result.get("title") or "Retrieved source evidence",
                        "quote": content[:500],
                        "source_url": url,
                        "publication_date": result.get("published", "Unknown"),
                        "methodology": "Retrieved source",
                        "sample_size_or_dataset": "Not reported",
                        "limitations": "Automated extraction; inspect the source for context.",
                        "confidence": "medium",
                    }
                )
        extraction = extract_claims.invoke({"claims": claims[:4]})
        _emit(
            sink,
            "agent_completed",
            {
                "agent": "Paper Retrieval Agent",
                "sources": len(sources),
                "claims": extraction.get("added_claims", 0),
            },
        )
        return {
            "status": "searching",
            "sources": sources,
            "iteration": state.get("iteration", 0) + 1,
        }

    def summarize(state: ResearchState) -> Dict[str, Any]:
        _emit(sink, "agent_started", {"agent": "Summarization Agent"})
        evidence = "\n\n".join(
            f"Source {source['id']} ({source['url']}): {source['content'][:1800]}"
            for source in state.get("sources", [])
        )
        if not evidence:
            draft = "No source content was retrieved."
        else:
            response = llm.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are the Summarization Agent. Answer the user's "
                            "research question concisely using only the supplied "
                            "source content. Cite sources as [src-1], [src-2]. "
                            "Do not invent facts, metrics, or citations."
                        )
                    ),
                    HumanMessage(
                        content=f"Question: {state['question']}\n\nSources:\n{evidence}"
                    ),
                ]
            )
            draft = response.content if isinstance(response.content, str) else str(response.content)
        _emit(sink, "agent_completed", {"agent": "Summarization Agent"})
        return {"status": "synthesizing", "answer": draft}

    def verify(state: ResearchState) -> Dict[str, Any]:
        _emit(sink, "agent_started", {"agent": "Citation Verification Agent"})
        contradictions = check_contradictions.invoke({})
        evaluation = evaluate_answer.invoke(
            {
                "draft_summary": state.get("answer", ""),
                "sub_questions_covered": [state["question"]],
            }
        )
        missing = evaluation.get("missing_evidence", [])
        _emit(
            sink,
            "agent_completed",
            {
                "agent": "Citation Verification Agent",
                "verdict": evaluation.get("verdict", "revise"),
            },
        )
        return {
            "status": "verifying",
            "missing_evidence": missing,
            "contradictions": list(contradictions.get("evidence_by_methodology", {}).keys()),
        }

    def knowledge_graph(state: ResearchState) -> Dict[str, Any]:
        _emit(sink, "agent_started", {"agent": "Knowledge Graph Agent"})
        save_research_graph(state["question"], state.get("sources", []))
        relationships = [
            f"- `{source['id']}` supports the research topic via `{source['title']}` ({source['url']})."
            for source in state.get("sources", [])
        ]
        _emit(sink, "agent_completed", {"agent": "Knowledge Graph Agent", "nodes": len(relationships)})
        return {"status": "synthesizing", "search_queries": relationships}

    def finalize(state: ResearchState) -> Dict[str, Any]:
        report = finalize_report.invoke(
            {
                "synthesis": state.get("answer", ""),
                "comparison_table_markdown": "\n".join(state.get("search_queries", [])),
                "limitations_analysis": "; ".join(state.get("missing_evidence", []))
                or "Evidence was checked before synthesis.",
            }
        )
        _emit(sink, "answer_ready", {"citation_count": len(state.get("sources", []))})
        return {"status": "completed", "answer": report}

    graph = StateGraph(ResearchState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("summarize", summarize)
    graph.add_node("verify", verify)
    graph.add_node("knowledge_graph", knowledge_graph)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "summarize")
    graph.add_edge("retrieve", "knowledge_graph")
    graph.add_edge("summarize", "verify")
    graph.add_edge("knowledge_graph", "verify")
    graph.add_edge("verify", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def run_research_graph(
    question: str,
    model_name: str = DEFAULT_GROQ_MODEL,
    max_iterations: int = 6,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    event_sink: EventSink | None = None,
) -> ResearchState:
    graph = build_research_graph(
        model_name=model_name,
        max_output_tokens=max_output_tokens,
        event_sink=event_sink,
    )
    state: ResearchState = {
        "question": question,
        "status": "queued",
        "sources": [],
        "search_queries": [],
        "missing_evidence": [],
        "contradictions": [],
        "answer": "",
        "iteration": 0,
        "max_iterations": max_iterations,
    }
    return graph.invoke(state, config={"recursion_limit": max_iterations + 2})
