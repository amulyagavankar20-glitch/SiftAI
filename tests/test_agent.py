import pytest
from siftai.agent import AGENT_ROLES, build_research_agent
from langchain.agents import AgentExecutor
from siftai.research_graph import build_research_graph


def test_build_research_agent(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy_groq_key")
    executor = build_research_agent(
        model_name="openai/gpt-oss-120b",
        temperature=0.0,
        max_iterations=5,
    )
    assert isinstance(executor, AgentExecutor)
    assert len(executor.tools) == 7
    tool_names = [tool.name for tool in executor.tools]
    assert "web_search" in tool_names
    assert "fetch_page" in tool_names
    assert "parse_pdf" in tool_names
    assert "extract_claims" in tool_names
    assert "check_contradictions" in tool_names
    assert "evaluate_answer" in tool_names
    assert "finalize_report" in tool_names
    assert executor.max_iterations == 5
    assert AGENT_ROLES == (
        "Paper Retrieval Agent",
        "Summarization Agent",
        "Citation Verification Agent",
        "Knowledge Graph Agent",
    )


def test_build_research_graph(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "dummy_groq_key")
    graph = build_research_graph(model_name="openai/gpt-oss-120b")
    assert set(graph.nodes) - {"__start__"} == {
        "retrieve",
        "summarize",
        "verify",
        "knowledge_graph",
        "finalize",
    }
