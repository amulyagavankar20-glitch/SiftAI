import pytest
from schemas.evidence import (
    ClaimRecord,
    SearchInput,
    ResearchSubQuestion,
    ResearchPlan,
    AnswerEvaluation,
)
from schemas.research import (
    SourceRecord,
    CitationRecord,
    new_research_state,
    state_snapshot,
)


def test_claim_record_validation():
    record = ClaimRecord(
        claim="Transformers scale effectively.",
        quote="Transformers demonstrate remarkable scaling properties.",
        source_url="https://arxiv.org/abs/1706.03762",
        confidence="high",
    )
    assert record.claim == "Transformers scale effectively."
    assert record.confidence == "high"
    assert record.publication_date == "Unknown"


def test_claim_record_defaults():
    record = ClaimRecord(
        claim="Test claim",
        quote="Test quote",
        source_url="https://example.com",
    )
    assert record.confidence == "medium"
    assert record.methodology == "N/A"


def test_search_input_validation():
    s_in = SearchInput(query="LangGraph multi-agent architecture", max_results=3)
    assert s_in.query == "LangGraph multi-agent architecture"
    assert s_in.max_results == 3

    with pytest.raises(Exception):
        SearchInput(query="", max_results=3)


def test_research_state_creation_and_snapshot():
    state = new_research_state(
        job_id="job-123",
        question="How does retrieval-augmented generation work?",
        model="test-model",
        max_iterations=8,
    )
    assert state["job_id"] == "job-123"
    assert state["status"] == "queued"
    assert state["max_iterations"] == 8

    snapshot = state_snapshot(state)
    assert snapshot["job_id"] == "job-123"
    assert snapshot["sources"] == []
    assert snapshot["citations"] == []
