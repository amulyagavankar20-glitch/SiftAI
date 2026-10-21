import pytest
from tools.extraction import (
    clear_evidence_ledger,
    evidence_snapshot,
    extract_claims,
    check_contradictions,
    get_evidence_ledger,
    set_job_evidence_ledger,
)
from tools.evaluation import evaluate_answer, finalize_report
from tools.retrieval import fetch_page, parse_pdf
from tools.search import web_search


@pytest.fixture(autouse=True)
def reset_ledger():
    clear_evidence_ledger()
    set_job_evidence_ledger([])
    yield
    clear_evidence_ledger()
    set_job_evidence_ledger(None)


def test_extract_claims_with_list():
    claims_data = [
        {
            "claim": "Python was created by Guido van Rossum.",
            "quote": "Guido van Rossum began working on Python in the late 1980s.",
            "source_url": "https://en.wikipedia.org/wiki/Python_(programming_language)",
            "confidence": "high",
        }
    ]
    result = extract_claims.invoke({"claims": claims_data})
    assert result["status"] == "success"
    assert result["added_claims"] == 1
    assert result["total_ledger_entries"] == 1
    assert result["recorded_claims"][0]["claim"] == "Python was created by Guido van Rossum."

    snapshot = evidence_snapshot()
    assert len(snapshot) == 1
    assert snapshot[0]["source_url"] == "https://en.wikipedia.org/wiki/Python_(programming_language)"


def test_extract_claims_single_dict_and_field_normalization():
    single_claim = {
        "url": "https://example.com/research",
        "snippet": "Researchers discovered key evidence.",
        "confidence": "HIGH",
    }
    result = extract_claims.invoke({"claims": single_claim})
    assert result["status"] == "success"
    assert result["added_claims"] == 1
    assert result["recorded_claims"][0]["source_url"] == "https://example.com/research"
    assert result["recorded_claims"][0]["confidence"] == "high"


def test_check_contradictions():
    assert check_contradictions.invoke({})["status"] == "empty"

    extract_claims.invoke({
        "claims": [
            {
                "claim": "Claim 1",
                "quote": "Quote 1",
                "source_url": "https://a.com",
                "methodology": "Empirical",
            },
            {
                "claim": "Claim 2",
                "quote": "Quote 2",
                "source_url": "https://b.com",
                "methodology": "Empirical",
            },
            {
                "claim": "Claim 3",
                "quote": "Quote 3",
                "source_url": "https://c.com",
                "methodology": "Theoretical",
            },
        ]
    })
    res = check_contradictions.invoke({})
    assert res["ledger_size"] == 3
    assert res["evidence_by_methodology"]["Empirical"] == 2
    assert res["evidence_by_methodology"]["Theoretical"] == 1


def test_evaluate_answer_empty_ledger():
    res = evaluate_answer.invoke({
        "draft_summary": "Some draft",
        "sub_questions_covered": ["q1"],
    })
    assert res["verdict"] == "revise"
    assert any("two distinct" in err for err in res["missing_evidence"])


def test_evaluate_answer_empty_summary():
    extract_claims.invoke({
        "claims": [
            {"claim": "C1", "quote": "Q1", "source_url": "https://a.com"},
            {"claim": "C2", "quote": "Q2", "source_url": "https://b.com"},
        ]
    })
    res = evaluate_answer.invoke({
        "draft_summary": "",
        "sub_questions_covered": ["q1"],
    })
    assert res["verdict"] == "revise"
    assert "Draft summary is empty. Provide an evidence-backed summary." in res["unsupported_claims"]


def test_evaluate_answer_passing():
    extract_claims.invoke({
        "claims": [
            {"claim": "C1", "quote": "Q1", "source_url": "https://a.com"},
            {"claim": "C2", "quote": "Q2", "source_url": "https://b.com"},
        ]
    })
    res = evaluate_answer.invoke({
        "draft_summary": "Comprehensive summary backed by both sources.",
        "sub_questions_covered": ["q1", "q2"],
    })
    assert res["verdict"] == "pass"
    assert res["missing_evidence"] == []
    assert res["unsupported_claims"] == []


def test_finalize_report():
    extract_claims.invoke({
        "claims": [
            {
                "claim": "Python is dynamic.",
                "quote": "Python supports dynamic typing.",
                "source_url": "https://python.org",
                "methodology": "Documentation",
                "sample_size_or_dataset": "CPython 3.12",
                "limitations": "GIL",
                "publication_date": "2024",
            }
        ]
    })
    report = finalize_report.invoke({
        "synthesis": "Python is a popular programming language.",
        "comparison_table_markdown": "| Language | Typing |\n|---|---|\n| Python | Dynamic |",
        "limitations_analysis": "Subject to GIL for CPU bound tasks.",
    })
    assert "# Research Report" in report
    assert "Python is a popular programming language." in report
    assert "Python is dynamic." in report
    assert "https://python.org" in report


def test_fetch_page_invalid_scheme():
    res = fetch_page.invoke({"url": "file:///etc/passwd"})
    assert "error" in res
    assert "Invalid URL scheme" in res["error"]


def test_parse_pdf_nonexistent_file():
    res = parse_pdf.invoke({"url_or_path": "non_existent_file.pdf"})
    assert "error" in res
    assert "File not found" in res["error"]
