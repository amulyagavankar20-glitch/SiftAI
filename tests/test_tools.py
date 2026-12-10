import pytest
from tools.extraction import (
    clear_evidence_ledger,
    evidence_snapshot,
    extract_claims,
    check_contradictions,
    quote_supported_in_source,
    set_job_evidence_ledger,
    verify_claim_against_sources,
)
from tools.evaluation import evaluate_answer, finalize_report
from tools.ranking import rank_and_dedupe_sources, score_source
from tools.retrieval import fetch_page, parse_pdf
from tools.contradictions import detect_contradictions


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


def test_check_contradictions_empty_and_populated():
    assert check_contradictions.invoke({})["status"] == "empty"

    extract_claims.invoke(
        {
            "claims": [
                {
                    "claim": "Method A increases accuracy significantly on ImageNet.",
                    "quote": "Method A increases accuracy significantly on ImageNet.",
                    "source_url": "https://a.com",
                    "methodology": "Empirical",
                },
                {
                    "claim": "Method A decreases accuracy on ImageNet in follow-up studies.",
                    "quote": "Method A decreases accuracy on ImageNet in follow-up studies.",
                    "source_url": "https://b.com",
                    "methodology": "Empirical",
                },
            ]
        }
    )
    res = check_contradictions.invoke({})
    assert res["ledger_size"] == 2
    assert res["count"] >= 1
    assert isinstance(res["messages"], list)


def test_quote_supported_in_source_exact_and_missing():
    source = "Vision-language-action models map observations to robot actions using multimodal transformers."
    ok, score, note = quote_supported_in_source(
        "map observations to robot actions using multimodal transformers",
        source,
        min_len=10,
    )
    assert ok is True
    assert score >= 0.6

    ok2, score2, _ = quote_supported_in_source(
        "quantum entanglement explains blockchain throughput",
        source,
        min_len=10,
    )
    assert ok2 is False
    assert score2 < 0.85


def test_verify_claim_against_sources():
    sources = [
        {
            "id": "src-1",
            "url": "https://example.com/vla",
            "content": "Vision-language-action models map observations to robot actions.",
            "snippet": "",
        }
    ]
    claim = {
        "claim": "VLAs map observations to actions.",
        "quote": "map observations to robot actions",
        "source_id": "src-1",
        "source_url": "https://example.com/vla",
    }
    verified = verify_claim_against_sources(claim, sources)
    assert verified["verified"] is True
    assert verified["support_score"] > 0


def test_rank_and_dedupe_sources():
    question = "transformer architecture attention mechanism"
    sources = [
        {
            "id": "a",
            "title": "Attention Is All You Need",
            "url": "https://arxiv.org/abs/1706.03762",
            "snippet": "We propose a new simple network architecture, the Transformer.",
            "content": "The Transformer is based solely on attention mechanisms. " * 40,
            "published": "2017",
        },
        {
            "id": "b",
            "title": "Random blog post",
            "url": "https://example.com/blog",
            "snippet": "Some thoughts",
            "content": "short",
            "published": "Unknown",
        },
        {
            "id": "c",
            "title": "Attention Is All You Need",
            "url": "https://arxiv.org/abs/1706.03762/",
            "snippet": "duplicate",
            "content": "dup",
            "published": "2017",
        },
    ]
    ranked = rank_and_dedupe_sources(question, sources, max_keep=5)
    assert len(ranked) == 2
    assert ranked[0]["url"].startswith("https://arxiv.org")
    assert ranked[0]["rank_score"] >= ranked[1]["rank_score"]


def test_detect_contradictions_pairs():
    claims = [
        {"claim": "System X improves accuracy on GLUE", "source_url": "https://a.com"},
        {"claim": "System X decreases accuracy on GLUE", "source_url": "https://b.com"},
        {"claim": "Unrelated claim about weather models", "source_url": "https://c.com"},
    ]
    pairs = detect_contradictions(claims)
    assert len(pairs) >= 1


def test_evaluate_answer_empty_ledger():
    res = evaluate_answer.invoke(
        {
            "draft_summary": "Some draft",
            "sub_questions_covered": ["q1"],
        }
    )
    assert res["verdict"] == "revise"
    assert any("two distinct" in err for err in res["missing_evidence"])


def test_evaluate_answer_requires_verified_claims():
    # Unverified claims should not pass evaluation under the stricter policy.
    extract_claims.invoke(
        {
            "claims": [
                {"claim": "C1", "quote": "Q1", "source_url": "https://a.com", "verified": False},
                {"claim": "C2", "quote": "Q2", "source_url": "https://b.com", "verified": False},
            ]
        }
    )
    res = evaluate_answer.invoke(
        {
            "draft_summary": "Comprehensive summary backed by both sources.",
            "sub_questions_covered": ["q1", "q2"],
        }
    )
    assert res["verdict"] == "revise"
    assert res["supported_claims"] == 0


def test_finalize_report():
    extract_claims.invoke(
        {
            "claims": [
                {
                    "claim": "Python is dynamic.",
                    "quote": "Python supports dynamic typing.",
                    "source_url": "https://python.org",
                    "methodology": "Documentation",
                    "sample_size_or_dataset": "CPython 3.12",
                    "limitations": "GIL",
                    "publication_date": "2024",
                    "verified": True,
                }
            ]
        }
    )
    report = finalize_report.invoke(
        {
            "synthesis": "Python is a popular programming language.",
            "comparison_table_markdown": "| Language | Typing |\n|---|---|\n| Python | Dynamic |",
            "limitations_analysis": "Subject to GIL for CPU bound tasks.",
        }
    )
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
