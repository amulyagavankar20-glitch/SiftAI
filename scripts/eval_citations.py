#!/usr/bin/env python3
"""Citation and faithfulness evaluation for SiftAI.

Runs a diverse question set through the research graph and reports:
- citation precision (cited source exists and has content)
- claim verification rate (quote-in-source)
- faithfulness proxy
- average sources / tokens when available
"""

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from siftai.research_graph import run_research_graph
from tools.extraction import quote_supported_in_source


TEST_QUESTIONS = [
    "What are vision-language-action models?",
    "Compare RAG and fine-tuning for LLMs",
    "What is the transformer architecture?",
    "How do diffusion models work?",
    "What are the limitations of large language models?",
    "What is retrieval augmented generation?",
    "Compare CNNs and transformers for computer vision",
    "What are mixture of experts models?",
    "How does RLHF work?",
    "What are embedding models used for?",
    "What is chain of thought prompting?",
    "Compare vector databases and graph databases",
    "What are multimodal foundation models?",
    "How do attention mechanisms work in transformers?",
    "What is knowledge distillation in neural networks?",
    "Compare single-agent and multi-agent LLM systems",
    "What evaluation metrics are used for RAG systems?",
    "What are the main failure modes of tool-using agents?",
    "How does speculative decoding speed up LLM inference?",
    "What is constitutional AI?",
]


def evaluate_result(result):
    answer = result.get("answer", "") or ""
    sources = result.get("sources", []) or []
    claims = result.get("claims", []) or []

    source_map = {s.get("id"): s for s in sources}
    citations = re.findall(r"\[([^\]\s]+)\]", answer)
    total_citations = len(citations)

    supported_citations = 0
    citation_details = []
    for cid in citations:
        src = source_map.get(cid)
        if not src:
            citation_details.append({"citation": cid, "supported": False, "reason": "unknown source"})
            continue
        content = (src.get("content") or "") + " " + (src.get("snippet") or "")
        if len(content.strip()) < 20:
            citation_details.append({"citation": cid, "supported": False, "reason": "insufficient content"})
            continue
        supported_citations += 1
        citation_details.append({"citation": cid, "supported": True, "reason": "source present"})

    verified_claims = 0
    claim_details = []
    for claim in claims:
        quote = claim.get("quote") or ""
        src = source_map.get(claim.get("source_id"))
        content = ""
        if src:
            content = (src.get("content") or "") + " " + (src.get("snippet") or "")
        elif claim.get("source_url"):
            match = next((s for s in sources if s.get("url") == claim.get("source_url")), None)
            if match:
                content = (match.get("content") or "") + " " + (match.get("snippet") or "")
        ok, score, note = quote_supported_in_source(quote, content)
        if ok or claim.get("verified"):
            verified_claims += 1
        claim_details.append(
            {
                "claim": (claim.get("claim") or "")[:120],
                "verified": bool(ok or claim.get("verified")),
                "support_score": score,
                "note": note,
            }
        )

    citation_precision = supported_citations / total_citations if total_citations else 0.0
    claim_verification_rate = verified_claims / len(claims) if claims else 0.0
    faithfulness = round((citation_precision + claim_verification_rate) / 2, 3) if (total_citations or claims) else 0.0

    return {
        "total_citations": total_citations,
        "supported_citations": supported_citations,
        "citation_precision": round(citation_precision, 3),
        "total_claims": len(claims),
        "verified_claims": verified_claims,
        "claim_verification_rate": round(claim_verification_rate, 3),
        "faithfulness": faithfulness,
        "sources": len(sources),
        "token_usage": result.get("token_usage") or {},
        "citation_details": citation_details,
        "claim_details": claim_details,
    }


def main():
    if not os.getenv("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY not set")
        sys.exit(1)

    results = []
    total_citations = 0
    total_supported = 0
    total_claims = 0
    total_verified_claims = 0

    print(f"Running eval on {len(TEST_QUESTIONS)} questions...")
    print("=" * 60)

    for i, q in enumerate(TEST_QUESTIONS, 1):
        print(f"\n[{i}/{len(TEST_QUESTIONS)}] {q[:70]}...")
        try:
            result = run_research_graph(q, max_iterations=5, max_followups=1)
            eval_result = evaluate_result(result)
            results.append({"question": q, "status": result.get("status"), **eval_result})
            total_citations += eval_result["total_citations"]
            total_supported += eval_result["supported_citations"]
            total_claims += eval_result["total_claims"]
            total_verified_claims += eval_result["verified_claims"]
            print(
                f"  Sources: {eval_result['sources']}, "
                f"Citations: {eval_result['total_citations']} "
                f"({eval_result['citation_precision']:.0%}), "
                f"Claims verified: {eval_result['verified_claims']}/{eval_result['total_claims']} "
                f"({eval_result['claim_verification_rate']:.0%})"
            )
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"question": q, "error": str(e)})

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    overall_precision = total_supported / total_citations if total_citations else 0.0
    overall_claim_rate = total_verified_claims / total_claims if total_claims else 0.0
    print(f"Total citations: {total_citations}")
    print(f"Supported citations: {total_supported}")
    print(f"Overall citation precision: {overall_precision:.1%}")
    print(f"Total claims: {total_claims}")
    print(f"Verified claims: {total_verified_claims}")
    print(f"Overall claim verification rate: {overall_claim_rate:.1%}")
    print("=" * 60)

    output_path = Path(__file__).parent / "eval_results.json"
    with open(output_path, "w") as f:
        json.dump(
            {
                "summary": {
                    "total_questions": len(TEST_QUESTIONS),
                    "total_citations": total_citations,
                    "supported_citations": total_supported,
                    "citation_precision": round(overall_precision, 3),
                    "total_claims": total_claims,
                    "verified_claims": total_verified_claims,
                    "claim_verification_rate": round(overall_claim_rate, 3),
                },
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
