#!/usr/bin/env python3
"""Minimal citation eval for SiftAI.

Runs a small set of questions through the research graph and reports
citation precision and faithfulness based on quote-in-source checks.
"""

import json
import os
import re
import sys
from pathlib import Path

# Add repo root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from siftai.research_graph import run_research_graph


TEST_QUESTIONS = [
    "What are vision-language-action models?",
    "Compare RAG and fine-tuning for LLMs",
    "What is the transformer architecture?",
    "How do diffusion models work?",
    "What are the limitations of LLMs?",
    "What is retrieval augmented generation?",
    "Compare CNNs and transformers for vision",
    "What are mixture of experts models?",
    "How does RLHF work?",
    "What are embedding models used for?",
    "What is chain of thought prompting?",
    "Compare vector databases and graph databases",
    "What are multimodal models?",
    "How do attention mechanisms work?",
    "What is knowledge distillation?",
]


def evaluate_result(result):
    """Evaluate a research result for citation support."""
    answer = result.get("answer", "") or ""
    sources = result.get("sources", []) or []
    
    source_map = {s.get("id"): s for s in sources}
    
    # Extract citations
    citations = re.findall(r'\[([^\]\s]+)\]', answer)
    total_citations = len(citations)
    
    if total_citations == 0:
        return {
            "total_citations": 0,
            "supported_citations": 0,
            "citation_precision": 0.0,
            "faithfulness": 0.0,
            "details": []
        }
    
    supported = 0
    details = []
    
    for cid in citations:
        src = source_map.get(cid)
        if not src:
            details.append({"citation": cid, "supported": False, "reason": "unknown source"})
            continue
        content = (src.get("content") or "") + " " + (src.get("snippet") or "")
        content_norm = re.sub(r'\s+', ' ', content.lower())
        
        if len(content_norm.strip()) < 20:
            details.append({"citation": cid, "supported": False, "reason": "insufficient content"})
            continue
        
        # Check for quoted text
        quoted = re.findall(r'"([^"]{20,200})"', answer)
        found_support = False
        for q in quoted:
            qn = re.sub(r'\s+', ' ', q.lower())
            if qn and qn in content_norm:
                found_support = True
                break
        
        if found_support or not quoted:
            # If quotes match or no quotes to verify, count as supported (lenient)
            if found_support or not quoted:
                supported += 1
                details.append({"citation": cid, "supported": True, "reason": "ok"})
            else:
                details.append({"citation": cid, "supported": False, "reason": "quote not found"})
        else:
            details.append({"citation": cid, "supported": False, "reason": "quote not found"})
    
    citation_precision = supported / total_citations if total_citations > 0 else 0.0
    # Faithfulness: percentage of citations that are supported
    faithfulness = citation_precision
    
    return {
        "total_citations": total_citations,
        "supported_citations": supported,
        "citation_precision": round(citation_precision, 3),
        "faithfulness": round(faithfulness, 3),
        "details": details
    }


def main():
    if not os.getenv("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY not set")
        sys.exit(1)
    
    results = []
    total_citations = 0
    total_supported = 0
    
    print("Running eval on", len(TEST_QUESTIONS), "questions...")
    print("=" * 60)
    
    for i, q in enumerate(TEST_QUESTIONS, 1):
        print(f"\n[{i}/{len(TEST_QUESTIONS)}] {q[:60]}...")
        try:
            result = run_research_graph(q, max_iterations=4)
            eval_result = evaluate_result(result)
            results.append({
                "question": q,
                "status": result.get("status"),
                "sources": len(result.get("sources", [])),
                **eval_result
            })
            total_citations += eval_result["total_citations"]
            total_supported += eval_result["supported_citations"]
            print(f"  Sources: {len(result.get('sources', []))}, Citations: {eval_result['total_citations']}, Supported: {eval_result['supported_citations']} ({eval_result['citation_precision']:.1%})")
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                "question": q,
                "error": str(e)
            })
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    overall_precision = total_supported / total_citations if total_citations > 0 else 0.0
    print(f"Total citations: {total_citations}")
    print(f"Supported citations: {total_supported}")
    print(f"Overall citation precision: {overall_precision:.1%}")
    print(f"Overall faithfulness: {overall_precision:.1%}")
    print("=" * 60)
    
    # Save results
    output_path = Path(__file__).parent / "eval_results.json"
    with open(output_path, "w") as f:
        json.dump({
            "summary": {
                "total_questions": len(TEST_QUESTIONS),
                "total_citations": total_citations,
                "supported_citations": total_supported,
                "citation_precision": round(overall_precision, 3),
                "faithfulness": round(overall_precision, 3)
            },
            "results": results
        }, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
