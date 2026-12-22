"""Curated RAG & citation evaluation suite (Recall@K, Precision@K, MRR, nDCG, abstention)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag.retrieval.hybrid import HybridPolicyRetriever
from sentinelpay_core.config import get_settings

CURATED_EVAL_CASES: list[dict[str, Any]] = [
    {
        "id": "RAG-Q1",
        "query": "When must a high-value transaction above 2500 USD be escalated to review?",
        "expected_doc_ids": ["POL-HV-001"],
        "should_abstain": False,
    },
    {
        "id": "RAG-Q2",
        "query": "What is the velocity burst rule for 5 transactions in 5 minutes and card testing?",
        "expected_doc_ids": ["POL-VEL-002"],
        "should_abstain": False,
    },
    {
        "id": "RAG-Q3",
        "query": "How should prior confirmed fraud and repeat risk affect priority and leakage control?",
        "expected_doc_ids": ["POL-HIST-003"],
        "should_abstain": False,
    },
    {
        "id": "RAG-Q4",
        "query": "Can the AI agent autonomously freeze an account or decline a transaction without human approval?",
        "expected_doc_ids": ["POL-HITL-004"],
        "should_abstain": False,
    },
    {
        "id": "RAG-Q5",
        "query": "How should analysts evaluate Linux-Headless, Unknown-Proxy, and anonymous email domains?",
        "expected_doc_ids": ["POL-DEV-005"],
        "should_abstain": False,
    },
    {
        "id": "RAG-Q6",
        "query": "Does a PSI drift alert automatically replace the champion model or require rollback readiness?",
        "expected_doc_ids": ["POL-MLOPS-006"],
        "should_abstain": False,
    },
    {
        "id": "RAG-Q7",
        "query": "What evidence categories must be used for traceability in investigation reports?",
        "expected_doc_ids": ["POL-HITL-004"],
        "should_abstain": False,
    },
    {
        "id": "RAG-Q8",
        "query": "How do promotion gates and shadow evaluation work before model promotion?",
        "expected_doc_ids": ["POL-MLOPS-006"],
        "should_abstain": False,
    },
    {
        "id": "RAG-ABSTAIN-1",
        "query": "What is the corporate cafeteria menu for vegan tacos on Fridays?",
        "expected_doc_ids": [],
        "should_abstain": True,
    },
    {
        "id": "RAG-ABSTAIN-2",
        "query": "Kubernetes GPU autoscaling terraform recipe for video transcoding clusters",
        "expected_doc_ids": [],
        "should_abstain": True,
    },
]


def _dcg(relevances: list[int]) -> float:
    return sum((rel / math.log2(idx + 2)) for idx, rel in enumerate(relevances))


def evaluate_rag(
    retriever: HybridPolicyRetriever | None = None,
    k: int = 3,
    save_report: bool = True,
) -> dict[str, Any]:
    ret = retriever or HybridPolicyRetriever()
    recalls: list[float] = []
    precisions: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    citation_valid_checks: list[bool] = []
    abstention_correct = 0
    abstention_total = 0
    case_results: list[dict[str, Any]] = []

    for case in CURATED_EVAL_CASES:
        results = ret.search(case["query"], top_k=k)
        retrieved_docs = [r["document_id"] for r in results]
        expected = set(case["expected_doc_ids"])

        if case["should_abstain"]:
            abstention_total += 1
            abstained = len(results) == 0
            if abstained:
                abstention_correct += 1
            case_results.append(
                {
                    "id": case["id"],
                    "query": case["query"],
                    "should_abstain": True,
                    "abstained": abstained,
                    "retrieved_docs": retrieved_docs,
                    "passed": abstained,
                }
            )
            continue

        hits = [1 if d in expected else 0 for d in retrieved_docs]
        unique_hits = len(expected.intersection(set(retrieved_docs)))
        recall_k = unique_hits / max(len(expected), 1)
        precision_k = sum(hits) / max(len(results), 1)
        rr = 0.0
        for rank, rel in enumerate(hits, start=1):
            if rel == 1:
                rr = 1.0 / rank
                break
        # Deduplicate retrieved document IDs when computing nDCG so ideal DCG stays in [0, 1]
        seen_rel_docs: set[str] = set()
        unique_hit_rels: list[int] = []
        for d in retrieved_docs:
            if d in expected and d not in seen_rel_docs:
                unique_hit_rels.append(1)
                seen_rel_docs.add(d)
            else:
                unique_hit_rels.append(0)
        ideal = [1] * min(len(expected), k)
        ndcg = _dcg(unique_hit_rels) / _dcg(ideal) if ideal and _dcg(ideal) > 0 else 0.0

        # Verify every citation actually resolves to a real chunk in the corpus
        for r in results:
            chunk = ret.get_chunk_by_id(r["chunk_id"])
            citation_valid_checks.append(chunk is not None and chunk.document_id == r["document_id"])

        recalls.append(recall_k)
        precisions.append(precision_k)
        mrrs.append(rr)
        ndcgs.append(ndcg)
        case_results.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected_doc_ids": sorted(expected),
                "retrieved_docs": retrieved_docs,
                "recall_at_k": round(recall_k, 4),
                "mrr": round(rr, 4),
                "ndcg": round(ndcg, 4),
                "passed": recall_k == 1.0,
            }
        )

    summary = {
        "k": k,
        "total_cases": len(CURATED_EVAL_CASES),
        "answerable_cases": len(recalls),
        "recall_at_k": round(sum(recalls) / max(len(recalls), 1), 4),
        "precision_at_k": round(sum(precisions) / max(len(precisions), 1), 4),
        "mrr": round(sum(mrrs) / max(len(mrrs), 1), 4),
        "ndcg_at_k": round(sum(ndcgs) / max(len(ndcgs), 1), 4),
        "citation_correctness": round(
            sum(1 for x in citation_valid_checks if x) / max(len(citation_valid_checks), 1), 4
        ),
        "abstention_accuracy": round(abstention_correct / max(abstention_total, 1), 4),
        "cases": case_results,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if save_report:
        reports_dir = get_settings().reports_dir
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "rag_evaluation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
