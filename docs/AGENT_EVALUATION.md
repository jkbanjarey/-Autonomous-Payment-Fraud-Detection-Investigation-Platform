# Agent & Policy RAG Evaluation — SentinelPay

## Policy Corpus
Six versioned synthetic fraud policy / SOP markdown documents (`rag/corpus/`):
1. `POL-HV-001` — High-Value Transaction Escalation SOP
2. `POL-VEL-002` — Velocity Burst and Card Testing Detection SOP
3. `POL-HIST-003` — Prior Confirmed Fraud and Repeat Risk Policy
4. `POL-HITL-004` — Human-in-the-Loop Approval and Evidence Traceability Policy
5. `POL-DEV-005` — Device, Proxy, and Email Anomaly Review Guideline
6. `POL-MLOPS-006` — Model Governance, Shadow Evaluation, and Rollback Policy

## Retrieval Architecture
Hybrid lexical (TF-IDF unigram/bigram cosine) + dense semantic (`TruncatedSVD` cosine) retrieval fused via **Reciprocal Rank Fusion (RRF)** with score-based abstention and section-level citations. Prompt-injection patterns inside retrieved text are redacted before downstream use.

## Measured Evaluation Results (`k=3`, 10 Curated Queries — 2026-12-21)
Generated reproducibly by `python scripts/evaluate_rag.py` (saved to `artifacts/reports/rag_evaluation_report.json`):

| Metric | Value | Notes |
| --- | ---: | --- |
| Total Cases | `10` | 8 answerable + 2 out-of-scope abstention queries |
| Recall@3 | `1.0000` | Every expected policy doc retrieved in top 3 |
| Precision@3 | `0.9583` | High section focus across retrieved chunks |
| MRR | `1.0000` | Expected document ranked #1 for all 8 answerable queries |
| nDCG@3 | `1.0000` | Deduplicated by `document_id`, strictly bounded in `[0, 1]` |
| Citation Correctness | `1.0000` | Every citation resolves to a real chunk in the corpus |
| Abstention Accuracy | `1.0000` | Correctly returned 0 results for both out-of-scope queries |

## Limitations
- Curated suite is small (10 queries) and shares vocabulary with the synthetic SOP corpus; expand with paraphrased, adversarial, and multi-hop queries before claiming production RAG generalization.
- Default investigation synthesizer runs offline (`LLM_PROVIDER=mock`) for deterministic traceability; plug in an OpenAI-compatible provider only after re-running faithfulness and prompt-injection evaluations.
