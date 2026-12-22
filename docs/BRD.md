# Business Requirements Document (BRD) — SentinelPay

## 1. Problem Statement
Payment fraud teams balance catching fraudulent transactions (high recall, low false-negative cost) against customer friction and analyst workload (low false-positive rate). Fraud patterns shift over time, requiring traceable evidence and auditable model governance.

## 2. Business Objectives
- Decouple probabilistic risk scoring from deterministic business rules.
- Reduce analyst investigation time by assembling verified transaction facts, model attributions, and policy citations automatically.
- Ensure human accountability for all consequential decisions.
- Prevent silent model regressions via shadow evaluation, promotion gates, and instant rollback.

## 3. Cost Assumptions (Configurable in `configs/model.yaml`)
- False Positive cost (manual review / friction): **$12.00** per transaction (illustrative).
- False Negative cost (missed fraud loss): **$180.00** per transaction (illustrative).

## 4. Key Risks & Mitigations
| Risk | Mitigation |
| --- | --- |
| LLM latency/outage blocks scoring | Real-time scoring path has zero LLM dependency |
| Data/target leakage inflates metrics | Strict chronological 55/10/5/30 split & strictly prior-event features |
| Prompt injection via policy documents | Untrusted content sanitization & citation verification |
| Noisy drift triggers bad retrains | Min sample size, BH multiple-comparison correction, delayed-label gates |
