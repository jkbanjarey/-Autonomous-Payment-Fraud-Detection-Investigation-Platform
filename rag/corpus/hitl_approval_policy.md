# Human-in-the-Loop Approval and Evidence Traceability Policy

Document ID: POL-HITL-004
Version: 1.0
Effective Date: 2026-01-15
Classification: Synthetic Portfolio Policy

## 1. Separation of AI Assistance and Consequential Decisions
SentinelPay strictly prohibits autonomous account freezing, fund movement, or unreviewed decline actions. The investigation agent may gather read-only evidence, cite policy passages, and propose a recommendation, but consequential decisions require authorized human approval.

## 2. Evidence Traceability Standard
Every material claim in an investigation report must be categorized as one of:
- `observed_fact`: directly returned from a read-only transaction or history tool.
- `model_signal`: derived from the ML probability score or SHAP/feature-attribution output.
- `policy_citation`: quoted or referenced from a specific Policy Document ID and section title.
- `hypothesis`: an analyst-facing inference requiring human verification.

Reports failing citation verification must be flagged with a validation warning before human review.

## 3. Audit Trail Requirements
Every APPROVE, REJECT, or ESCALATE decision must record the authenticated reviewer ID, role, decision timestamp, and rationale in the immutable `audit_logs` and `human_decisions` tables. Only users with `cases:approve` permission (Fraud Operations Lead or Admin) may finalize consequential approvals.
