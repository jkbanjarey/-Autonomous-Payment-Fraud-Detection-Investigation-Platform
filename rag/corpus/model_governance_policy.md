# Model Governance, Shadow Evaluation, and Rollback Policy

Document ID: POL-MLOPS-006
Version: 1.0
Effective Date: 2026-01-15
Classification: Synthetic Portfolio Policy

## 1. Drift Alerts Are Signals, Not Proof of Failure
Population Stability Index (PSI) warnings (>= 0.10) or critical shifts (>= 0.20) and Kolmogorov-Smirnov (KS) shifts adjusted for multiple comparisons indicate distribution change. Drift alone does not prove model accuracy loss and must not automatically replace the active champion model.

## 2. Controlled Retraining and Promotion Gates
Before a challenger model may be promoted to champion, it must pass:
- Data quality and schema validation checks.
- Minimum delayed-label sample size and fraud positive count.
- Temporal validation evaluation (PR-AUC, Recall, FPR, Brier score, and expected cost).
- Shadow evaluation comparing champion and challenger predictions without affecting live decisions.
- Explicit authorization from an ML Engineer or Admin.

## 3. Rollback Procedure
The previous champion artifact and version pointer must remain preserved so an operator can execute an atomic rollback in under 60 seconds. Every promotion and rollback must create an audit log entry recording the actor, reason, and version transition.
