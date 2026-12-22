# High-Value Transaction Escalation SOP

Document ID: POL-HV-001
Version: 1.0
Effective Date: 2026-01-15
Classification: Synthetic Portfolio Policy

## 1. Scope and Purpose
This policy defines mandatory review procedures for high-value card-not-present and retail transactions flagged by SentinelPay. All actions referenced in this document are analyst recommendations only; the automated platform cannot move money or autonomously block customer accounts.

## 2. Escalation Thresholds
Transactions with an amount equal to or greater than 2,500.00 USD and a calibrated fraud probability of at least 0.12 must be escalated from APPROVE to REVIEW even if the baseline probability threshold is not exceeded. Transactions exceeding 5,000.00 USD with a risk score above 0.50 require Senior Fraud Operations Lead sign-off.

## 3. Required Evidence Checks
Before recording a decision on a high-value transaction, the investigator must verify:
- Historical mean and standard deviation of the synthetic customer spend.
- Whether the transaction amount exceeds three standard deviations from prior history (amount z-score above 3.0).
- Whether the transaction occurred during off-peak night hours (01:00 to 05:30 UTC).
- Device and product category consistency relative to prior customer behavior.

## 4. Decision Guidance
If the amount deviation is explained by established customer history and no velocity or prior-fraud signals are present, recommend APPROVE with documented rationale. If multiple anomalies align, recommend REVIEW or ESCALATE to a human reviewer.
