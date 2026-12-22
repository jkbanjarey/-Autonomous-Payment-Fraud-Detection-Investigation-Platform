# Prior Confirmed Fraud and Repeat Risk Policy

Document ID: POL-HIST-003
Version: 1.0
Effective Date: 2026-01-15
Classification: Synthetic Portfolio Policy

## 1. Prior Confirmed Fraud Trigger
When a synthetic customer account has one or more prior confirmed fraud events recorded strictly before the current transaction timestamp (`prior_confirmed_fraud >= 1`), deterministic rule `RULE-PRIOR-FRAUD-FLAG` overrides APPROVE to REVIEW whenever model probability is at least 0.05.

## 2. Leakage Control Requirement
Analysts and automated agents must rely exclusively on fraud labels confirmed prior to decision time. Future chargebacks or delayed labels arriving after the transaction timestamp must never be presented as evidence that was available at scoring time.

## 3. Case Prioritization
Repeat-fraud cases are assigned CRITICAL priority and routed to the Fraud Operations Lead queue. Evidence summaries must explicitly cite the prior fraud count, the timestamp gap since the previous transaction, and whether the device or email domain has changed.
