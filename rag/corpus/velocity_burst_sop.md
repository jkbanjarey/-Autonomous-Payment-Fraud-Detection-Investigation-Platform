# Velocity Burst and Card Testing Detection SOP

Document ID: POL-VEL-002
Version: 1.0
Effective Date: 2026-01-15
Classification: Synthetic Portfolio Policy

## 1. Definition of Velocity Burst
A velocity burst occurs when an entity submits 5 or more transactions within a rolling 5-minute window, or when cumulative spend in a rolling 1-hour window surges sharply above historical baseline. Rapid sequential attempts spaced less than 180 seconds apart are characteristic of automated card-testing or account-takeover scripts.

## 2. Mandatory Escalation Rule
Under deterministic rule `RULE-VELOCITY-BURST`, any transaction with `tx_count_5m >= 5` and a model fraud probability of at least 0.15 must be routed to REVIEW. Analysts must inspect the chronological sequence of strictly prior events to confirm whether attempts represent legitimate batch purchases or automated retries.

## 3. Investigation Checklist
Reviewers evaluating velocity alerts must check:
- Count of strictly prior transactions in 5-minute, 1-hour, and 24-hour windows.
- Escalating transaction amounts typical of test-then-drain fraud patterns.
- Presence of headless browsers (`Linux-Headless`) or anonymizing proxies (`Unknown-Proxy`).
- Product codes associated with high digital resale risk (`C` and `S`).

## 4. False Positive Mitigation
Legitimate customers may submit duplicate attempts during merchant checkout timeouts. When amounts are identical, low-value, and originate from a familiar device, analysts should document the benign pattern rather than escalating to DECLINE.
