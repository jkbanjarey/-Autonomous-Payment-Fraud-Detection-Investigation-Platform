# Software Requirements Specification (SRS) — SentinelPay

## 1. Functional Requirements
- **FR-1:** Validate raw transaction/identity schemas, join cardinality, and chronological ordering.
- **FR-2:** Compute strictly point-in-time velocity (`5m`, `1h`, `24h`), amount z-score, and prior confirmed fraud features.
- **FR-3:** Serve calibrated fraud probabilities via `POST /api/v1/transactions/score` with idempotency keys.
- **FR-4:** Apply versioned deterministic policy rules (`configs/risk_policy.yaml`) returning `APPROVE`, `REVIEW`, or `DECLINE`.
- **FR-5:** Support event ingestion with schema validation, deduplication, bounded retries, and dead-letter queue routing.
- **FR-6:** Execute stateful LangGraph investigations producing structured reports separating `observed_fact`, `model_signal`, `policy_citation`, and `hypothesis`.
- **FR-7:** Enforce RBAC permissions for human case approvals (`cases:approve`), model promotions (`models:promote`), and rollbacks (`models:rollback`).
- **FR-8:** Monitor PSI, categorical PSI, and KS drift with Benjamini-Hochberg correction across scenarios R1–R4.
- **FR-9:** Expose Prometheus metrics (`/metrics`) and immutable audit logs (`/api/v1/audit`).

## 2. Non-Functional Requirements
- **Performance:** Local scoring API target p95 < 150 ms excluding network/queue latency.
- **Reliability:** Scoring remains available when LLM, Redis, or Kafka are unavailable (safe fallbacks).
- **Security:** No committed secrets/datasets, HS256 JWT auth, RBAC enforcement, sensitive-field log redaction.
- **Reproducibility:** Documented CLI scripts recreate training, RAG eval, drift simulation, and demo seed artifacts.
