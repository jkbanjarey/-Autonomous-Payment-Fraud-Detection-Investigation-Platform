# System Design — SentinelPay

## Component Responsibilities
- **`sentinelpay_core/`**: Environment settings, structured JSON logging with secret redaction, HS256 JWT + RBAC, Prometheus metrics.
- **`database/`**: SQLAlchemy 2.0 ORM covering 12 tables + PostgreSQL/pgvector migration (`database/migrations/001_initial_schema.sql`).
- **`ml/`**: Synthetic IEEE-CIS generator & CSV loader, temporal 55/10/5/30 split, point-in-time feature engineering, training/calibration/thresholding, SHAP/occlusion attribution explainer, and versioned registry.
- **`services/fraud_scoring/`**: Redis/memory point-in-time `FeatureService`, YAML `RiskDecisionEngine`, and champion/shadow `FraudScoringService`.
- **`services/streaming/`**: Versioned `TransactionEventV1` schema, Kafka/in-memory producer, idempotent DLQ consumer.
- **`rag/`**: Markdown policy corpus (6 synthetic SOPs), section-aware chunker with prompt-injection sanitization, hybrid TF-IDF/LSA + RRF retriever, and curated evaluation suite.
- **`services/investigation/`**: Stateful LangGraph investigation workflow with read-only tools, citation verification, structured report synthesis, and HITL pause.
- **`services/monitoring/` & `pipelines/`**: PSI/KS drift with Benjamini-Hochberg correction, R1–R4 simulations, delayed-label monitoring, retraining triggers, shadow evaluation, and promotion gates.
- **`services/api/`**: FastAPI REST service with request IDs, rate limiting, RBAC, and consistent error responses.
- **`apps/dashboard/`**: 5-page Streamlit UI backed exclusively by FastAPI endpoints.
