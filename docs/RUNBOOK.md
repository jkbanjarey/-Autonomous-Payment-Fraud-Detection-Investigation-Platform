# Operations Runbook — SentinelPay

## Health Checks
- API liveness/readiness: `GET /health`
- Prometheus metrics: `GET /metrics`
- Active model & rollback target: `GET /api/v1/models/status`

## Incident Procedures
### 1. Suspected Bad Model Release (Target Rollback < 60s)
1. Confirm previous champion via `GET /api/v1/models/status`.
2. Execute atomic rollback: `POST /api/v1/models/rollback` with operator `reason` (requires `models:rollback` permission).
3. Verify `/health` reports restored `active_model_version` and check `/api/v1/audit` for the rollback event.

### 2. High Drift Alert (PSI >= 0.20 or adjusted KS p < 0.01)
1. Do **not** auto-promote a new model on drift alone.
2. Inspect `GET /api/v1/monitoring/drift` and check data quality/missing rates.
3. Wait for sufficient delayed labels (`min_new_labeled_rows`, `min_new_fraud_labels`), evaluate candidate in shadow mode, then verify promotion gates.

### 3. LLM / Redis / Kafka Degradation
- **LLM unavailable:** Scoring API is unaffected. Investigations continue in offline deterministic mode (`LLM_PROVIDER=mock`).
- **Redis unavailable:** `FeatureService` logs a fallback metric (`sentinelpay_cache_fallback_total`) and continues with in-memory history.
- **Kafka unavailable:** Invalid or unprocessable events are routed to DLQ; producer supports in-memory fallback in local dev.
