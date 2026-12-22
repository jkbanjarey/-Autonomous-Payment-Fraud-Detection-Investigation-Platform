# SentinelPay — Autonomous Payment Fraud Detection & Investigation Platform

A modular, portfolio-grade payment fraud detection, evidence-backed investigation, and MLOps governance platform built strictly around separation of responsibilities:

- **ML Model:** Estimates calibrated fraud probability (never makes payment decisions).
- **Deterministic Policy Engine:** Applies versioned YAML rules (`configs/risk_policy.yaml`) to produce `APPROVE`, `REVIEW`, or `DECLINE` recommendations.
- **LangGraph Investigation Agent:** Gathers read-only transaction history, feature attributions, and verified policy RAG citations into a structured report, then pauses for human review.
- **Human Reviewer (RBAC):** Finalizes consequential decisions (`APPROVE` / `REJECT`) with full audit logging.
- **MLOps Lifecycle:** Monitors data quality, PSI/KS drift with Benjamini-Hochberg correction across scenarios R1–R4, delayed-label performance, retraining gates, shadow evaluation, promotion gates, and atomic rollback.

> **Disclaimer:** Portfolio simulation only. Not connected to real payment rails, uses zero real customer PII, and cannot autonomously freeze accounts or move money.

## Quickstart (Local Python 3.12 — Zero External Services Required)

```bash
# 1. Initialize database schema (12 tables)
python scripts/init_db.py

# 2. Train, calibrate, evaluate, and register models (uses real IEEE-CIS CSVs if placed in data/raw/ieee-cis/)
python scripts/train_and_register.py

# 3. Evaluate hybrid policy RAG (Recall@K, Precision@K, MRR, nDCG, citations, abstention)
python scripts/evaluate_rag.py

# 4. Run drift simulation scenarios (R1 baseline, R2 amount, R3 velocity, R4 fraud pattern)
python scripts/run_drift_simulation.py

# 5. Seed synthetic transactions, fraud cases, and LangGraph investigations
python scripts/seed_demo.py

# 6. Run the automated test suite
python -m unittest discover -s tests -v
```

### Launch Services
```bash
# FastAPI backend (Swagger UI at http://localhost:8000/docs, Prometheus at /metrics)
uvicorn services.api.main:app --host 0.0.0.0 --port 8000

# 5-page Streamlit Investigator Dashboard (http://localhost:8501)
streamlit run apps/dashboard/app.py --server.port 8501
```

Demo RBAC accounts (simulation only): `admin_demo`, `lead_demo`, `analyst_demo`, `ml_demo`.

### Full Docker Compose Stack
Includes PostgreSQL (`pgvector`), Redis, Kafka (KRaft), MLflow, FastAPI, Streamlit dashboard, Prometheus, and Grafana:
```bash
cp .env.example .env
docker compose up --build -d
```

## Measured Local Results (2026-12-21)

### Fraud Model Comparison (`synthetic_ieee_cis_sim`, Split `tsplit-b51d67279386`, 55/10/5/30 temporal)
> Synthetic simulation dataset — **not** IEEE-CIS competition metrics. See [MODEL_CARD.md](docs/MODEL_CARD.md).

| Version | Algorithm | Threshold | Test PR-AUC | Test ROC-AUC | Test Recall | Test FPR | Local p95 Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1.0-logistic_regression` *(active)* | Logistic Regression (calibrated) | `0.06` | `0.2836` | `0.8388` | `0.6043` | `0.1346` | `1.854 ms` |
| `v1.0-hist_gradient_boosting` | HistGradientBoosting (calibrated) | `0.06` | `0.1731` | `0.7587` | `0.5036` | `0.1306` | `43.246 ms` |

### Policy RAG Evaluation (`k=3`, 10 curated queries)
See [AGENT_EVALUATION.md](docs/AGENT_EVALUATION.md):
- **Recall@3:** `1.0000` | **Precision@3:** `0.9583` | **MRR:** `1.0000` | **nDCG@3:** `1.0000`
- **Citation Correctness:** `1.0000` | **Abstention Accuracy:** `1.0000`

### Drift Scenarios (R1–R4)
- **R1 (Baseline):** `OK` (0 warnings, 0 critical)
- **R2 (Amount Shift):** `CRITICAL` (6 critical signals)
- **R3 (Velocity/Device Shift):** `CRITICAL` (9 critical signals)
- **R4 (Fraud-Pattern Shift):** `CRITICAL` (6 critical signals)

## Repository Structure
- `apps/dashboard/` — 5-page Streamlit investigator dashboard (API-only client)
- `services/api/` — FastAPI REST service with JWT/RBAC, rate limits, idempotency, Prometheus metrics
- `services/fraud_scoring/` — Redis/memory online feature service, deterministic policy engine, champion+shadow predictor
- `services/streaming/` — Versioned event schema, Kafka/in-memory producer, idempotent DLQ consumer
- `services/investigation/` — Stateful LangGraph workflow, read-only tools, citation validator, HITL pause
- `services/monitoring/` — PSI, categorical PSI, KS + Benjamini-Hochberg drift & delayed-label monitors
- `ml/` — Data pipeline, point-in-time feature engineering, trainer, metrics, explainability, atomic registry
- `rag/` — 6 synthetic SOP policies, section-aware chunker w/ injection sanitization, hybrid RRF retriever, evaluator
- `pipelines/` — Retraining triggers, shadow evaluation, promotion gate checks
- `database/` — SQLAlchemy 2.0 ORM (12 tables) + PostgreSQL/pgvector migration
- `configs/` — `model.yaml`, `risk_policy.yaml`, `monitoring.yaml`, atomic `active_model.json`
- `docs/` — PRD, BRD, SRS, Architecture, System Design, API Reference, Data Dictionary, Model Card, Agent Evaluation, Security, Runbook, Deployment
- `tests/` — Comprehensive unit, integration, API, RBAC, agent, RAG, streaming, drift, and MLOps test suite
- `infra/` & `.github/workflows/ci.yml` — Prometheus config & GitHub Actions CI

## Documentation Index
- [PRD](docs/PRD.md) · [BRD](docs/BRD.md) · [SRS](docs/SRS.md)
- [Architecture](docs/ARCHITECTURE.md) · [System Design](docs/SYSTEM_DESIGN.md) · [API Reference](docs/API_REFERENCE.md)
- [Data Dictionary](docs/DATA_DICTIONARY.md) · [Model Card](docs/MODEL_CARD.md) · [Agent Evaluation](docs/AGENT_EVALUATION.md)
- [Security](docs/SECURITY.md) · [Runbook](docs/RUNBOOK.md) · [Deployment](docs/DEPLOYMENT.md)
