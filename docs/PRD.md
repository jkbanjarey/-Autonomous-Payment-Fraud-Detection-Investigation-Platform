# Product Requirements Document (PRD) — SentinelPay

## 1. Product Vision
SentinelPay is a portfolio-grade **Autonomous Payment Fraud Detection & Investigation Platform** demonstrating separation of concerns across real-time ML scoring, deterministic risk policy decisions, evidence-grounded LangGraph investigations, policy RAG, human-in-the-loop governance, and controlled MLOps lifecycle operations.

> **Disclaimer:** SentinelPay is a portfolio simulation. It does not connect to real payment rails, process real customer PII, or autonomously freeze accounts or move money.

## 2. Target Users
- **Fraud Analyst:** Inspects flagged transactions, explanations, and evidence-backed reports.
- **Fraud Ops Lead:** Reviews escalated queues and executes authorized `APPROVE`/`REJECT` decisions.
- **ML Engineer:** Trains, evaluates, shadow-tests, promotes, and rolls back model versions.
- **Platform Engineer:** Monitors API latency, drift signals, cache/broker health, and audit trails.
- **Administrator:** Manages RBAC roles, policy configs, and environment configuration.

## 3. Core Journeys
1. **Real-Time Transaction Scoring:** Submit event -> validate & deduplicate -> point-in-time features -> ML probability -> deterministic policy recommendation -> persist & optionally open case.
2. **Evidence-Grounded Investigation:** Run LangGraph workflow -> read-only history & SHAP tools -> hybrid policy RAG -> citation verification -> structured report -> HITL pause -> authorized human decision & audit log.
3. **Controlled Model Lifecycle:** Detect drift (R1–R4) -> check data quality & delayed labels -> gate retraining -> evaluate challenger in shadow mode -> enforce promotion gates -> atomic switch or rollback.

## 4. Non-Goals (v1.0)
- Real payment gateway integration or autonomous account blocking
- Real customer PII
- Multi-region HA / Kubernetes
- Production multi-LLM routing
