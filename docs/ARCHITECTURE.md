# Architecture & System Design — SentinelPay

## 1. Architectural Separation of Concerns

```mermaid
flowchart LR
    Client["Client / Synthetic Stream"] --> API["FastAPI Scoring API"]
    API --> FS["Feature Service (Redis / Memory)"]
    API --> ML["Fraud Predictor (Champion + Shadow)"]
    ML --> PE["Deterministic Risk Policy Engine"]
    PE --> DB[("PostgreSQL / SQLite")]
    PE --> Case["Fraud Case Queue (REVIEW/DECLINE)"]

    Case --> Agent["LangGraph Investigation Worker"]
    Agent --> ReadTools["Read-Only DB & SHAP Tools"]
    Agent --> RAG["Hybrid Policy RAG (pgvector / Local)"]
    Agent --> HITL["Human Approval Gate (RBAC + Audit)"]

    DB --> Mon["Monitoring & Drift (PSI / KS + BH)"]
    Mon --> MLOps["Retraining Gates / Shadow / Rollback"]
    MLOps --> Reg["Model Registry (Atomic Pointer)"]
    Reg --> ML

    Dash["Streamlit 5-Page Dashboard"] --> API
```

## 2. Key Design Decisions
1. **Modular Monolith First:** Clean package boundaries (`services/`, `ml/`, `rag/`, `pipelines/`, `database/`, `apps/`) without premature microservice sprawl.
2. **Async-Safe Real-Time Path:** Transaction scoring executes deterministically without ever waiting for LangGraph or an LLM provider.
3. **Zero-Dependency Local Dev + Production Adapters:** Runs end-to-end locally with SQLite, in-memory cache/broker, scikit-learn fallback, and deterministic local synthesizer while supporting PostgreSQL+pgvector, Redis, Kafka, XGBoost/LightGBM, SHAP, and MLflow in full Docker Compose deployments.
4. **Atomic Promotion & Instant Rollback:** Active champion and rollback pointer live in `configs/active_model.json` updated atomically via `os.replace`.
