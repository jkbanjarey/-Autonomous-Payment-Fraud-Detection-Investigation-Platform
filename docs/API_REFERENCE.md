# API Reference — SentinelPay

All endpoints under `/api/v1/*` (except `/api/v1/auth/token`) require `Authorization: Bearer <jwt>`.

| Method | Endpoint | Permission | Purpose |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Service health, active model version, feature backend |
| `GET` | `/metrics` | Public | Prometheus scrape endpoint |
| `POST` | `/api/v1/auth/token` | Public (demo mode) | Issue HS256 JWT for RBAC role |
| `POST` | `/api/v1/transactions/score` | `transactions:score` | Idempotent real-time scoring + deterministic decision |
| `GET` | `/api/v1/transactions` | `transactions:read` | List recent scored transactions |
| `GET` | `/api/v1/transactions/{id}` | `transactions:read` | Fetch transaction, features, prediction, case link |
| `GET` | `/api/v1/transactions/{id}/explanation` | `transactions:read` | Fetch local feature attribution explanation |
| `POST` | `/api/v1/investigations` | `investigations:run` | Run LangGraph investigation workflow for a case |
| `GET` | `/api/v1/investigations/{case_id}` | `investigations:read` | Get structured report, steps, evidence, decisions |
| `GET` | `/api/v1/cases` | `cases:read` | List fraud cases |
| `POST` | `/api/v1/cases/{case_id}/approve` | `cases:approve` | Record authorized human approval |
| `POST` | `/api/v1/cases/{case_id}/reject` | `cases:approve` | Record authorized human rejection |
| `GET` | `/api/v1/models/status` | `models:read` | Active champion, previous rollback target, versions |
| `POST` | `/api/v1/models/evaluate` | `models:evaluate` | Run promotion gates & shadow evaluation |
| `POST` | `/api/v1/models/promote` | `models:promote` | Promote challenger (enforces gates unless forced) |
| `POST` | `/api/v1/models/rollback` | `models:rollback` | Atomic rollback to previous champion |
| `GET` | `/api/v1/monitoring/drift` | `monitoring:read` | Drift events or R1–R4 simulation report |
| `GET` | `/api/v1/audit` | `monitoring:read` | Recent audit trail entries |
| `POST` | `/api/v1/rag/search` | `rag:search` | Hybrid policy document search with citations |
| `GET` | `/api/v1/overview` | `transactions:read` | Dashboard summary KPIs and saved eval reports |
