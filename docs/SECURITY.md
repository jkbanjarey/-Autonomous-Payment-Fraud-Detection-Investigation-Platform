# Security, Privacy & Responsible AI — SentinelPay

## Controls Implemented
- **Synthetic Data Only:** No real PII or payment card numbers (PAN/CVV). Raw data folders and `.env` are gitignored.
- **Authentication & RBAC:** HS256 JWT tokens with explicit permission mapping (`analyst`, `lead`, `ml_engineer`, `platform_engineer`, `admin`).
- **Human-in-the-Loop Guardrails:** Autonomous account freezing or money movement is explicitly prohibited; `cases:approve` is restricted to `lead`/`admin`.
- **Read-Only Agent Tools:** LangGraph investigation nodes perform strictly read-only queries against transactions, predictions, and policy chunks.
- **Prompt Injection Defense:** Retrieved policy text passes through `_sanitize_untrusted_text` before analysis/citation and is separated into typed evidence categories.
- **Audit Logging & Redaction:** All scoring, investigation, decision, promotion, and rollback actions are logged to `audit_logs`. Structured logger redacts sensitive keys (`password`, `token`, `secret`, `pan`, `cvv`, etc.).

## Known Limitations
- Demo authentication (`DEMO_USERS`) is for local simulation only and must be replaced with an external IdP/OIDC provider before any non-local deployment.
- SQLite is the default local store; PostgreSQL + pgvector with TLS and Secrets Manager is recommended for cloud deployments.
