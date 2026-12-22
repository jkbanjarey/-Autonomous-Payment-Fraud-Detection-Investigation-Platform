-- SentinelPay PostgreSQL + pgvector initial migration (001_initial_schema.sql)
-- Keep aligned with database/models.py. Safe to run on PostgreSQL 15+ with pgvector.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS transactions (
    id SERIAL PRIMARY KEY,
    transaction_id VARCHAR(128) UNIQUE NOT NULL,
    idempotency_key VARCHAR(128) UNIQUE,
    event_time TIMESTAMPTZ NOT NULL,
    transaction_dt DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    amount DOUBLE PRECISION NOT NULL,
    currency VARCHAR(10) NOT NULL DEFAULT 'USD',
    synthetic_customer_id VARCHAR(128) NOT NULL,
    product_cd VARCHAR(16) NOT NULL DEFAULT 'W',
    card_network VARCHAR(32),
    card_type VARCHAR(32),
    device_type VARCHAR(32),
    device_info VARCHAR(128),
    email_domain VARCHAR(64),
    source VARCHAR(32) NOT NULL DEFAULT 'api',
    raw_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    delayed_label INTEGER,
    label_observed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_transactions_event_time ON transactions(event_time);
CREATE INDEX IF NOT EXISTS ix_transactions_customer ON transactions(synthetic_customer_id);

CREATE TABLE IF NOT EXISTS transaction_features (
    id SERIAL PRIMARY KEY,
    transaction_id VARCHAR(128) NOT NULL REFERENCES transactions(transaction_id) ON DELETE CASCADE,
    feature_version VARCHAR(32) NOT NULL DEFAULT 'v1.0',
    feature_payload JSONB NOT NULL,
    feature_available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_tx_feature_version UNIQUE (transaction_id, feature_version)
);

CREATE TABLE IF NOT EXISTS fraud_predictions (
    id SERIAL PRIMARY KEY,
    transaction_id VARCHAR(128) NOT NULL REFERENCES transactions(transaction_id) ON DELETE CASCADE,
    model_version VARCHAR(64) NOT NULL,
    policy_version VARCHAR(32) NOT NULL,
    probability DOUBLE PRECISION NOT NULL,
    decision VARCHAR(16) NOT NULL,
    triggered_rules JSONB NOT NULL DEFAULT '[]'::jsonb,
    explanation_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_shadow BOOLEAN NOT NULL DEFAULT FALSE,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_predictions_tx_model ON fraud_predictions(transaction_id, model_version);
CREATE INDEX IF NOT EXISTS ix_predictions_created_at ON fraud_predictions(created_at);

CREATE TABLE IF NOT EXISTS fraud_cases (
    id SERIAL PRIMARY KEY,
    case_id VARCHAR(64) UNIQUE NOT NULL,
    transaction_id VARCHAR(128) NOT NULL REFERENCES transactions(transaction_id) ON DELETE CASCADE,
    status VARCHAR(32) NOT NULL DEFAULT 'OPEN',
    priority VARCHAR(16) NOT NULL DEFAULT 'MEDIUM',
    risk_score DOUBLE PRECISION NOT NULL,
    policy_recommendation VARCHAR(16) NOT NULL,
    agent_recommendation VARCHAR(32),
    investigation_report JSONB,
    assigned_to VARCHAR(64),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_cases_status_priority ON fraud_cases(status, priority);

CREATE TABLE IF NOT EXISTS investigation_steps (
    id SERIAL PRIMARY KEY,
    step_id VARCHAR(64) UNIQUE NOT NULL,
    case_id VARCHAR(64) NOT NULL REFERENCES fraud_cases(case_id) ON DELETE CASCADE,
    node VARCHAR(64) NOT NULL,
    status VARCHAR(32) NOT NULL,
    output_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_message TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS investigation_evidence (
    id SERIAL PRIMARY KEY,
    evidence_id VARCHAR(64) UNIQUE NOT NULL,
    case_id VARCHAR(64) NOT NULL REFERENCES fraud_cases(case_id) ON DELETE CASCADE,
    source_type VARCHAR(32) NOT NULL,
    source_ref VARCHAR(256) NOT NULL,
    claim_type VARCHAR(32) NOT NULL DEFAULT 'observed_fact',
    content JSONB NOT NULL DEFAULT '{}'::jsonb,
    verified BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS policy_documents (
    id SERIAL PRIMARY KEY,
    document_id VARCHAR(128) UNIQUE NOT NULL,
    title VARCHAR(256) NOT NULL,
    version VARCHAR(32) NOT NULL,
    source VARCHAR(256) NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    doc_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- pgvector chunk table for production RAG deployments
CREATE TABLE IF NOT EXISTS policy_chunks (
    id SERIAL PRIMARY KEY,
    chunk_id VARCHAR(128) UNIQUE NOT NULL,
    document_id VARCHAR(128) NOT NULL REFERENCES policy_documents(document_id) ON DELETE CASCADE,
    section_title VARCHAR(256) NOT NULL,
    content TEXT NOT NULL,
    embedding vector(256),
    chunk_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS human_decisions (
    id SERIAL PRIMARY KEY,
    decision_id VARCHAR(64) UNIQUE NOT NULL,
    case_id VARCHAR(64) NOT NULL REFERENCES fraud_cases(case_id) ON DELETE CASCADE,
    reviewer_id VARCHAR(64) NOT NULL,
    reviewer_role VARCHAR(32) NOT NULL,
    decision VARCHAR(32) NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS model_versions (
    id SERIAL PRIMARY KEY,
    model_version VARCHAR(64) UNIQUE NOT NULL,
    algorithm VARCHAR(64) NOT NULL,
    stage VARCHAR(32) NOT NULL DEFAULT 'CANDIDATE',
    dataset_source VARCHAR(64) NOT NULL,
    split_id VARCHAR(64) NOT NULL,
    threshold DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    artifact_uri VARCHAR(512) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    promoted_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS drift_events (
    id SERIAL PRIMARY KEY,
    event_id VARCHAR(64) UNIQUE NOT NULL,
    scenario VARCHAR(32) NOT NULL DEFAULT 'live',
    feature VARCHAR(128) NOT NULL,
    metric_name VARCHAR(32) NOT NULL,
    statistic DOUBLE PRECISION NOT NULL,
    p_value DOUBLE PRECISION,
    adjusted_p_value DOUBLE PRECISION,
    threshold DOUBLE PRECISION NOT NULL,
    severity VARCHAR(16) NOT NULL,
    window_label VARCHAR(64) NOT NULL,
    sample_size INTEGER NOT NULL,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS retraining_jobs (
    id SERIAL PRIMARY KEY,
    job_id VARCHAR(64) UNIQUE NOT NULL,
    trigger VARCHAR(128) NOT NULL,
    status VARCHAR(32) NOT NULL,
    candidate_version VARCHAR(64),
    gate_results JSONB NOT NULL DEFAULT '{}'::jsonb,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id SERIAL PRIMARY KEY,
    audit_id VARCHAR(64) UNIQUE NOT NULL,
    actor VARCHAR(128) NOT NULL,
    actor_role VARCHAR(32) NOT NULL DEFAULT 'system',
    action VARCHAR(64) NOT NULL,
    resource VARCHAR(256) NOT NULL,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
