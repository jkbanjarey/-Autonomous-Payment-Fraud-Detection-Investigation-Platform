"""Application settings and YAML configuration loaders."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_env_file(REPO_ROOT / ".env")


class Settings(BaseModel):
    env: str = Field(default_factory=lambda: os.getenv("SENTINELPAY_ENV", "development"))
    log_level: str = Field(default_factory=lambda: os.getenv("SENTINELPAY_LOG_LEVEL", "INFO"))
    demo_mode: bool = Field(
        default_factory=lambda: os.getenv("SENTINELPAY_DEMO_MODE", "true").lower() == "true"
    )

    api_host: str = Field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = Field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    jwt_secret_key: str = Field(
        default_factory=lambda: os.getenv(
            "JWT_SECRET_KEY", "dev-only-insecure-secret-key-replace-in-prod-32chars"
        )
    )
    jwt_algorithm: str = Field(default_factory=lambda: os.getenv("JWT_ALGORITHM", "HS256"))
    jwt_expire_minutes: int = Field(
        default_factory=lambda: int(os.getenv("JWT_EXPIRE_MINUTES", "60"))
    )
    rate_limit_per_minute: int = Field(
        default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))
    )

    database_url: str = Field(
        default_factory=lambda: os.getenv("DATABASE_URL", f"sqlite:///{REPO_ROOT / 'sentinelpay.db'}")
    )

    redis_enabled: bool = Field(
        default_factory=lambda: os.getenv("REDIS_ENABLED", "false").lower() == "true"
    )
    redis_url: str = Field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    redis_feature_ttl_seconds: int = Field(
        default_factory=lambda: int(os.getenv("REDIS_FEATURE_TTL_SECONDS", "86400"))
    )

    kafka_enabled: bool = Field(
        default_factory=lambda: os.getenv("KAFKA_ENABLED", "false").lower() == "true"
    )
    kafka_bootstrap_servers: str = Field(
        default_factory=lambda: os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    )
    kafka_transactions_topic: str = Field(
        default_factory=lambda: os.getenv("KAFKA_TRANSACTIONS_TOPIC", "sentinelpay.transactions.v1")
    )
    kafka_scores_topic: str = Field(
        default_factory=lambda: os.getenv("KAFKA_SCORES_TOPIC", "sentinelpay.scores.v1")
    )
    kafka_dlq_topic: str = Field(
        default_factory=lambda: os.getenv("KAFKA_DLQ_TOPIC", "sentinelpay.transactions.dlq.v1")
    )
    kafka_consumer_group: str = Field(
        default_factory=lambda: os.getenv("KAFKA_CONSUMER_GROUP", "sentinelpay-scorer-v1")
    )

    mlflow_enabled: bool = Field(
        default_factory=lambda: os.getenv("MLFLOW_ENABLED", "false").lower() == "true"
    )
    mlflow_tracking_uri: str = Field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )
    mlflow_experiment_name: str = Field(
        default_factory=lambda: os.getenv("MLFLOW_EXPERIMENT_NAME", "sentinelpay-fraud-detection")
    )

    model_registry_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("MODEL_REGISTRY_DIR", str(REPO_ROOT / "artifacts" / "models")))
    )
    reports_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("REPORTS_DIR", str(REPO_ROOT / "artifacts" / "reports")))
    )
    active_model_pointer: Path = Field(
        default_factory=lambda: Path(os.getenv("ACTIVE_MODEL_POINTER", str(REPO_ROOT / "configs" / "active_model.json")))
    )
    model_config_path: Path = Field(
        default_factory=lambda: Path(os.getenv("MODEL_CONFIG_PATH", str(REPO_ROOT / "configs" / "model.yaml")))
    )
    risk_policy_path: Path = Field(
        default_factory=lambda: Path(os.getenv("RISK_POLICY_PATH", str(REPO_ROOT / "configs" / "risk_policy.yaml")))
    )
    monitoring_config_path: Path = Field(
        default_factory=lambda: Path(os.getenv("MONITORING_CONFIG_PATH", str(REPO_ROOT / "configs" / "monitoring.yaml")))
    )

    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mock"))
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = Field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    agent_tool_timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("AGENT_TOOL_TIMEOUT_SECONDS", "5.0"))
    )
    agent_max_retries: int = Field(default_factory=lambda: int(os.getenv("AGENT_MAX_RETRIES", "2")))

    rag_corpus_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("RAG_CORPUS_DIR", str(REPO_ROOT / "rag" / "corpus")))
    )
    rag_top_k: int = Field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "5")))
    rag_use_pgvector: bool = Field(
        default_factory=lambda: os.getenv("RAG_USE_PGVECTOR", "false").lower() == "true"
    )

    api_base_url: str = Field(default_factory=lambda: os.getenv("API_BASE_URL", "http://localhost:8000"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def load_yaml_config(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}
