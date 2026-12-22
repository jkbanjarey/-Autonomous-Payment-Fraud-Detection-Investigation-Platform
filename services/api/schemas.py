"""Versioned Pydantic request and response schemas for the SentinelPay API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class TokenRequest(BaseModel):
    username: str = Field(..., examples=["analyst_demo"])
    role: str | None = Field(default=None, description="Optional override in demo mode")


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    subject: str
    role: str
    expires_minutes: int


class TransactionScoreRequest(BaseModel):
    transaction_id: str = Field(..., min_length=1, max_length=128)
    idempotency_key: str | None = Field(default=None, max_length=128)
    event_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    transaction_dt: float = Field(default=100000.0, ge=0.0)
    amount: float = Field(..., gt=0.0, le=1_000_000.0)
    currency: str = Field(default="USD", min_length=3, max_length=10)
    synthetic_customer_id: str = Field(..., min_length=1, max_length=128)
    product_cd: str = Field(default="W", max_length=16)
    card_network: str | None = Field(default="visa", max_length=32)
    card_type: str | None = Field(default="debit", max_length=32)
    device_type: str | None = Field(default="desktop", max_length=32)
    device_info: str | None = Field(default="Windows", max_length=128)
    email_domain: str | None = Field(default="gmail.com", max_length=64)
    dist1: float | None = Field(default=None, ge=0.0)
    addr1: float | None = Field(default=None)
    source: str = Field(default="api", max_length=32)


class TransactionScoreResponse(BaseModel):
    transaction_id: str
    idempotency_replayed: bool = False
    model_version: str
    policy_version: str
    probability: float
    decision: str
    priority: str
    triggered_rules: list[str]
    requires_human_approval: bool
    case_id: str | None = None
    explanation: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float
    feature_backend: str = "memory"
    simulation_notice: str
    scored_at: datetime


class InvestigationStartRequest(BaseModel):
    case_id: str | None = None
    transaction_id: str | None = None


class HumanDecisionRequest(BaseModel):
    decision: str | None = None
    rationale: str = Field(default="", max_length=2000)


class ModelPromoteRequest(BaseModel):
    model_version: str
    force: bool = False


class ModelRollbackRequest(BaseModel):
    target_version: str | None = None
    reason: str = Field(default="Manual operator rollback", max_length=500)


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


class ErrorResponse(BaseModel):
    error: str
    detail: Any = None
    request_id: str | None = None
