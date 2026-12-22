"""FastAPI dependencies: auth/RBAC, rate limiting, and shared service container."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any

from fastapi import Depends, Header, HTTPException, Request, status

from sentinelpay_core.config import get_settings
from sentinelpay_core.security import decode_access_token, has_permission
from services.fraud_scoring.decision_engine import RiskDecisionEngine
from services.fraud_scoring.feature_service import FeatureService
from services.fraud_scoring.predictor import FraudScoringService


class ServiceContainer:
    def __init__(self) -> None:
        self.feature_service = FeatureService()
        self.decision_engine = RiskDecisionEngine()
        self.scoring_service = FraudScoringService(decision_engine=self.decision_engine)
        self._retriever: Any = None
        self._investigator: Any = None
        self._lock = threading.RLock()

    def get_retriever(self) -> Any:
        with self._lock:
            if self._retriever is None:
                from rag.retrieval.hybrid import HybridPolicyRetriever

                self._retriever = HybridPolicyRetriever()
            return self._retriever

    def get_investigator(self) -> Any:
        with self._lock:
            if self._investigator is None:
                from services.investigation.graph import InvestigationWorkflow

                self._investigator = InvestigationWorkflow(retriever=self.get_retriever())
            return self._investigator


_container: ServiceContainer | None = None
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_rate_lock = threading.Lock()


def get_container() -> ServiceContainer:
    global _container
    if _container is None:
        _container = ServiceContainer()
    return _container


def reset_container(container: ServiceContainer | None = None) -> None:
    global _container
    _container = container


def check_rate_limit(request: Request) -> None:
    limit = get_settings().rate_limit_per_minute
    if limit <= 0:
        return
    client_ip = request.client.host if request.client else "unknown"
    now = time.time()
    window_start = now - 60.0
    with _rate_lock:
        dq = _rate_buckets[client_ip]
        while dq and dq[0] < window_start:
            dq.popleft()
        if len(dq) >= limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded",
            )
        dq.append(now)


def get_current_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token",
        )
    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = decode_access_token(token)
        return {"user_id": payload["sub"], "role": payload["role"]}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid authentication token: {exc}",
        ) from exc


def require_permission(permission: str):
    def _dep(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if not has_permission(user["role"], permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user['role']}' lacks required permission '{permission}'",
            )
        return user

    return _dep
