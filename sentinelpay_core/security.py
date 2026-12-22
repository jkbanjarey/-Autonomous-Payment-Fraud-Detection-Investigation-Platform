"""Zero-dependency HS256 JWT tokens, password hashing, and RBAC definitions."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from enum import Enum
from typing import Any

from sentinelpay_core.config import get_settings


class Role(str, Enum):
    ANALYST = "analyst"
    LEAD = "lead"
    ML_ENGINEER = "ml_engineer"
    PLATFORM_ENGINEER = "platform_engineer"
    ADMIN = "admin"


# Demo accounts (synthetic, local simulation only — NOT production credentials)
DEMO_USERS: dict[str, dict[str, Any]] = {
    "analyst_demo": {
        "user_id": "analyst-001",
        "password_salt": "sp_demo_salt_analyst",
        "role": Role.ANALYST,
        "display_name": "Demo Fraud Analyst",
    },
    "lead_demo": {
        "user_id": "lead-001",
        "password_salt": "sp_demo_salt_lead",
        "role": Role.LEAD,
        "display_name": "Demo Fraud Ops Lead",
    },
    "ml_demo": {
        "user_id": "ml-001",
        "password_salt": "sp_demo_salt_ml",
        "role": Role.ML_ENGINEER,
        "display_name": "Demo ML Engineer",
    },
    "admin_demo": {
        "user_id": "admin-001",
        "password_salt": "sp_demo_salt_admin",
        "role": Role.ADMIN,
        "display_name": "Demo Platform Admin",
    },
}

ROLE_PERMISSIONS: dict[Role, set[str]] = {
    Role.ANALYST: {
        "transactions:read",
        "transactions:score",
        "investigations:read",
        "investigations:run",
        "cases:read",
        "cases:review",
        "monitoring:read",
        "models:read",
        "rag:search",
    },
    Role.LEAD: {
        "transactions:read",
        "transactions:score",
        "investigations:read",
        "investigations:run",
        "cases:read",
        "cases:review",
        "cases:approve",
        "monitoring:read",
        "models:read",
        "rag:search",
    },
    Role.ML_ENGINEER: {
        "transactions:read",
        "monitoring:read",
        "models:read",
        "models:evaluate",
        "models:promote",
        "rag:search",
    },
    Role.PLATFORM_ENGINEER: {
        "monitoring:read",
        "models:read",
        "models:rollback",
        "transactions:read",
    },
    Role.ADMIN: {"*"},
}


def has_permission(role: str | Role, permission: str) -> bool:
    role_enum = role if isinstance(role, Role) else Role(role)
    perms = ROLE_PERMISSIONS.get(role_enum, set())
    return "*" in perms or permission in perms


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def create_access_token(
    subject: str,
    role: str | Role,
    expires_minutes: int | None = None,
    secret_key: str | None = None,
) -> str:
    settings = get_settings()
    secret = (secret_key or settings.jwt_secret_key).encode("utf-8")
    exp_mins = expires_minutes if expires_minutes is not None else settings.jwt_expire_minutes
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": subject,
        "role": role.value if isinstance(role, Role) else role,
        "iat": now,
        "exp": now + exp_mins * 60,
        "jti": secrets.token_hex(8),
    }
    h_seg = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_seg = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_seg}.{p_seg}".encode("ascii")
    sig = hmac.new(secret, signing_input, hashlib.sha256).digest()
    return f"{h_seg}.{p_seg}.{_b64url_encode(sig)}"


def decode_access_token(token: str, secret_key: str | None = None) -> dict[str, Any]:
    settings = get_settings()
    secret = (secret_key or settings.jwt_secret_key).encode("utf-8")
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Invalid token format")
    h_seg, p_seg, s_seg = parts
    signing_input = f"{h_seg}.{p_seg}".encode("ascii")
    expected_sig = hmac.new(secret, signing_input, hashlib.sha256).digest()
    actual_sig = _b64url_decode(s_seg)
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("Invalid token signature")
    payload = json.loads(_b64url_decode(p_seg).decode("utf-8"))
    if int(payload.get("exp", 0)) < int(time.time()):
        raise ValueError("Token expired")
    return payload
