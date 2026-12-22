"""Structured JSON logging with sensitive-field redaction."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

REDACTED_KEYS = {
    "password",
    "secret",
    "token",
    "api_key",
    "authorization",
    "jwt",
    "card_number",
    "pan",
    "cvv",
    "ssn",
    "p_emaildomain_raw",
}


def redact_sensitive(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: "[REDACTED]" if str(k).lower() in REDACTED_KEYS else redact_sensitive(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [redact_sensitive(item) for item in obj]
    return obj


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in ("request_id", "transaction_id", "case_id", "model_version", "event"):
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        extra_data = getattr(record, "extra_data", None)
        if extra_data is not None:
            payload["data"] = redact_sensitive(extra_data)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger
