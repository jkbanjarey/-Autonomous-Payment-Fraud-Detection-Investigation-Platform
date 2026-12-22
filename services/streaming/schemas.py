"""Versioned transaction event contract and synthetic stream generator."""

from __future__ import annotations

import random
import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class TransactionEventV1(BaseModel):
    schema_version: str = Field(default="1.0")
    event_id: str = Field(default_factory=lambda: f"evt-{uuid.uuid4().hex[:12]}")
    idempotency_key: str
    transaction_id: str
    event_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    transaction_dt: float = Field(..., ge=0.0)
    amount: float = Field(..., gt=0.0, le=1_000_000.0)
    currency: str = Field(default="USD", min_length=3, max_length=10)
    synthetic_customer_id: str
    product_cd: str = Field(default="W")
    card_network: str = Field(default="visa")
    card_type: str = Field(default="debit")
    device_type: str = Field(default="desktop")
    device_info: str = Field(default="Windows")
    email_domain: str = Field(default="gmail.com")
    dist1: float | None = Field(default=None, ge=0.0)
    addr1: float | None = Field(default=None)
    source: str = Field(default="synthetic_stream")


def generate_synthetic_event(
    *,
    base_dt: float = 200000.0,
    customer_id: str | None = None,
    suspicious: bool | None = None,
    rng: random.Random | None = None,
) -> TransactionEventV1:
    r = rng or random.Random()
    is_suspicious = suspicious if suspicious is not None else (r.random() < 0.18)
    tx_id = f"TX-SIM-{uuid.uuid4().hex[:10].upper()}"
    cust = customer_id or f"CUST-{r.randint(1000, 1250)}"

    if is_suspicious:
        amount = round(r.uniform(950.0, 5800.0), 2)
        product_cd = r.choice(["C", "S"])
        device_info = r.choice(["Linux-Headless", "Unknown-Proxy"])
        email_domain = r.choice(["anonymous.org", "proton.me"])
        dist1 = round(r.uniform(55.0, 240.0), 2)
        dt = base_dt + r.uniform(0.0, 120.0)
    else:
        amount = round(r.uniform(12.0, 260.0), 2)
        product_cd = r.choice(["W", "H", "R"])
        device_info = r.choice(["Windows", "MacOS", "iOS Device", "Android"])
        email_domain = r.choice(["gmail.com", "yahoo.com", "outlook.com", "icloud.com"])
        dist1 = round(r.uniform(1.0, 28.0), 2)
        dt = base_dt + r.uniform(0.0, 3600.0)

    return TransactionEventV1(
        idempotency_key=f"idem-{tx_id}",
        transaction_id=tx_id,
        transaction_dt=round(dt, 2),
        amount=amount,
        synthetic_customer_id=cust,
        product_cd=product_cd,
        card_network=r.choice(["visa", "mastercard", "discover", "american express"]),
        card_type=r.choice(["debit", "credit"]),
        device_type=r.choice(["desktop", "mobile"]),
        device_info=device_info,
        email_domain=email_domain,
        dist1=dist1,
        addr1=float(r.choice([123, 204, 264, 299, 315, 330])),
    )


def event_to_dict(event: TransactionEventV1) -> dict[str, Any]:
    return event.model_dump(mode="json")
