"""Online point-in-time feature store backed by Redis with safe in-memory fallback."""

from __future__ import annotations

import json
import math
import threading
from collections import defaultdict, deque
from typing import Any

from ml.features.engineering import build_single_event_features
from sentinelpay_core.config import get_settings
from sentinelpay_core.metrics import CACHE_FALLBACK_TOTAL


class FeatureService:
    """Tracks strictly prior per-customer events to serve point-in-time online features."""

    def __init__(self, redis_enabled: bool | None = None, redis_url: str | None = None) -> None:
        settings = get_settings()
        self.redis_enabled = settings.redis_enabled if redis_enabled is None else redis_enabled
        self.redis_url = redis_url or settings.redis_url
        self.ttl_seconds = settings.redis_feature_ttl_seconds
        self._lock = threading.Lock()
        self._events: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
        self._confirmed_fraud: dict[str, int] = defaultdict(int)
        self._redis_client: Any = None
        self.backend = "memory"

        if self.redis_enabled:
            self._connect_redis()

    def _connect_redis(self) -> None:
        try:
            import redis  # type: ignore

            client = redis.from_url(self.redis_url, socket_timeout=0.5, socket_connect_timeout=0.5)
            client.ping()
            self._redis_client = client
            self.backend = "redis"
        except Exception:
            self._redis_client = None
            self.backend = "memory"
            CACHE_FALLBACK_TOTAL.inc()

    def _load_history(self, customer_id: str) -> tuple[list[tuple[float, float]], int]:
        if self._redis_client is not None:
            try:
                raw_events = self._redis_client.get(f"sp:hist:{customer_id}")
                raw_fraud = self._redis_client.get(f"sp:fraud:{customer_id}")
                events = [tuple(x) for x in json.loads(raw_events)] if raw_events else []
                fraud_cnt = int(raw_fraud) if raw_fraud else 0
                return events, fraud_cnt
            except Exception:
                CACHE_FALLBACK_TOTAL.inc()
        with self._lock:
            return list(self._events[customer_id]), int(self._confirmed_fraud[customer_id])

    def _save_history(self, customer_id: str, events: list[tuple[float, float]], fraud_cnt: int | None = None) -> None:
        if self._redis_client is not None:
            try:
                self._redis_client.setex(
                    f"sp:hist:{customer_id}", self.ttl_seconds, json.dumps(events[-200:])
                )
                if fraud_cnt is not None:
                    self._redis_client.setex(f"sp:fraud:{customer_id}", self.ttl_seconds, str(fraud_cnt))
                return
            except Exception:
                CACHE_FALLBACK_TOTAL.inc()
        with self._lock:
            self._events[customer_id] = deque(events[-200:], maxlen=200)
            if fraud_cnt is not None:
                self._confirmed_fraud[customer_id] = fraud_cnt

    def get_features_and_record(
        self,
        event: dict[str, Any],
        *,
        record_event: bool = True,
    ) -> dict[str, Any]:
        """Compute point-in-time features using strictly prior events, then optionally record."""
        customer_id = str(event.get("synthetic_customer_id", event.get("card1", "unknown")))
        dt = float(event.get("transaction_dt", event.get("TransactionDT", 0.0)))
        amt = float(event.get("amount", event.get("TransactionAmt", 0.0)))

        raw_events, fraud_cnt = self._load_history(customer_id)
        prior_events = [(t, a) for t, a in raw_events if t < dt]

        c5 = 0
        c1h = 0
        c24h = 0
        s1h = 0.0
        s24h = 0.0
        amts = []
        last_dt = None
        for ev_t, ev_amt in prior_events:
            amts.append(ev_amt)
            if last_dt is None or ev_t > last_dt:
                last_dt = ev_t
            gap = dt - ev_t
            if gap <= 86400.0:
                c24h += 1
                s24h += ev_amt
            if gap <= 3600.0:
                c1h += 1
                s1h += ev_amt
            if gap <= 300.0:
                c5 += 1

        if amts:
            mean_val = sum(amts) / len(amts)
            var_val = sum((x - mean_val) ** 2 for x in amts) / len(amts) if len(amts) > 1 else max(mean_val * 0.25, 1.0) ** 2
            std_val = max(math.sqrt(var_val), 1.0)
            gap_sec = max(0.0, dt - (last_dt or dt))
        else:
            mean_val = amt
            std_val = max(amt * 0.25, 1.0)
            gap_sec = 86400.0

        history_summary = {
            "hist_count": len(amts),
            "tx_count_5m": c5,
            "tx_count_1h": c1h,
            "tx_count_24h": c24h,
            "tx_amt_sum_1h": round(s1h, 4),
            "tx_amt_sum_24h": round(s24h, 4),
            "hist_amt_mean": round(mean_val, 4),
            "hist_amt_std": round(std_val, 4),
            "time_since_prev_tx_sec": round(gap_sec, 4),
            "prior_confirmed_fraud": fraud_cnt,
        }
        features = build_single_event_features(event, history_summary)

        if record_event:
            updated = sorted(raw_events + [(dt, amt)], key=lambda x: x[0])[-200:]
            self._save_history(customer_id, updated)

        return features

    def record_confirmed_fraud(self, customer_id: str) -> None:
        raw_events, fraud_cnt = self._load_history(customer_id)
        self._save_history(customer_id, raw_events, fraud_cnt=fraud_cnt + 1)
