"""Idempotent transaction event consumer with bounded retries and dead-letter queue."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from sentinelpay_core.config import get_settings
from sentinelpay_core.logging_utils import get_logger
from services.streaming.producer import InMemoryBroker
from services.streaming.schemas import TransactionEventV1

logger = get_logger("sentinelpay.streaming.consumer")


class TransactionEventConsumer:
    """Consumes transaction events, enforces idempotency, retries transiently, and routes invalid items to DLQ."""

    def __init__(
        self,
        *,
        score_handler: Callable[[TransactionEventV1], dict[str, Any]],
        broker: InMemoryBroker,
        transactions_topic: str | None = None,
        scores_topic: str | None = None,
        dlq_topic: str | None = None,
        max_retries: int = 2,
    ) -> None:
        settings = get_settings()
        self.score_handler = score_handler
        self.broker = broker
        self.transactions_topic = transactions_topic or settings.kafka_transactions_topic
        self.scores_topic = scores_topic or settings.kafka_scores_topic
        self.dlq_topic = dlq_topic or settings.kafka_dlq_topic
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._processed_keys: set[str] = set()

    def process_single(self, raw_payload: dict[str, Any]) -> dict[str, Any]:
        # 1. Schema validation (invalid events go straight to DLQ)
        try:
            event = TransactionEventV1.model_validate(raw_payload)
        except ValidationError as exc:
            dlq_record = {
                "reason": "schema_validation_error",
                "errors": exc.errors(),
                "raw_payload": raw_payload,
            }
            self.broker.publish(self.dlq_topic, dlq_record)
            return {"status": "dlq", "reason": "schema_validation_error"}

        # 2. Idempotency check
        with self._lock:
            if event.idempotency_key in self._processed_keys:
                return {
                    "status": "duplicate_skipped",
                    "transaction_id": event.transaction_id,
                    "idempotency_key": event.idempotency_key,
                }

        # 3. Bounded retry execution
        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            try:
                result = self.score_handler(event)
                with self._lock:
                    self._processed_keys.add(event.idempotency_key)
                self.broker.publish(self.scores_topic, result, key=event.transaction_id)
                return {
                    "status": "scored",
                    "transaction_id": event.transaction_id,
                    "attempt": attempt + 1,
                    "result": result,
                }
            except Exception as exc:
                last_error = str(exc)
                logger.warning(
                    f"Scoring attempt {attempt + 1} failed for {event.transaction_id}: {last_error}"
                )

        # 4. Exhausted retries -> DLQ (no silent data loss)
        self.broker.publish(
            self.dlq_topic,
            {
                "reason": "processing_error",
                "attempts": self.max_retries + 1,
                "error": last_error,
                "raw_payload": raw_payload,
            },
            key=event.transaction_id,
        )
        return {"status": "dlq", "reason": "processing_error", "error": last_error}

    def process_available(self, max_items: int = 100) -> dict[str, int]:
        stats = {"scored": 0, "duplicate_skipped": 0, "dlq": 0}
        for msg in self.broker.consume_batch(self.transactions_topic, max_items=max_items):
            outcome = self.process_single(msg["value"])
            key = outcome["status"]
            stats[key] = stats.get(key, 0) + 1
        return stats
