"""Kafka producer with pluggable in-memory broker for reliable local tests."""

from __future__ import annotations

import json
import threading
from collections import defaultdict, deque
from typing import Any

from sentinelpay_core.config import get_settings
from sentinelpay_core.logging_utils import get_logger

logger = get_logger("sentinelpay.streaming.producer")


class InMemoryBroker:
    """Thread-safe local topic broker simulating Kafka topics and DLQ."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._topics: dict[str, deque[dict[str, Any]]] = defaultdict(deque)

    def publish(self, topic: str, payload: dict[str, Any], key: str | None = None) -> None:
        with self._lock:
            self._topics[topic].append({"key": key, "value": payload})

    def consume_batch(self, topic: str, max_items: int = 100) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        with self._lock:
            q = self._topics[topic]
            while q and len(items) < max_items:
                items.append(q.popleft())
        return items

    def topic_size(self, topic: str) -> int:
        with self._lock:
            return len(self._topics[topic])

    def peek_all(self, topic: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._topics[topic])


class TransactionProducer:
    def __init__(
        self,
        *,
        bootstrap_servers: str | None = None,
        topic: str | None = None,
        broker: InMemoryBroker | None = None,
        kafka_enabled: bool | None = None,
    ) -> None:
        settings = get_settings()
        self.bootstrap_servers = bootstrap_servers or settings.kafka_bootstrap_servers
        self.topic = topic or settings.kafka_transactions_topic
        self.kafka_enabled = settings.kafka_enabled if kafka_enabled is None else kafka_enabled
        self.broker = broker or InMemoryBroker()
        self._kafka_producer: Any = None
        if self.kafka_enabled:
            self._init_kafka()

    def _init_kafka(self) -> None:
        try:
            from kafka import KafkaProducer  # type: ignore

            self._kafka_producer = KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                key_serializer=lambda k: k.encode("utf-8") if k else None,
                retries=3,
                acks="all",
            )
            logger.info("Connected to Kafka producer", extra={"event": "kafka_producer_ready"})
        except Exception as exc:
            logger.warning(f"Kafka unavailable; falling back to in-memory broker: {exc}")
            self._kafka_producer = None

    def send(self, payload: dict[str, Any], key: str | None = None, topic: str | None = None) -> str:
        target_topic = topic or self.topic
        if self._kafka_producer is not None:
            future = self._kafka_producer.send(target_topic, key=key, value=payload)
            future.get(timeout=5)
            return "kafka"
        self.broker.publish(target_topic, payload, key=key)
        return "in_memory"
