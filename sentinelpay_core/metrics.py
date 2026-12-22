"""Prometheus metrics registry for SentinelPay API, ML, and agent telemetry."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

SCORING_REQUESTS_TOTAL = Counter(
    "sentinelpay_scoring_requests_total",
    "Total transaction scoring requests",
    ["decision", "model_version"],
)
SCORING_LATENCY_SECONDS = Histogram(
    "sentinelpay_scoring_latency_seconds",
    "Transaction scoring latency in seconds",
    ["model_version"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0),
)
INVESTIGATIONS_TOTAL = Counter(
    "sentinelpay_investigations_total",
    "Total LangGraph investigations executed",
    ["status", "recommendation"],
)
INVESTIGATION_DURATION_SECONDS = Histogram(
    "sentinelpay_investigation_duration_seconds",
    "Investigation workflow runtime in seconds",
)
CASE_DECISIONS_TOTAL = Counter(
    "sentinelpay_case_decisions_total",
    "Human review decisions recorded",
    ["decision"],
)
DRIFT_ALERTS_TOTAL = Counter(
    "sentinelpay_drift_alerts_total",
    "Drift alerts detected by severity",
    ["severity", "feature"],
)
ACTIVE_MODEL_INFO = Gauge(
    "sentinelpay_active_model_info",
    "Indicator gauge for currently active model version",
    ["model_version", "stage"],
)
CACHE_FALLBACK_TOTAL = Counter(
    "sentinelpay_cache_fallback_total",
    "Count of Redis feature cache fallbacks to in-memory store",
)
