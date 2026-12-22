"""Online fraud predictor with explicit model version loading, explanations, and shadow support."""

from __future__ import annotations

import threading
import time
from typing import Any

import pandas as pd

from ml.explainability.explainer import explain_prediction
from ml.features.engineering import ALL_MODEL_FEATURES
from ml.registry.registry import ModelRegistry
from sentinelpay_core.metrics import ACTIVE_MODEL_INFO, SCORING_LATENCY_SECONDS, SCORING_REQUESTS_TOTAL
from services.fraud_scoring.decision_engine import PolicyDecision, RiskDecisionEngine


class FraudScoringService:
    """Real-time scoring service decoupled completely from LLM investigation."""

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        decision_engine: RiskDecisionEngine | None = None,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.decision_engine = decision_engine or RiskDecisionEngine()
        self._lock = threading.RLock()
        self._active_bundle: dict[str, Any] | None = None
        self._challenger_bundle: dict[str, Any] | None = None
        self.reload_models()

    def reload_models(self) -> dict[str, Any]:
        with self._lock:
            pointer = self.registry.get_active_pointer()
            active_ver = pointer.get("active_version")
            challenger_ver = pointer.get("challenger_version")
            if active_ver:
                self._active_bundle = self.registry.load_bundle(active_ver)
                ACTIVE_MODEL_INFO.labels(model_version=active_ver, stage="CHAMPION").set(1)
            else:
                self._active_bundle = None
            if challenger_ver:
                try:
                    self._challenger_bundle = self.registry.load_bundle(challenger_ver)
                except FileNotFoundError:
                    self._challenger_bundle = None
            else:
                self._challenger_bundle = None
            return pointer

    @property
    def active_model_version(self) -> str | None:
        with self._lock:
            return self._active_bundle["model_version"] if self._active_bundle else None

    @property
    def challenger_model_version(self) -> str | None:
        with self._lock:
            return self._challenger_bundle["model_version"] if self._challenger_bundle else None

    def _predict_with_bundle(
        self,
        bundle: dict[str, Any],
        features: dict[str, Any],
        include_explanation: bool = True,
    ) -> tuple[float, dict[str, Any], float]:
        t0 = time.perf_counter()
        row_df = pd.DataFrame([{col: features.get(col) for col in ALL_MODEL_FEATURES}])
        X = bundle["preprocessor"].transform(row_df)
        prob = float(bundle["model"].predict_proba(X)[0, 1])
        explanation = (
            explain_prediction(
                bundle["model"],
                X,
                bundle["feature_names"],
                top_k=8,
                baseline_vector=bundle["baseline_vector"],
            )
            if include_explanation
            else {}
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return round(prob, 6), explanation, latency_ms

    def score_features(
        self,
        features: dict[str, Any],
        *,
        include_explanation: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if self._active_bundle is None:
                # Attempt lazy reload in case model was trained after startup
                self.reload_models()
            if self._active_bundle is None:
                raise RuntimeError("No active fraud model is registered. Run scripts/train_and_register.py first.")
            active_bundle = self._active_bundle
            challenger_bundle = self._challenger_bundle

        prob, explanation, latency_ms = self._predict_with_bundle(
            active_bundle, features, include_explanation=include_explanation
        )
        decision: PolicyDecision = self.decision_engine.evaluate(probability=prob, features=features)
        model_ver = active_bundle["model_version"]

        SCORING_REQUESTS_TOTAL.labels(decision=decision.decision, model_version=model_ver).inc()
        SCORING_LATENCY_SECONDS.labels(model_version=model_ver).observe(latency_ms / 1000.0)

        shadow_result: dict[str, Any] | None = None
        if challenger_bundle is not None:
            try:
                c_prob, c_exp, c_lat = self._predict_with_bundle(
                    challenger_bundle, features, include_explanation=False
                )
                c_dec = self.decision_engine.evaluate(probability=c_prob, features=features)
                shadow_result = {
                    "model_version": challenger_bundle["model_version"],
                    "probability": c_prob,
                    "decision": c_dec.decision,
                    "latency_ms": c_lat,
                    "is_shadow": True,
                }
            except Exception:
                # Shadow failure must never impact production scoring path
                shadow_result = None

        return {
            "model_version": model_ver,
            "probability": prob,
            "decision": decision.decision,
            "policy_version": decision.policy_version,
            "triggered_rules": decision.triggered_rules,
            "priority": decision.priority,
            "requires_human_approval": decision.requires_human_approval,
            "simulation_notice": decision.simulation_notice,
            "explanation": explanation,
            "latency_ms": latency_ms,
            "shadow_prediction": shadow_result,
        }
