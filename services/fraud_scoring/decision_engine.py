"""Deterministic, versioned risk policy engine (completely separate from ML model)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sentinelpay_core.config import get_settings, load_yaml_config


@dataclass(frozen=True)
class PolicyDecision:
    decision: str  # APPROVE | REVIEW | DECLINE
    policy_version: str
    triggered_rules: list[str]
    priority: str  # LOW | MEDIUM | HIGH | CRITICAL
    requires_human_approval: bool
    simulation_notice: str = "Simulated recommendation only — not a real payment authorization action."


class RiskDecisionEngine:
    def __init__(self, policy_path: Path | None = None) -> None:
        settings = get_settings()
        self.policy_path = Path(policy_path or settings.risk_policy_path)
        self.reload()

    def reload(self) -> None:
        raw = load_yaml_config(self.policy_path)
        self.policy = raw.get("risk_policy", {})
        self.version = str(self.policy.get("version", "1.0.0"))
        self.approve_max = float(self.policy.get("approve", {}).get("max_probability", 0.25))
        self.decline_min = float(self.policy.get("decline", {}).get("min_probability", 0.72))
        self.rules = list(self.policy.get("rules", []))

    def evaluate(
        self,
        *,
        probability: float,
        features: dict[str, Any],
    ) -> PolicyDecision:
        prob = max(0.0, min(1.0, float(probability)))
        triggered: list[str] = []
        priority = "LOW"

        if prob >= self.decline_min:
            decision = "DECLINE"
            priority = "CRITICAL"
            triggered.append(f"THRESHOLD-DECLINE(p>={self.decline_min:.2f})")
        elif prob >= self.approve_max:
            decision = "REVIEW"
            priority = "MEDIUM" if prob < 0.50 else "HIGH"
            triggered.append(f"THRESHOLD-REVIEW(p>={self.approve_max:.2f})")
        else:
            decision = "APPROVE"
            priority = "LOW"

        amount = float(features.get("TransactionAmt", 0.0))
        tx_count_5m = float(features.get("tx_count_5m", 0.0))
        prior_fraud = float(features.get("prior_confirmed_fraud", 0.0))

        for rule in self.rules:
            if not rule.get("enabled", True):
                continue
            rid = str(rule.get("id", "RULE-UNKNOWN"))
            if rid == "RULE-HIGH-AMOUNT-ESCALATION":
                if (
                    decision == "APPROVE"
                    and amount >= float(rule.get("min_amount", 2500.0))
                    and prob >= float(rule.get("min_probability", 0.12))
                ):
                    decision = str(rule.get("override_action", "REVIEW"))
                    priority = str(rule.get("priority", "HIGH"))
                    triggered.append(rid)
            elif rid == "RULE-VELOCITY-BURST":
                if (
                    decision == "APPROVE"
                    and tx_count_5m >= float(rule.get("min_tx_count_5m", 5))
                    and prob >= float(rule.get("min_probability", 0.15))
                ):
                    decision = str(rule.get("override_action", "REVIEW"))
                    priority = str(rule.get("priority", "HIGH"))
                    triggered.append(rid)
            elif rid == "RULE-PRIOR-FRAUD-FLAG":
                if (
                    decision == "APPROVE"
                    and prior_fraud >= float(rule.get("min_prior_confirmed_fraud", 1))
                    and prob >= float(rule.get("min_probability", 0.05))
                ):
                    decision = str(rule.get("override_action", "REVIEW"))
                    priority = str(rule.get("priority", "CRITICAL"))
                    triggered.append(rid)

        requires_human = decision in {"REVIEW", "DECLINE"}
        if decision == "DECLINE" and bool(self.policy.get("decline", {}).get("require_human_approval", True)):
            triggered.append("GUARDRAIL-HUMAN-APPROVAL-REQUIRED")

        return PolicyDecision(
            decision=decision,
            policy_version=self.version,
            triggered_rules=triggered,
            priority=priority,
            requires_human_approval=requires_human,
        )
