"""Typed state schema and structured report contract for fraud investigations."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    evidence_id: str
    source_type: Literal["transaction_history", "shap", "policy_rag"]
    source_ref: str
    claim_type: Literal["observed_fact", "model_signal", "policy_citation", "hypothesis"]
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict)
    verified: bool = True


class InvestigationReport(BaseModel):
    case_id: str
    transaction_id: str
    executive_summary: str
    observed_facts: list[str]
    model_signals: list[str]
    hypotheses: list[str]
    policy_citations: list[dict[str, str]]
    recommendation: Literal["APPROVE", "REVIEW", "ESCALATE", "DECLINE_RECOMMENDATION"]
    confidence_note: str
    validation_status: Literal["PASSED", "WARNINGS"]
    validation_warnings: list[str] = Field(default_factory=list)
    synthesizer: str = "deterministic_local_synthesizer"
    safety_notice: str = (
        "Investigation report is analyst-assistance output only. "
        "Consequential decisions require authorized human approval."
    )


class InvestigationState(TypedDict):
    case_id: str
    transaction_id: str
    transaction_context: dict[str, Any]
    model_prediction: dict[str, Any]
    shap_explanation: dict[str, Any]
    retrieved_policy_chunks: list[dict[str, Any]]
    evidence_items: list[dict[str, Any]]
    validation_results: dict[str, Any]
    investigation_report: dict[str, Any]
    recommendation: str
    human_decision: dict[str, Any] | None
    errors: list[str]
    step_logs: list[dict[str, Any]]
    status: str
