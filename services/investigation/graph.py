"""Real LangGraph investigation workflow with read-only tools, citations, validation, and HITL pause."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from database.models import (
    FraudCase,
    FraudPrediction,
    InvestigationEvidence,
    InvestigationStep,
    Transaction,
    TransactionFeature,
)
from rag.retrieval.hybrid import HybridPolicyRetriever
from sentinelpay_core.config import get_settings
from sentinelpay_core.metrics import INVESTIGATION_DURATION_SECONDS, INVESTIGATIONS_TOTAL
from services.investigation.state import EvidenceItem, InvestigationReport, InvestigationState

try:
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log_step(state: InvestigationState, node: str, status: str, summary: dict[str, Any], error: str | None = None) -> dict[str, Any]:
    return {
        "step_id": f"stp-{uuid.uuid4().hex[:10]}",
        "node": node,
        "status": status,
        "output_summary": summary,
        "error_message": error,
        "ts": _now_iso(),
    }


def _build_policy_query(tx_ctx: dict[str, Any], pred: dict[str, Any]) -> str:
    parts = ["fraud review policy"]
    amt = float(tx_ctx.get("amount", 0.0))
    feats = tx_ctx.get("features", {})
    if amt >= 2500.0:
        parts.append("high value transaction escalation threshold")
    if float(feats.get("tx_count_5m", 0.0)) >= 3:
        parts.append("velocity burst card testing 5 minutes")
    if float(feats.get("prior_confirmed_fraud", 0.0)) >= 1:
        parts.append("prior confirmed fraud repeat risk")
    dev = str(tx_ctx.get("device_info", ""))
    if dev in {"Linux-Headless", "Unknown-Proxy"}:
        parts.append("headless proxy device email anomaly")
    if pred.get("decision") in {"REVIEW", "DECLINE"}:
        parts.append("human approval evidence traceability")
    return " ".join(parts)


class InvestigationWorkflow:
    """Controlled, read-only, evidence-grounded fraud investigation agent."""

    def __init__(self, retriever: HybridPolicyRetriever | None = None) -> None:
        self.settings = get_settings()
        self.retriever = retriever or HybridPolicyRetriever()
        self._checkpointer = MemorySaver() if LANGGRAPH_AVAILABLE else None

    def _run_with_retry(self, fn: Any, node_name: str, retries: int = 2) -> Any:
        last_exc: Exception | None = None
        for _ in range(retries + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"Node {node_name} failed after {retries + 1} attempts: {last_exc}") from last_exc

    def _build_graph(self, session: Session):
        def load_case(state: InvestigationState) -> dict[str, Any]:
            case = session.query(FraudCase).filter(FraudCase.case_id == state["case_id"]).first()
            if not case:
                return {
                    "errors": state["errors"] + [f"Case not found: {state['case_id']}"],
                    "status": "FAILED",
                    "step_logs": state["step_logs"] + [_log_step(state, "load_case", "FAILED", {"case_id": state["case_id"]})],
                }
            return {
                "transaction_id": case.transaction_id,
                "status": "INVESTIGATING",
                "step_logs": state["step_logs"] + [
                    _log_step(state, "load_case", "COMPLETED", {"case_id": case.case_id, "priority": case.priority})
                ],
            }

        def fetch_transaction_context(state: InvestigationState) -> dict[str, Any]:
            if state["status"] == "FAILED":
                return {}
            tx_id = state["transaction_id"]

            def _read() -> dict[str, Any]:
                tx = session.query(Transaction).filter(Transaction.transaction_id == tx_id).first()
                if not tx:
                    raise ValueError(f"Transaction not found: {tx_id}")
                feat = (
                    session.query(TransactionFeature)
                    .filter(TransactionFeature.transaction_id == tx_id)
                    .order_by(TransactionFeature.created_at.desc())
                    .first()
                )
                prior_count = (
                    session.query(Transaction)
                    .filter(
                        Transaction.synthetic_customer_id == tx.synthetic_customer_id,
                        Transaction.transaction_dt < tx.transaction_dt,
                    )
                    .count()
                )
                return {
                    "transaction_id": tx.transaction_id,
                    "synthetic_customer_id": tx.synthetic_customer_id,
                    "amount": float(tx.amount),
                    "currency": tx.currency,
                    "event_time": tx.event_time.isoformat(),
                    "transaction_dt": float(tx.transaction_dt),
                    "product_cd": tx.product_cd,
                    "card_network": tx.card_network,
                    "card_type": tx.card_type,
                    "device_type": tx.device_type,
                    "device_info": tx.device_info,
                    "email_domain": tx.email_domain,
                    "prior_transaction_count_in_db": int(prior_count),
                    "features": feat.feature_payload if feat else {},
                }

            try:
                ctx = self._run_with_retry(_read, "fetch_transaction_context", retries=self.settings.agent_max_retries)
                return {
                    "transaction_context": ctx,
                    "step_logs": state["step_logs"] + [
                        _log_step(
                            state,
                            "fetch_transaction_context",
                            "COMPLETED",
                            {"amount": ctx["amount"], "prior_tx_count": ctx["prior_transaction_count_in_db"]},
                        )
                    ],
                }
            except Exception as exc:
                return {
                    "errors": state["errors"] + [str(exc)],
                    "status": "FAILED",
                    "step_logs": state["step_logs"] + [_log_step(state, "fetch_transaction_context", "FAILED", {}, str(exc))],
                }

        def fetch_model_explanation(state: InvestigationState) -> dict[str, Any]:
            if state["status"] == "FAILED":
                return {}
            tx_id = state["transaction_id"]
            pred = (
                session.query(FraudPrediction)
                .filter(FraudPrediction.transaction_id == tx_id, FraudPrediction.is_shadow.is_(False))
                .order_by(FraudPrediction.created_at.desc())
                .first()
            )
            if not pred:
                return {
                    "errors": state["errors"] + [f"No prediction found for {tx_id}"],
                    "status": "FAILED",
                    "step_logs": state["step_logs"] + [_log_step(state, "fetch_model_explanation", "FAILED", {})],
                }
            pred_dict = {
                "model_version": pred.model_version,
                "policy_version": pred.policy_version,
                "probability": float(pred.probability),
                "decision": pred.decision,
                "triggered_rules": pred.triggered_rules or [],
            }
            exp_dict = pred.explanation_payload or {}
            return {
                "model_prediction": pred_dict,
                "shap_explanation": exp_dict,
                "step_logs": state["step_logs"] + [
                    _log_step(
                        state,
                        "fetch_model_explanation",
                        "COMPLETED",
                        {
                            "model_version": pred_dict["model_version"],
                            "probability": pred_dict["probability"],
                            "explanation_method": exp_dict.get("method", "unavailable"),
                        },
                    )
                ],
            }

        def retrieve_policy(state: InvestigationState) -> dict[str, Any]:
            if state["status"] == "FAILED":
                return {}
            query = _build_policy_query(state["transaction_context"], state["model_prediction"])
            chunks = self.retriever.search(query, top_k=self.settings.rag_top_k)
            return {
                "retrieved_policy_chunks": chunks,
                "step_logs": state["step_logs"] + [
                    _log_step(
                        state,
                        "retrieve_policy",
                        "COMPLETED",
                        {"query": query, "retrieved_count": len(chunks), "doc_ids": [c["document_id"] for c in chunks]},
                    )
                ],
            }

        def analyze_evidence(state: InvestigationState) -> dict[str, Any]:
            if state["status"] == "FAILED":
                return {}
            tx = state["transaction_context"]
            pred = state["model_prediction"]
            exp = state["shap_explanation"]
            feats = tx.get("features", {})
            items: list[dict[str, Any]] = []

            # Observed facts (read-only tool outputs)
            items.append(
                EvidenceItem(
                    evidence_id=f"ev-{uuid.uuid4().hex[:8]}",
                    source_type="transaction_history",
                    source_ref=f"tx:{tx['transaction_id']}",
                    claim_type="observed_fact",
                    summary=(
                        f"Transaction {tx['transaction_id']} for {tx['amount']:.2f} {tx['currency']} "
                        f"on product '{tx['product_cd']}' using device '{tx.get('device_info') or 'missing'}' "
                        f"and email domain '{tx.get('email_domain') or 'missing'}'."
                    ),
                    payload={"amount": tx["amount"], "device_info": tx.get("device_info")},
                ).model_dump()
            )
            items.append(
                EvidenceItem(
                    evidence_id=f"ev-{uuid.uuid4().hex[:8]}",
                    source_type="transaction_history",
                    source_ref=f"history:{tx['synthetic_customer_id']}",
                    claim_type="observed_fact",
                    summary=(
                        f"Prior strictly-earlier history shows {tx['prior_transaction_count_in_db']} DB transactions; "
                        f"rolling counts: 5m={int(feats.get('tx_count_5m', 0))}, "
                        f"1h={int(feats.get('tx_count_1h', 0))}, 24h={int(feats.get('tx_count_24h', 0))}; "
                        f"prior_confirmed_fraud={int(feats.get('prior_confirmed_fraud', 0))}; "
                        f"amt_zscore={float(feats.get('amt_zscore_vs_history', 0.0)):.2f}."
                    ),
                    payload={
                        "tx_count_5m": feats.get("tx_count_5m", 0),
                        "prior_confirmed_fraud": feats.get("prior_confirmed_fraud", 0),
                        "amt_zscore": feats.get("amt_zscore_vs_history", 0.0),
                    },
                ).model_dump()
            )

            # Model-derived signals
            top_feats = exp.get("top_contributions", [])[:5]
            top_summary = ", ".join(
                f"{f['feature']} ({f['contribution']:+.3f})" for f in top_feats
            ) or "none"
            items.append(
                EvidenceItem(
                    evidence_id=f"ev-{uuid.uuid4().hex[:8]}",
                    source_type="shap",
                    source_ref=f"model:{pred['model_version']}",
                    claim_type="model_signal",
                    summary=(
                        f"Model {pred['model_version']} produced calibrated fraud probability "
                        f"{pred['probability']:.4f}; policy {pred['policy_version']} recommended "
                        f"{pred['decision']} (rules: {', '.join(pred['triggered_rules']) or 'none'}). "
                        f"Top risk attributions ({exp.get('method', 'attribution')}): {top_summary}."
                    ),
                    payload={"probability": pred["probability"], "top_contributions": top_feats},
                ).model_dump()
            )

            # Policy citations
            for chunk in state["retrieved_policy_chunks"][:4]:
                items.append(
                    EvidenceItem(
                        evidence_id=f"ev-{uuid.uuid4().hex[:8]}",
                        source_type="policy_rag",
                        source_ref=chunk["chunk_id"],
                        claim_type="policy_citation",
                        summary=f"Cited {chunk['citation']} (score={chunk['score']:.3f}).",
                        payload={"citation": chunk["citation"], "document_id": chunk["document_id"]},
                    ).model_dump()
                )

            return {
                "evidence_items": items,
                "step_logs": state["step_logs"] + [
                    _log_step(state, "analyze_evidence", "COMPLETED", {"evidence_count": len(items)})
                ],
            }

        def validate_citations_and_claims(state: InvestigationState) -> dict[str, Any]:
            if state["status"] == "FAILED":
                return {}
            warnings: list[str] = []
            verified_count = 0
            policy_verified = 0
            for item in state["evidence_items"]:
                if item["source_type"] == "policy_rag":
                    chunk = self.retriever.get_chunk_by_id(item["source_ref"])
                    if chunk is None:
                        warnings.append(f"Unverified policy citation reference: {item['source_ref']}")
                        item["verified"] = False
                    else:
                        verified_count += 1
                        policy_verified += 1
                else:
                    verified_count += 1

            if policy_verified == 0:
                warnings.append("No verified policy citations were retrieved for this case.")

            result = {
                "status": "PASSED" if not warnings else "WARNINGS",
                "verified_evidence_count": verified_count,
                "policy_citations_verified": policy_verified,
                "warnings": warnings,
            }
            return {
                "validation_results": result,
                "step_logs": state["step_logs"] + [
                    _log_step(state, "validate_citations_and_claims", "COMPLETED", result)
                ],
            }

        def generate_report(state: InvestigationState) -> dict[str, Any]:
            if state["status"] == "FAILED":
                return {}
            tx = state["transaction_context"]
            pred = state["model_prediction"]
            feats = tx.get("features", {})
            val = state["validation_results"]

            observed = [e["summary"] for e in state["evidence_items"] if e["claim_type"] == "observed_fact"]
            signals = [e["summary"] for e in state["evidence_items"] if e["claim_type"] == "model_signal"]

            hypotheses: list[str] = []
            if float(feats.get("tx_count_5m", 0)) >= 3:
                hypotheses.append("Rapid prior transaction count suggests possible automated card-testing or duplicate checkout retries.")
            if float(feats.get("amt_zscore_vs_history", 0.0)) >= 2.0:
                hypotheses.append("Elevated transaction amount relative to customer history may indicate anomalous spend or account takeover.")
            if str(tx.get("device_info", "")) in {"Linux-Headless", "Unknown-Proxy"}:
                hypotheses.append("Headless or anonymizing device attribute warrants verification against benign privacy-tool usage.")
            if float(feats.get("prior_confirmed_fraud", 0)) >= 1:
                hypotheses.append("History of prior confirmed fraud significantly elevates repeat-compromise likelihood.")
            if not hypotheses:
                hypotheses.append("Signals appear moderate; confirm customer intent and billing consistency during human review.")

            citations = [
                {
                    "chunk_id": c["chunk_id"],
                    "document_id": c["document_id"],
                    "citation": c["citation"],
                    "score": str(c["score"]),
                }
                for c in state["retrieved_policy_chunks"][:4]
            ]

            if pred["decision"] == "DECLINE":
                rec = "DECLINE_RECOMMENDATION"
            elif pred["decision"] == "REVIEW" and float(pred["probability"]) >= 0.60:
                rec = "ESCALATE"
            elif pred["decision"] == "REVIEW":
                rec = "REVIEW"
            else:
                rec = "APPROVE"

            exec_summary = (
                f"Case {state['case_id']} ({tx['transaction_id']}, {tx['amount']:.2f} {tx['currency']}) scored "
                f"{pred['probability']:.4f} under {pred['model_version']}. "
                f"Policy {pred['policy_version']} issued {pred['decision']}. "
                f"Agent recommends '{rec}' pending authorized human review."
            )

            report = InvestigationReport(
                case_id=state["case_id"],
                transaction_id=tx["transaction_id"],
                executive_summary=exec_summary,
                observed_facts=observed,
                model_signals=signals,
                hypotheses=hypotheses,
                policy_citations=citations,
                recommendation=rec,
                confidence_note=(
                    "Offline deterministic synthesis (LLM_PROVIDER=mock) grounded strictly in "
                    "read-only tool outputs and verified policy citations."
                ),
                validation_status=val["status"],
                validation_warnings=val["warnings"],
            ).model_dump()

            return {
                "investigation_report": report,
                "recommendation": rec,
                "status": "PENDING_REVIEW",
                "step_logs": state["step_logs"] + [
                    _log_step(state, "generate_report", "COMPLETED", {"recommendation": rec, "validation_status": val["status"]})
                ],
            }

        def pause_for_human_review(state: InvestigationState) -> dict[str, Any]:
            if state["status"] == "FAILED":
                return {}
            return {
                "status": "PENDING_REVIEW",
                "step_logs": state["step_logs"] + [
                    _log_step(state, "pause_for_human_review", "WAITING_HITL", {"recommendation": state["recommendation"]})
                ],
            }

        if LANGGRAPH_AVAILABLE:
            builder = StateGraph(InvestigationState)
            builder.add_node("load_case", load_case)
            builder.add_node("fetch_transaction_context", fetch_transaction_context)
            builder.add_node("fetch_model_explanation", fetch_model_explanation)
            builder.add_node("retrieve_policy", retrieve_policy)
            builder.add_node("analyze_evidence", analyze_evidence)
            builder.add_node("validate_citations_and_claims", validate_citations_and_claims)
            builder.add_node("generate_report", generate_report)
            builder.add_node("pause_for_human_review", pause_for_human_review)

            builder.add_edge(START, "load_case")
            builder.add_edge("load_case", "fetch_transaction_context")
            builder.add_edge("fetch_transaction_context", "fetch_model_explanation")
            builder.add_edge("fetch_model_explanation", "retrieve_policy")
            builder.add_edge("retrieve_policy", "analyze_evidence")
            builder.add_edge("analyze_evidence", "validate_citations_and_claims")
            builder.add_edge("validate_citations_and_claims", "generate_report")
            builder.add_edge("generate_report", "pause_for_human_review")
            builder.add_edge("pause_for_human_review", END)
            return builder.compile(checkpointer=self._checkpointer)

        return [
            load_case,
            fetch_transaction_context,
            fetch_model_explanation,
            retrieve_policy,
            analyze_evidence,
            validate_citations_and_claims,
            generate_report,
            pause_for_human_review,
        ]

    def run_for_case(self, session: Session, case_id: str) -> InvestigationState:
        t0 = time.perf_counter()
        initial_state: InvestigationState = {
            "case_id": case_id,
            "transaction_id": "",
            "transaction_context": {},
            "model_prediction": {},
            "shap_explanation": {},
            "retrieved_policy_chunks": [],
            "evidence_items": [],
            "validation_results": {},
            "investigation_report": {},
            "recommendation": "REVIEW",
            "human_decision": None,
            "errors": [],
            "step_logs": [],
            "status": "STARTED",
        }

        graph_or_nodes = self._build_graph(session)
        if LANGGRAPH_AVAILABLE:
            config = {"configurable": {"thread_id": f"{case_id}-{uuid.uuid4().hex[:6]}"}}
            final_state = graph_or_nodes.invoke(initial_state, config=config)
        else:
            state = dict(initial_state)
            for node in graph_or_nodes:
                updates = node(state)  # type: ignore[arg-type]
                if updates:
                    state.update(updates)
            final_state = state  # type: ignore[assignment]

        # Persist steps, evidence, and report to database
        case = session.query(FraudCase).filter(FraudCase.case_id == case_id).first()
        if case is not None:
            case.status = final_state["status"]
            if final_state["investigation_report"]:
                case.investigation_report = final_state["investigation_report"]
                case.agent_recommendation = final_state["recommendation"]
            for st in final_state["step_logs"]:
                session.add(
                    InvestigationStep(
                        step_id=st["step_id"],
                        case_id=case_id,
                        node=st["node"],
                        status=st["status"],
                        output_summary=st["output_summary"],
                        error_message=st.get("error_message"),
                    )
                )
            for ev in final_state["evidence_items"]:
                session.add(
                    InvestigationEvidence(
                        evidence_id=ev["evidence_id"],
                        case_id=case_id,
                        source_type=ev["source_type"],
                        source_ref=ev["source_ref"],
                        claim_type=ev["claim_type"],
                        content={"summary": ev["summary"], **ev["payload"]},
                        verified=bool(ev.get("verified", True)),
                    )
                )
            session.commit()

        duration = time.perf_counter() - t0
        INVESTIGATION_DURATION_SECONDS.observe(duration)
        INVESTIGATIONS_TOTAL.labels(
            status=final_state["status"], recommendation=final_state["recommendation"]
        ).inc()
        return final_state
