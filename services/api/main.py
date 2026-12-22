"""FastAPI application exposing scoring, investigations, cases, models, monitoring, and RAG APIs."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.orm import Session

from database.models import (
    AuditLog,
    DriftEvent,
    FraudCase,
    FraudPrediction,
    HumanDecision,
    InvestigationEvidence,
    InvestigationStep,
    ModelVersion,
    Transaction,
    TransactionFeature,
)
from database.session import get_db, init_db, record_audit_event
from ml.features.engineering import FEATURE_VERSION
from ml.registry.registry import ModelRegistry
from pipelines.shadow_evaluation import check_promotion_gates, run_shadow_evaluation
from sentinelpay_core.config import get_settings
from sentinelpay_core.logging_utils import get_logger
from sentinelpay_core.metrics import CASE_DECISIONS_TOTAL
from sentinelpay_core.security import DEMO_USERS, Role, create_access_token
from services.api.deps import check_rate_limit, get_container, require_permission
from services.api.schemas import (
    HumanDecisionRequest,
    InvestigationStartRequest,
    ModelPromoteRequest,
    ModelRollbackRequest,
    RagSearchRequest,
    TokenRequest,
    TokenResponse,
    TransactionScoreRequest,
    TransactionScoreResponse,
)
from services.monitoring.drift_detector import analyze_drift, simulate_drift_scenario

logger = get_logger("sentinelpay.api")

app = FastAPI(
    title="SentinelPay Fraud Detection & Investigation API",
    version="1.0.0",
    description=(
        "Modular portfolio simulation platform separating real-time ML fraud scoring, "
        "deterministic policy decisions, LangGraph investigations, policy RAG, and MLOps governance."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    init_db()
    logger.info("SentinelPay API started", extra={"event": "startup"})


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:10]}"
    request.state.request_id = req_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "http_error",
            "detail": exc.detail,
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.get("/health")
def health() -> dict[str, Any]:
    container = get_container()
    return {
        "status": "ok",
        "service": "sentinelpay-api",
        "version": "1.0.0",
        "active_model_version": container.scoring_service.active_model_version,
        "challenger_model_version": container.scoring_service.challenger_model_version,
        "feature_backend": container.feature_service.backend,
        "policy_version": container.decision_engine.version,
        "simulation_only": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/api/v1/auth/token", response_model=TokenResponse)
def issue_demo_token(body: TokenRequest) -> TokenResponse:
    settings = get_settings()
    if body.username in DEMO_USERS:
        info = DEMO_USERS[body.username]
        role = info["role"].value
        subject = info["user_id"]
    elif settings.demo_mode:
        role_val = body.role or Role.ANALYST.value
        try:
            Role(role_val)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Unknown role: {role_val}") from exc
        role = role_val
        subject = body.username
    else:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_access_token(subject=subject, role=role)
    return TokenResponse(
        access_token=token,
        subject=subject,
        role=role,
        expires_minutes=settings.jwt_expire_minutes,
    )


@app.post(
    "/api/v1/transactions/score",
    response_model=TransactionScoreResponse,
    dependencies=[Depends(check_rate_limit)],
)
def score_transaction(
    body: TransactionScoreRequest,
    db: Session = Depends(get_db),
    user: dict[str, Any] = Depends(require_permission("transactions:score")),
) -> TransactionScoreResponse:
    container = get_container()
    idem_key = body.idempotency_key or f"idem-{body.transaction_id}"

    # 1. Idempotency replay check
    existing_tx = (
        db.query(Transaction)
        .filter((Transaction.idempotency_key == idem_key) | (Transaction.transaction_id == body.transaction_id))
        .first()
    )
    if existing_tx:
        existing_pred = (
            db.query(FraudPrediction)
            .filter(FraudPrediction.transaction_id == existing_tx.transaction_id, FraudPrediction.is_shadow.is_(False))
            .order_by(FraudPrediction.created_at.desc())
            .first()
        )
        existing_case = (
            db.query(FraudCase).filter(FraudCase.transaction_id == existing_tx.transaction_id).first()
        )
        if existing_pred:
            return TransactionScoreResponse(
                transaction_id=existing_tx.transaction_id,
                idempotency_replayed=True,
                model_version=existing_pred.model_version,
                policy_version=existing_pred.policy_version,
                probability=float(existing_pred.probability),
                decision=existing_pred.decision,
                priority=existing_case.priority if existing_case else "LOW",
                triggered_rules=existing_pred.triggered_rules or [],
                requires_human_approval=existing_pred.decision in {"REVIEW", "DECLINE"},
                case_id=existing_case.case_id if existing_case else None,
                explanation=existing_pred.explanation_payload or {},
                latency_ms=float(existing_pred.latency_ms),
                feature_backend=container.feature_service.backend,
                simulation_notice="Simulated recommendation only — not a real payment authorization action.",
                scored_at=existing_pred.created_at,
            )

    # 2. Point-in-time feature assembly (Redis w/ safe memory fallback)
    event_dict = body.model_dump(mode="json")
    features = container.feature_service.get_features_and_record(event_dict, record_event=True)

    # 3. Real-time ML inference + deterministic policy decision (NO LLM dependency!)
    try:
        result = container.scoring_service.score_features(features, include_explanation=True)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # 4. Persist transaction, features, prediction, optional shadow prediction, case & audit
    tx_row = Transaction(
        transaction_id=body.transaction_id,
        idempotency_key=idem_key,
        event_time=body.event_time,
        transaction_dt=body.transaction_dt,
        amount=body.amount,
        currency=body.currency,
        synthetic_customer_id=body.synthetic_customer_id,
        product_cd=body.product_cd,
        card_network=body.card_network,
        card_type=body.card_type,
        device_type=body.device_type,
        device_info=body.device_info,
        email_domain=body.email_domain,
        source=body.source,
        raw_payload=event_dict,
    )
    db.add(tx_row)
    db.flush()

    db.add(
        TransactionFeature(
            transaction_id=body.transaction_id,
            feature_version=FEATURE_VERSION,
            feature_payload=features,
        )
    )
    pred_row = FraudPrediction(
        transaction_id=body.transaction_id,
        model_version=result["model_version"],
        policy_version=result["policy_version"],
        probability=result["probability"],
        decision=result["decision"],
        triggered_rules=result["triggered_rules"],
        explanation_payload=result["explanation"],
        is_shadow=False,
        latency_ms=result["latency_ms"],
    )
    db.add(pred_row)

    shadow = result.get("shadow_prediction")
    if shadow:
        db.add(
            FraudPrediction(
                transaction_id=body.transaction_id,
                model_version=shadow["model_version"],
                policy_version=result["policy_version"],
                probability=shadow["probability"],
                decision=shadow["decision"],
                triggered_rules=[],
                explanation_payload={},
                is_shadow=True,
                latency_ms=shadow["latency_ms"],
            )
        )

    case_id: str | None = None
    if result["decision"] in {"REVIEW", "DECLINE"}:
        case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"
        db.add(
            FraudCase(
                case_id=case_id,
                transaction_id=body.transaction_id,
                status="OPEN",
                priority=result["priority"],
                risk_score=result["probability"],
                policy_recommendation=result["decision"],
            )
        )

    record_audit_event(
        db,
        actor=user["user_id"],
        actor_role=user["role"],
        action="transaction.scored",
        resource=f"transaction:{body.transaction_id}",
        details={
            "model_version": result["model_version"],
            "decision": result["decision"],
            "probability": result["probability"],
            "case_id": case_id,
        },
    )
    db.commit()
    db.refresh(pred_row)

    return TransactionScoreResponse(
        transaction_id=body.transaction_id,
        idempotency_replayed=False,
        model_version=result["model_version"],
        policy_version=result["policy_version"],
        probability=result["probability"],
        decision=result["decision"],
        priority=result["priority"],
        triggered_rules=result["triggered_rules"],
        requires_human_approval=result["requires_human_approval"],
        case_id=case_id,
        explanation=result["explanation"],
        latency_ms=result["latency_ms"],
        feature_backend=container.feature_service.backend,
        simulation_notice=result["simulation_notice"],
        scored_at=pred_row.created_at,
    )


@app.get("/api/v1/transactions")
def list_transactions(
    limit: int = Query(default=50, ge=1, le=500),
    decision: str | None = Query(default=None),
    db: Session = Depends(get_db),
    _user: dict[str, Any] = Depends(require_permission("transactions:read")),
) -> dict[str, Any]:
    txs = db.query(Transaction).order_by(Transaction.created_at.desc()).limit(limit).all()
    items = []
    for tx in txs:
        pred = (
            db.query(FraudPrediction)
            .filter(FraudPrediction.transaction_id == tx.transaction_id, FraudPrediction.is_shadow.is_(False))
            .order_by(FraudPrediction.created_at.desc())
            .first()
        )
        if decision and (not pred or pred.decision != decision.upper()):
            continue
        case = db.query(FraudCase).filter(FraudCase.transaction_id == tx.transaction_id).first()
        items.append(
            {
                "transaction_id": tx.transaction_id,
                "synthetic_customer_id": tx.synthetic_customer_id,
                "amount": tx.amount,
                "currency": tx.currency,
                "product_cd": tx.product_cd,
                "device_info": tx.device_info,
                "event_time": tx.event_time.isoformat(),
                "source": tx.source,
                "probability": pred.probability if pred else None,
                "decision": pred.decision if pred else None,
                "model_version": pred.model_version if pred else None,
                "latency_ms": pred.latency_ms if pred else None,
                "case_id": case.case_id if case else None,
                "case_status": case.status if case else None,
            }
        )
    return {"count": len(items), "items": items}


@app.get("/api/v1/transactions/{transaction_id}")
def get_transaction(
    transaction_id: str,
    db: Session = Depends(get_db),
    _user: dict[str, Any] = Depends(require_permission("transactions:read")),
) -> dict[str, Any]:
    tx = db.query(Transaction).filter(Transaction.transaction_id == transaction_id).first()
    if not tx:
        raise HTTPException(status_code=404, detail=f"Transaction not found: {transaction_id}")
    pred = (
        db.query(FraudPrediction)
        .filter(FraudPrediction.transaction_id == transaction_id, FraudPrediction.is_shadow.is_(False))
        .order_by(FraudPrediction.created_at.desc())
        .first()
    )
    feat = db.query(TransactionFeature).filter(TransactionFeature.transaction_id == transaction_id).first()
    case = db.query(FraudCase).filter(FraudCase.transaction_id == transaction_id).first()
    return {
        "transaction_id": tx.transaction_id,
        "synthetic_customer_id": tx.synthetic_customer_id,
        "amount": tx.amount,
        "currency": tx.currency,
        "product_cd": tx.product_cd,
        "card_network": tx.card_network,
        "card_type": tx.card_type,
        "device_type": tx.device_type,
        "device_info": tx.device_info,
        "email_domain": tx.email_domain,
        "event_time": tx.event_time.isoformat(),
        "source": tx.source,
        "features": feat.feature_payload if feat else {},
        "prediction": {
            "model_version": pred.model_version,
            "policy_version": pred.policy_version,
            "probability": pred.probability,
            "decision": pred.decision,
            "triggered_rules": pred.triggered_rules,
            "latency_ms": pred.latency_ms,
        }
        if pred
        else None,
        "case_id": case.case_id if case else None,
    }


@app.get("/api/v1/transactions/{transaction_id}/explanation")
def get_transaction_explanation(
    transaction_id: str,
    db: Session = Depends(get_db),
    _user: dict[str, Any] = Depends(require_permission("transactions:read")),
) -> dict[str, Any]:
    pred = (
        db.query(FraudPrediction)
        .filter(FraudPrediction.transaction_id == transaction_id, FraudPrediction.is_shadow.is_(False))
        .order_by(FraudPrediction.created_at.desc())
        .first()
    )
    if not pred:
        raise HTTPException(status_code=404, detail=f"No prediction found for {transaction_id}")
    return {
        "transaction_id": transaction_id,
        "model_version": pred.model_version,
        "probability": pred.probability,
        "decision": pred.decision,
        "explanation": pred.explanation_payload,
    }


@app.post("/api/v1/investigations")
def start_investigation(
    body: InvestigationStartRequest,
    db: Session = Depends(get_db),
    user: dict[str, Any] = Depends(require_permission("investigations:run")),
) -> dict[str, Any]:
    case = None
    if body.case_id:
        case = db.query(FraudCase).filter(FraudCase.case_id == body.case_id).first()
    elif body.transaction_id:
        case = db.query(FraudCase).filter(FraudCase.transaction_id == body.transaction_id).first()
        if not case:
            pred = (
                db.query(FraudPrediction)
                .filter(FraudPrediction.transaction_id == body.transaction_id, FraudPrediction.is_shadow.is_(False))
                .order_by(FraudPrediction.created_at.desc())
                .first()
            )
            if not pred:
                raise HTTPException(status_code=404, detail=f"Transaction not scored: {body.transaction_id}")
            case = FraudCase(
                case_id=f"CASE-{uuid.uuid4().hex[:8].upper()}",
                transaction_id=body.transaction_id,
                status="OPEN",
                priority="MEDIUM",
                risk_score=pred.probability,
                policy_recommendation=pred.decision,
            )
            db.add(case)
            db.commit()
            db.refresh(case)
    else:
        raise HTTPException(status_code=400, detail="Provide either case_id or transaction_id")

    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    investigator = get_container().get_investigator()
    final_state = investigator.run_for_case(db, case.case_id)
    record_audit_event(
        db,
        actor=user["user_id"],
        actor_role=user["role"],
        action="investigation.completed",
        resource=f"case:{case.case_id}",
        details={"status": final_state["status"], "recommendation": final_state["recommendation"]},
    )
    db.commit()

    return {
        "case_id": case.case_id,
        "transaction_id": final_state["transaction_id"],
        "status": final_state["status"],
        "recommendation": final_state["recommendation"],
        "validation_results": final_state["validation_results"],
        "report": final_state["investigation_report"],
        "steps": final_state["step_logs"],
        "evidence_count": len(final_state["evidence_items"]),
    }


@app.get("/api/v1/investigations/{case_id}")
def get_investigation(
    case_id: str,
    db: Session = Depends(get_db),
    _user: dict[str, Any] = Depends(require_permission("investigations:read")),
) -> dict[str, Any]:
    case = db.query(FraudCase).filter(FraudCase.case_id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail=f"Case not found: {case_id}")
    steps = (
        db.query(InvestigationStep)
        .filter(InvestigationStep.case_id == case_id)
        .order_by(InvestigationStep.id.asc())
        .all()
    )
    evidence = (
        db.query(InvestigationEvidence)
        .filter(InvestigationEvidence.case_id == case_id)
        .order_by(InvestigationEvidence.id.asc())
        .all()
    )
    decisions = (
        db.query(HumanDecision)
        .filter(HumanDecision.case_id == case_id)
        .order_by(HumanDecision.created_at.desc())
        .all()
    )
    return {
        "case_id": case.case_id,
        "transaction_id": case.transaction_id,
        "status": case.status,
        "priority": case.priority,
        "risk_score": case.risk_score,
        "policy_recommendation": case.policy_recommendation,
        "agent_recommendation": case.agent_recommendation,
        "report": case.investigation_report,
        "steps": [
            {
                "step_id": s.step_id,
                "node": s.node,
                "status": s.status,
                "output_summary": s.output_summary,
                "error_message": s.error_message,
            }
            for s in steps
        ],
        "evidence": [
            {
                "evidence_id": e.evidence_id,
                "source_type": e.source_type,
                "source_ref": e.source_ref,
                "claim_type": e.claim_type,
                "content": e.content,
                "verified": e.verified,
            }
            for e in evidence
        ],
        "human_decisions": [
            {
                "decision_id": d.decision_id,
                "reviewer_id": d.reviewer_id,
                "reviewer_role": d.reviewer_role,
                "decision": d.decision,
                "rationale": d.rationale,
                "created_at": d.created_at.isoformat(),
            }
            for d in decisions
        ],
    }


@app.get("/api/v1/cases")
def list_cases(
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
    _user: dict[str, Any] = Depends(require_permission("cases:read")),
) -> dict[str, Any]:
    q = db.query(FraudCase)
    if status_filter:
        q = q.filter(FraudCase.status == status_filter.upper())
    cases = q.order_by(FraudCase.created_at.desc()).limit(limit).all()
    return {
        "count": len(cases),
        "items": [
            {
                "case_id": c.case_id,
                "transaction_id": c.transaction_id,
                "status": c.status,
                "priority": c.priority,
                "risk_score": c.risk_score,
                "policy_recommendation": c.policy_recommendation,
                "agent_recommendation": c.agent_recommendation,
                "created_at": c.created_at.isoformat(),
                "updated_at": c.updated_at.isoformat(),
            }
            for c in cases
        ],
    }


def _record_case_decision(
    case_id: str,
    decision: str,
    rationale: str,
    db: Session,
    user: dict[str, Any],
) -> dict[str, Any]:
    case = db.query(FraudCase).filter(FraudCase.case_id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail=f"Case not found: {case_id}")
    dec = HumanDecision(
        decision_id=f"dec-{uuid.uuid4().hex[:10]}",
        case_id=case_id,
        reviewer_id=user["user_id"],
        reviewer_role=user["role"],
        decision=decision,
        rationale=rationale,
    )
    case.status = "APPROVED" if decision == "APPROVE" else "REJECTED"
    db.add(dec)
    record_audit_event(
        db,
        actor=user["user_id"],
        actor_role=user["role"],
        action=f"case.{decision.lower()}",
        resource=f"case:{case_id}",
        details={"rationale": rationale, "decision_id": dec.decision_id},
    )
    db.commit()
    CASE_DECISIONS_TOTAL.labels(decision=decision).inc()
    return {
        "case_id": case_id,
        "status": case.status,
        "decision_id": dec.decision_id,
        "decision": decision,
        "reviewer_id": user["user_id"],
        "reviewer_role": user["role"],
        "rationale": rationale,
    }


@app.post("/api/v1/cases/{case_id}/approve")
def approve_case(
    case_id: str,
    body: HumanDecisionRequest,
    db: Session = Depends(get_db),
    user: dict[str, Any] = Depends(require_permission("cases:approve")),
) -> dict[str, Any]:
    return _record_case_decision(case_id, "APPROVE", body.rationale, db, user)


@app.post("/api/v1/cases/{case_id}/reject")
def reject_case(
    case_id: str,
    body: HumanDecisionRequest,
    db: Session = Depends(get_db),
    user: dict[str, Any] = Depends(require_permission("cases:approve")),
) -> dict[str, Any]:
    return _record_case_decision(case_id, "REJECT", body.rationale, db, user)


@app.get("/api/v1/models/status")
def model_status(
    _user: dict[str, Any] = Depends(require_permission("models:read")),
) -> dict[str, Any]:
    reg = ModelRegistry()
    pointer = reg.get_active_pointer()
    versions = reg.list_versions()
    return {
        "pointer": pointer,
        "versions": versions,
        "count": len(versions),
    }


@app.post("/api/v1/models/evaluate")
def evaluate_candidate(
    body: ModelPromoteRequest,
    _user: dict[str, Any] = Depends(require_permission("models:evaluate")),
) -> dict[str, Any]:
    settings = get_settings()
    reg = ModelRegistry()
    pointer = reg.get_active_pointer()
    champ_ver = pointer.get("active_version")
    try:
        chall_bundle = reg.load_bundle(body.model_version)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    chall_test = chall_bundle["manifest"].get("metrics", {}).get("test", {})
    champ_test = None
    if champ_ver:
        champ_bundle = reg.load_bundle(champ_ver)
        champ_test = champ_bundle["manifest"].get("metrics", {}).get("test", {})

    gates = check_promotion_gates(
        challenger_metrics=chall_test,
        champion_metrics=champ_test,
        p95_latency_ms=float(chall_bundle["manifest"].get("p95_latency_ms", 0.0)),
    )

    shadow_report = None
    eval_path = settings.reports_dir / "test_eval_snapshot.csv"
    if champ_ver and champ_ver != body.model_version and eval_path.exists():
        eval_df = pd.read_csv(eval_path)
        shadow_report = run_shadow_evaluation(
            eval_df=eval_df,
            champion_version=champ_ver,
            challenger_version=body.model_version,
            registry=reg,
        )

    return {
        "candidate_version": body.model_version,
        "champion_version": champ_ver,
        "promotion_gates": gates,
        "shadow_evaluation": shadow_report,
    }


@app.post("/api/v1/models/promote")
def promote_model(
    body: ModelPromoteRequest,
    db: Session = Depends(get_db),
    user: dict[str, Any] = Depends(require_permission("models:promote")),
) -> dict[str, Any]:
    reg = ModelRegistry()
    try:
        bundle = reg.load_bundle(body.model_version)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    gates = check_promotion_gates(
        challenger_metrics=bundle["manifest"].get("metrics", {}).get("test", {}),
        p95_latency_ms=float(bundle["manifest"].get("p95_latency_ms", 0.0)),
    )
    if not gates["all_passed"] and not body.force:
        raise HTTPException(
            status_code=409,
            detail={"message": "Promotion gates failed", "gates": gates},
        )
    pointer = reg.promote_version(body.model_version, actor=user["user_id"])
    get_container().scoring_service.reload_models()
    mv = db.query(ModelVersion).filter(ModelVersion.model_version == body.model_version).first()
    if mv:
        db.query(ModelVersion).update({ModelVersion.is_active: False})
        mv.is_active = True
        mv.stage = "CHAMPION"
        mv.promoted_at = datetime.now(timezone.utc)
    record_audit_event(
        db,
        actor=user["user_id"],
        actor_role=user["role"],
        action="model.promoted",
        resource=f"model:{body.model_version}",
        details={"pointer": pointer, "gates_passed": gates["all_passed"], "forced": body.force},
    )
    db.commit()
    return {"pointer": pointer, "gates": gates}


@app.post("/api/v1/models/rollback")
def rollback_model(
    body: ModelRollbackRequest,
    db: Session = Depends(get_db),
    user: dict[str, Any] = Depends(require_permission("models:rollback")),
) -> dict[str, Any]:
    reg = ModelRegistry()
    try:
        pointer = reg.rollback(target_version=body.target_version, actor=user["user_id"])
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    get_container().scoring_service.reload_models()
    record_audit_event(
        db,
        actor=user["user_id"],
        actor_role=user["role"],
        action="model.rollback",
        resource=f"model:{pointer['active_version']}",
        details={"reason": body.reason, "pointer": pointer},
    )
    db.commit()
    return {"pointer": pointer, "reason": body.reason}


@app.get("/api/v1/monitoring/drift")
def get_drift_status(
    scenario: str | None = Query(default=None),
    db: Session = Depends(get_db),
    _user: dict[str, Any] = Depends(require_permission("monitoring:read")),
) -> dict[str, Any]:
    settings = get_settings()
    ref_path = settings.reports_dir / "reference_window.csv"
    if scenario and ref_path.exists():
        ref_df = pd.read_csv(ref_path)
        cur_df = simulate_drift_scenario(ref_df, scenario.upper())
        report = analyze_drift(ref_df, cur_df, scenario=scenario.upper(), window_label=f"sim_{scenario.upper()}")
        return report

    saved_drift = settings.reports_dir / "drift_simulation_report.json"
    db_events = db.query(DriftEvent).order_by(DriftEvent.created_at.desc()).limit(100).all()
    payload: dict[str, Any] = {
        "recent_events": [
            {
                "event_id": e.event_id,
                "scenario": e.scenario,
                "feature": e.feature,
                "metric_name": e.metric_name,
                "statistic": e.statistic,
                "p_value": e.p_value,
                "adjusted_p_value": e.adjusted_p_value,
                "threshold": e.threshold,
                "severity": e.severity,
                "window_label": e.window_label,
                "sample_size": e.sample_size,
                "created_at": e.created_at.isoformat(),
            }
            for e in db_events
        ]
    }
    if saved_drift.exists():
        payload["scenarios"] = json.loads(saved_drift.read_text(encoding="utf-8"))
    return payload


@app.get("/api/v1/audit")
def list_audit_logs(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    _user: dict[str, Any] = Depends(require_permission("monitoring:read")),
) -> dict[str, Any]:
    logs = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit).all()
    return {
        "count": len(logs),
        "items": [
            {
                "audit_id": a.audit_id,
                "actor": a.actor,
                "actor_role": a.actor_role,
                "action": a.action,
                "resource": a.resource,
                "details": a.details,
                "created_at": a.created_at.isoformat(),
            }
            for a in logs
        ],
    }


@app.post("/api/v1/rag/search")
def rag_search(
    body: RagSearchRequest,
    _user: dict[str, Any] = Depends(require_permission("rag:search")),
) -> dict[str, Any]:
    retriever = get_container().get_retriever()
    results = retriever.search(body.query, top_k=body.top_k)
    return {"query": body.query, "count": len(results), "results": results}


@app.get("/api/v1/overview")
def dashboard_overview(
    db: Session = Depends(get_db),
    _user: dict[str, Any] = Depends(require_permission("transactions:read")),
) -> dict[str, Any]:
    total_tx = db.query(Transaction).count()
    preds = db.query(FraudPrediction).filter(FraudPrediction.is_shadow.is_(False)).all()
    decisions = {"APPROVE": 0, "REVIEW": 0, "DECLINE": 0}
    latencies = []
    probs = []
    for p in preds:
        decisions[p.decision] = decisions.get(p.decision, 0) + 1
        latencies.append(float(p.latency_ms))
        probs.append(float(p.probability))

    open_cases = db.query(FraudCase).filter(FraudCase.status.in_(["OPEN", "PENDING_REVIEW", "INVESTIGATING"])).count()
    resolved_cases = db.query(FraudCase).filter(FraudCase.status.in_(["APPROVED", "REJECTED"])).count()
    settings = get_settings()
    training_report_path = Path(settings.reports_dir) / "training_evaluation_report.json"
    training_report = (
        json.loads(training_report_path.read_text(encoding="utf-8"))
        if training_report_path.exists()
        else None
    )
    rag_report_path = Path(settings.reports_dir) / "rag_evaluation_report.json"
    rag_report = (
        json.loads(rag_report_path.read_text(encoding="utf-8"))
        if rag_report_path.exists()
        else None
    )

    p95_lat = float(pd.Series(latencies).quantile(0.95)) if latencies else 0.0
    avg_prob = float(sum(probs) / len(probs)) if probs else 0.0
    return {
        "transactions_total": total_tx,
        "predictions_total": len(preds),
        "decisions": decisions,
        "open_cases": open_cases,
        "resolved_cases": resolved_cases,
        "avg_risk_probability": round(avg_prob, 4),
        "p95_latency_ms": round(p95_lat, 3),
        "active_model_version": get_container().scoring_service.active_model_version,
        "training_report": training_report,
        "rag_report": rag_report,
    }
