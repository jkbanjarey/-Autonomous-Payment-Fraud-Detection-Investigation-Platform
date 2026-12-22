"""Seed synthetic demo transactions, fraud cases, LangGraph investigations, and audit logs."""

from __future__ import annotations

import hashlib
import random
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.models import FraudCase, FraudPrediction, PolicyDocument, Transaction, TransactionFeature
from database.session import init_db, record_audit_event, session_scope
from ml.features.engineering import FEATURE_VERSION
from rag.ingestion.chunker import load_policy_corpus
from sentinelpay_core.config import get_settings
from services.fraud_scoring.feature_service import FeatureService
from services.fraud_scoring.predictor import FraudScoringService
from services.investigation.graph import InvestigationWorkflow
from services.streaming.schemas import generate_synthetic_event


def main() -> None:
    settings = get_settings()
    init_db()
    feat_svc = FeatureService()
    scorer = FraudScoringService()
    workflow = InvestigationWorkflow()
    rng = random.Random(2026)

    # Register policy docs in DB
    chunks = load_policy_corpus(settings.rag_corpus_dir)
    seen_docs: set[str] = set()
    with session_scope() as session:
        for ch in chunks:
            if ch.document_id in seen_docs:
                continue
            seen_docs.add(ch.document_id)
            if not session.query(PolicyDocument).filter(PolicyDocument.document_id == ch.document_id).first():
                session.add(
                    PolicyDocument(
                        document_id=ch.document_id,
                        title=ch.title,
                        version=ch.version,
                        source=ch.source_path,
                        content_hash=hashlib.sha256(ch.content.encode("utf-8")).hexdigest()[:16],
                        doc_metadata=ch.metadata,
                    )
                )

    created_cases: list[str] = []
    with session_scope() as session:
        for i in range(25):
            suspicious = i % 5 == 0
            ev = generate_synthetic_event(base_dt=300000.0 + i * 180.0, suspicious=suspicious, rng=rng)
            ev_dict = ev.model_dump(mode="json")
            feats = feat_svc.get_features_and_record(ev_dict, record_event=True)
            res = scorer.score_features(feats, include_explanation=True)

            tx = Transaction(
                transaction_id=ev.transaction_id,
                idempotency_key=ev.idempotency_key,
                event_time=ev.event_time,
                transaction_dt=ev.transaction_dt,
                amount=ev.amount,
                currency=ev.currency,
                synthetic_customer_id=ev.synthetic_customer_id,
                product_cd=ev.product_cd,
                card_network=ev.card_network,
                card_type=ev.card_type,
                device_type=ev.device_type,
                device_info=ev.device_info,
                email_domain=ev.email_domain,
                source="demo_seed",
                raw_payload=ev_dict,
            )
            session.add(tx)
            session.flush()
            session.add(
                TransactionFeature(
                    transaction_id=ev.transaction_id,
                    feature_version=FEATURE_VERSION,
                    feature_payload=feats,
                )
            )
            session.add(
                FraudPrediction(
                    transaction_id=ev.transaction_id,
                    model_version=res["model_version"],
                    policy_version=res["policy_version"],
                    probability=res["probability"],
                    decision=res["decision"],
                    triggered_rules=res["triggered_rules"],
                    explanation_payload=res["explanation"],
                    is_shadow=False,
                    latency_ms=res["latency_ms"],
                )
            )
            if res["decision"] in {"REVIEW", "DECLINE"}:
                case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"
                session.add(
                    FraudCase(
                        case_id=case_id,
                        transaction_id=ev.transaction_id,
                        status="OPEN",
                        priority=res["priority"],
                        risk_score=res["probability"],
                        policy_recommendation=res["decision"],
                    )
                )
                created_cases.append(case_id)
            record_audit_event(
                session,
                actor="seed_demo",
                action="transaction.scored",
                resource=f"transaction:{ev.transaction_id}",
                details={"decision": res["decision"], "probability": res["probability"]},
            )

    # Investigate up to 3 created cases end-to-end
    with session_scope() as session:
        for cid in created_cases[:3]:
            workflow.run_for_case(session, cid)

    print(f"Seeded 25 synthetic transactions, {len(created_cases)} fraud cases, investigated {min(3, len(created_cases))}.")


if __name__ == "__main__":
    main()
