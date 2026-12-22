"""SentinelPay 5-page Streamlit Investigator Dashboard (API-only client, zero direct DB writes)."""

from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="SentinelPay Fraud Operations",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _headers() -> dict[str, str]:
    token = st.session_state.get("auth_token")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{API_BASE_URL}{path}", headers=_headers(), params=params, timeout=15.0)
        if resp.status_code == 200:
            return resp.json()
        st.error(f"GET {path} failed ({resp.status_code}): {resp.text}")
    except Exception as exc:
        st.error(f"Cannot reach SentinelPay API at {API_BASE_URL}: {exc}")
    return None


def _api_post(path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        resp = httpx.post(f"{API_BASE_URL}{path}", headers=_headers(), json=payload, timeout=30.0)
        if resp.status_code in (200, 201):
            return resp.json()
        st.error(f"POST {path} failed ({resp.status_code}): {resp.text}")
    except Exception as exc:
        st.error(f"Cannot reach SentinelPay API at {API_BASE_URL}: {exc}")
    return None


def _login_sidebar() -> bool:
    st.sidebar.title("🛡️ SentinelPay")
    st.sidebar.caption("Portfolio Simulation — Not connected to real payment rails.")
    st.sidebar.divider()

    if st.session_state.get("auth_token"):
        st.sidebar.success(
            f"Signed in: **{st.session_state.get('auth_subject')}** (`{st.session_state.get('auth_role')}`)"
        )
        if st.sidebar.button("Sign out", use_container_width=True):
            for k in ("auth_token", "auth_subject", "auth_role"):
                st.session_state.pop(k, None)
            st.rerun()
        return True

    user_choice = st.sidebar.selectbox(
        "Demo Account (RBAC)",
        ["admin_demo", "lead_demo", "analyst_demo", "ml_demo"],
    )
    if st.sidebar.button("Authenticate", type="primary", use_container_width=True):
        data = _api_post("/api/v1/auth/token", {"username": user_choice})
        if data:
            st.session_state["auth_token"] = data["access_token"]
            st.session_state["auth_subject"] = data["subject"]
            st.session_state["auth_role"] = data["role"]
            st.rerun()
    st.info("Authenticate in the sidebar using a demo RBAC account to access the SentinelPay dashboard.")
    return False


def page_overview() -> None:
    st.title("Fraud Operations Overview")
    st.caption(
        "Live simulated transaction counts are shown separately from temporal test-set model evaluation metrics."
    )
    data = _api_get("/api/v1/overview")
    if not data:
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Simulated Transactions", data["transactions_total"])
    c2.metric("Open / Pending Cases", data["open_cases"])
    c3.metric("Resolved Cases", data["resolved_cases"])
    c4.metric("Avg Risk Score", f"{data['avg_risk_probability']:.3f}")
    c5.metric("Local API p95 Latency", f"{data['p95_latency_ms']:.1f} ms")

    st.subheader("Policy Decision Breakdown (Live Simulated Stream)")
    dec_df = pd.DataFrame(
        [{"Decision": k, "Count": v} for k, v in data["decisions"].items()]
    )
    st.bar_chart(dec_df.set_index("Decision"))

    tr = data.get("training_report")
    if tr:
        st.subheader(f"Temporal Test-Set Model Comparison (`{tr['dataset_source']}`)")
        st.caption(tr.get("dataset_note", ""))
        rows = []
        for exp in tr.get("experiments", []):
            rows.append(
                {
                    "Model Version": exp["model_version"],
                    "Algorithm": exp["algorithm"],
                    "Threshold": exp["threshold"],
                    "Val PR-AUC": exp["val_pr_auc"],
                    "Test PR-AUC": exp["test_pr_auc"],
                    "Test ROC-AUC": exp["test_roc_auc"],
                    "Test Recall": exp["test_recall"],
                    "Test FPR": exp["test_fpr"],
                    "Brier": exp["test_brier"],
                    "p95 ms": exp["p95_latency_ms"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    rag = data.get("rag_report")
    if rag:
        st.subheader("Policy RAG Evaluation Snapshot")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric(f"Recall@{rag['k']}", rag["recall_at_k"])
        r2.metric("MRR", rag["mrr"])
        r3.metric("Citation Correctness", f"{rag['citation_correctness'] * 100:.1f}%")
        r4.metric("Abstention Accuracy", f"{rag['abstention_accuracy'] * 100:.1f}%")


def page_explorer() -> None:
    st.title("Transaction Explorer & Live Scoring")
    with st.expander("Score a New Synthetic Transaction", expanded=False):
        with st.form("score_form"):
            c1, c2, c3 = st.columns(3)
            tx_id = c1.text_input("Transaction ID", value="TX-DASH-001")
            cust_id = c2.text_input("Synthetic Customer ID", value="CUST-1042")
            amt = c3.number_input("Amount (USD)", min_value=1.0, max_value=50000.0, value=3250.0)
            c4, c5, c6 = st.columns(3)
            product_cd = c4.selectbox("Product Code", ["W", "C", "H", "R", "S"], index=1)
            device_info = c5.selectbox(
                "Device Info", ["Windows", "MacOS", "iOS Device", "Android", "Linux-Headless", "Unknown-Proxy"], index=4
            )
            email = c6.selectbox(
                "Email Domain", ["gmail.com", "yahoo.com", "outlook.com", "proton.me", "anonymous.org"], index=4
            )
            submitted = st.form_submit_button("Score Transaction", type="primary")
            if submitted:
                res = _api_post(
                    "/api/v1/transactions/score",
                    {
                        "transaction_id": tx_id,
                        "synthetic_customer_id": cust_id,
                        "amount": amt,
                        "product_cd": product_cd,
                        "device_info": device_info,
                        "email_domain": email,
                        "transaction_dt": 350000.0,
                        "dist1": 85.0 if device_info in ("Linux-Headless", "Unknown-Proxy") else 12.0,
                    },
                )
                if res:
                    st.success(
                        f"Decision: **{res['decision']}** | Probability: **{res['probability']:.4f}** | "
                        f"Case: `{res.get('case_id') or 'none'}`"
                    )
                    st.json(res)

    filter_dec = st.selectbox("Filter by Policy Decision", ["ALL", "APPROVE", "REVIEW", "DECLINE"])
    params = {"limit": 100}
    if filter_dec != "ALL":
        params["decision"] = filter_dec
    data = _api_get("/api/v1/transactions", params=params)
    if not data or not data["items"]:
        st.info("No transactions found. Score one above or run `python scripts/seed_demo.py`.")
        return

    df = pd.DataFrame(data["items"])
    st.dataframe(df, use_container_width=True, hide_index=True)

    selected_tx = st.selectbox("Inspect Transaction Explanation", df["transaction_id"].tolist())
    if selected_tx:
        exp = _api_get(f"/api/v1/transactions/{selected_tx}/explanation")
        if exp:
            st.subheader(f"Feature Attribution — `{selected_tx}`")
            contribs = exp.get("explanation", {}).get("top_contributions", [])
            st.caption(f"Method: `{exp.get('explanation', {}).get('method', 'unknown')}`")
            if contribs:
                cdf = pd.DataFrame(contribs)
                st.bar_chart(cdf.set_index("feature")["contribution"])
                st.dataframe(cdf, use_container_width=True, hide_index=True)


def page_investigation() -> None:
    st.title("AI Case Investigation & Human-in-the-Loop Review")
    cases_data = _api_get("/api/v1/cases", params={"limit": 100})
    if not cases_data or not cases_data["items"]:
        st.info("No fraud cases in queue yet.")
        return

    df = pd.DataFrame(cases_data["items"])
    st.dataframe(df, use_container_width=True, hide_index=True)

    case_id = st.selectbox("Select Case", df["case_id"].tolist())
    if not case_id:
        return

    col_run, _ = st.columns([1, 3])
    if col_run.button("Run / Re-run LangGraph Investigation", type="primary"):
        res = _api_post("/api/v1/investigations", {"case_id": case_id})
        if res:
            st.success(f"Investigation status: `{res['status']}` | Recommendation: `{res['recommendation']}`")
            st.rerun()

    inv = _api_get(f"/api/v1/investigations/{case_id}")
    if not inv:
        return

    report = inv.get("report")
    if report:
        st.subheader("Structured Evidence-Backed Report")
        st.write(report["executive_summary"])
        st.caption(report.get("safety_notice", ""))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Observed Facts (Read-Only Tools)**")
            for x in report.get("observed_facts", []):
                st.markdown(f"- {x}")
            st.markdown("**Model-Derived Signals**")
            for x in report.get("model_signals", []):
                st.markdown(f"- {x}")
        with c2:
            st.markdown("**Analyst Hypotheses (Require Verification)**")
            for x in report.get("hypotheses", []):
                st.markdown(f"- {x}")
            st.markdown("**Verified Policy Citations**")
            for c in report.get("policy_citations", []):
                st.markdown(f"- `{c['citation']}` (score={c['score']})")

    if inv.get("steps"):
        with st.expander("LangGraph Execution Trace"):
            st.dataframe(pd.DataFrame(inv["steps"]), use_container_width=True, hide_index=True)

    st.subheader("Authorized Human Decision")
    rationale = st.text_area("Reviewer Rationale", placeholder="Document evidence supporting your decision...")
    b1, b2 = st.columns(2)
    if b1.button("Approve Case (Override/Clear)", use_container_width=True):
        res = _api_post(f"/api/v1/cases/{case_id}/approve", {"rationale": rationale or "Approved by reviewer."})
        if res:
            st.success(f"Recorded APPROVE ({res['decision_id']})")
            st.rerun()
    if b2.button("Reject Case (Confirm Risk Escalation)", use_container_width=True):
        res = _api_post(f"/api/v1/cases/{case_id}/reject", {"rationale": rationale or "Confirmed risk by reviewer."})
        if res:
            st.warning(f"Recorded REJECT ({res['decision_id']})")
            st.rerun()

    if inv.get("human_decisions"):
        st.markdown("**Decision Audit History**")
        st.dataframe(pd.DataFrame(inv["human_decisions"]), use_container_width=True, hide_index=True)


def page_monitoring() -> None:
    st.title("Model Monitoring & Drift Simulation (R1–R4)")
    scenario = st.selectbox("Inspect Drift Scenario", ["R1", "R2", "R3", "R4"], index=1)
    report = _api_get("/api/v1/monitoring/drift", params={"scenario": scenario})
    if not report:
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Status", report.get("status", "N/A"))
    c2.metric("Sample Size", report.get("sample_size", 0))
    c3.metric("Warnings", report.get("warning_count", 0))
    c4.metric("Critical Shifts", report.get("critical_count", 0))
    st.info(report.get("note", ""))

    events = report.get("events", [])
    if events:
        edf = pd.DataFrame(
            [
                {
                    "Feature": e["feature"],
                    "Metric": e["metric_name"],
                    "Statistic": e["statistic"],
                    "Adj p-value": e.get("adjusted_p_value"),
                    "Threshold": e["threshold"],
                    "Severity": e["severity"],
                }
                for e in events
            ]
        )
        st.dataframe(edf, use_container_width=True, hide_index=True)
        psi_df = edf[edf["Metric"].isin(["PSI", "CAT_PSI"])]
        if not psi_df.empty:
            st.bar_chart(psi_df.set_index("Feature")["Statistic"])


def page_model_ops() -> None:
    st.title("Model Operations: Champion, Challenger & Rollback")
    status_data = _api_get("/api/v1/models/status")
    if not status_data:
        return

    ptr = status_data["pointer"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Active Champion", ptr.get("active_version") or "None")
    c2.metric("Previous (Rollback Target)", ptr.get("previous_version") or "None")
    c3.metric("Shadow Challenger", ptr.get("challenger_version") or "None")

    versions = status_data.get("versions", [])
    if versions:
        rows = []
        for v in versions:
            tm = v.get("metrics", {}).get("test", {})
            rows.append(
                {
                    "Version": v["model_version"],
                    "Algorithm": v["algorithm"],
                    "Active": v["is_active"],
                    "Dataset": v["dataset_source"],
                    "Threshold": v["threshold"],
                    "Test PR-AUC": tm.get("pr_auc"),
                    "Test Recall": tm.get("recall"),
                    "Test FPR": tm.get("fpr"),
                    "p95 ms": v.get("p95_latency_ms"),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        selected_ver = st.selectbox("Select Version for Evaluation / Promotion", [v["model_version"] for v in versions])
        b1, b2, b3 = st.columns(3)
        if b1.button("Evaluate Gates & Shadow", use_container_width=True):
            ev = _api_post("/api/v1/models/evaluate", {"model_version": selected_ver})
            if ev:
                st.json(ev)
        if b2.button("Promote to Champion", type="primary", use_container_width=True):
            res = _api_post("/api/v1/models/promote", {"model_version": selected_ver})
            if res:
                st.success(f"Promoted {selected_ver}")
                st.rerun()
        if b3.button("Rollback to Previous Champion", use_container_width=True):
            res = _api_post("/api/v1/models/rollback", {"reason": "Operator rollback from dashboard"})
            if res:
                st.warning(f"Rolled back to {res['pointer']['active_version']}")
                st.rerun()

    audit = _api_get("/api/v1/audit", params={"limit": 25})
    if audit and audit["items"]:
        st.subheader("Recent Audit Events")
        st.dataframe(pd.DataFrame(audit["items"]), use_container_width=True, hide_index=True)


def main() -> None:
    if not _login_sidebar():
        return
    page = st.sidebar.radio(
        "Navigation",
        [
            "Fraud Overview",
            "Transaction Explorer",
            "AI Investigation & HITL",
            "Model Monitoring & Drift",
            "Model Operations",
        ],
    )
    if page == "Fraud Overview":
        page_overview()
    elif page == "Transaction Explorer":
        page_explorer()
    elif page == "AI Investigation & HITL":
        page_investigation()
    elif page == "Model Monitoring & Drift":
        page_monitoring()
    elif page == "Model Operations":
        page_model_ops()


if __name__ == "__main__":
    main()
