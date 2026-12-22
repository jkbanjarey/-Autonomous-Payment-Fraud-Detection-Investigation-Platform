"""Controlled retraining trigger, shadow evaluation, and promotion gate checks."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from ml.evaluation.metrics import evaluate_predictions
from ml.features.engineering import ALL_MODEL_FEATURES
from ml.registry.registry import ModelRegistry
from sentinelpay_core.config import get_settings, load_yaml_config


def evaluate_retraining_trigger(
    *,
    drift_summary: dict[str, Any],
    delayed_perf: dict[str, Any],
    baseline_metrics: dict[str, Any],
    data_quality: dict[str, Any],
) -> dict[str, Any]:
    """Decide whether retraining should trigger using drift + quality + delayed-label gates.

    Explicitly avoids retraining solely because a single drift statistic crossed a threshold.
    """
    cfg = load_yaml_config(get_settings().monitoring_config_path).get("monitoring", {})
    gates = cfg.get("retraining_gates", {})
    min_labels = int(gates.get("min_new_labeled_rows", 300))
    min_pos = int(gates.get("min_new_fraud_labels", 10))
    max_recall_drop = float(gates.get("max_recall_drop", 0.05))
    max_pr_drop = float(gates.get("max_pr_auc_drop", 0.04))

    reasons: list[str] = []
    blockers: list[str] = []

    if not data_quality.get("passed", False):
        blockers.append("Data quality check failed; resolve schema/missingness before retraining.")

    label_count = int(delayed_perf.get("sample_size", 0))
    positives = int(delayed_perf.get("positives", 0))
    if label_count < min_labels or positives < min_pos:
        blockers.append(
            f"Insufficient delayed labels (got {label_count} rows / {positives} fraud; "
            f"require >= {min_labels} / {min_pos})."
        )

    critical_drifts = int(drift_summary.get("critical_count", 0))
    warning_drifts = int(drift_summary.get("warning_count", 0))
    if critical_drifts >= 2:
        reasons.append(f"Multiple critical drift signals detected ({critical_drifts} features).")

    cur_m = delayed_perf.get("metrics", {})
    base_recall = float(baseline_metrics.get("recall", 0.0))
    base_pr = float(baseline_metrics.get("pr_auc", 0.0))
    cur_recall = float(cur_m.get("recall", base_recall))
    cur_pr = float(cur_m.get("pr_auc", base_pr))

    if cur_m and (base_recall - cur_recall) >= max_recall_drop:
        reasons.append(f"Delayed-label recall dropped by {base_recall - cur_recall:.3f} (limit {max_recall_drop}).")
    if cur_m and (base_pr - cur_pr) >= max_pr_drop:
        reasons.append(f"Delayed-label PR-AUC dropped by {base_pr - cur_pr:.3f} (limit {max_pr_drop}).")

    should_retrain = (not blockers) and len(reasons) > 0
    if not should_retrain and not blockers:
        if critical_drifts == 1 or warning_drifts > 0:
            reasons.append("Single/warning drift signal alone does not trigger automatic retraining.")
        else:
            reasons.append("Model performance and feature distributions remain within acceptable bounds.")

    return {
        "should_retrain": should_retrain,
        "blockers": blockers,
        "reasons": reasons,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }


def run_shadow_evaluation(
    *,
    eval_df: pd.DataFrame,
    champion_version: str,
    challenger_version: str,
    registry: ModelRegistry | None = None,
) -> dict[str, Any]:
    """Compare champion and challenger on identical traffic without altering live decisions."""
    reg = registry or ModelRegistry()
    champ = reg.load_bundle(champion_version)
    chall = reg.load_bundle(challenger_version)

    X_champ = champ["preprocessor"].transform(eval_df[ALL_MODEL_FEATURES])
    X_chall = chall["preprocessor"].transform(eval_df[ALL_MODEL_FEATURES])
    champ_prob = champ["model"].predict_proba(X_champ)[:, 1]
    chall_prob = chall["model"].predict_proba(X_chall)[:, 1]

    champ_thr = float(champ["manifest"].get("threshold", 0.5))
    chall_thr = float(chall["manifest"].get("threshold", 0.5))
    champ_pred = (champ_prob >= champ_thr).astype(int)
    chall_pred = (chall_prob >= chall_thr).astype(int)

    agreement = float(np.mean(champ_pred == chall_pred))
    mean_abs_diff = float(np.mean(np.abs(champ_prob - chall_prob)))

    result: dict[str, Any] = {
        "champion_version": champion_version,
        "challenger_version": challenger_version,
        "sample_size": int(len(eval_df)),
        "decision_agreement_rate": round(agreement, 4),
        "mean_abs_prob_delta": round(mean_abs_diff, 5),
        "shadow_mode_note": "Challenger predictions are logged only and do NOT affect live recommendations.",
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }

    if "isFraud" in eval_df.columns:
        y_true = eval_df["isFraud"].to_numpy(dtype=int)
        result["champion_metrics"] = evaluate_predictions(y_true, champ_prob, threshold=champ_thr)
        result["challenger_metrics"] = evaluate_predictions(y_true, chall_prob, threshold=chall_thr)

    return result


def check_promotion_gates(
    *,
    challenger_metrics: dict[str, Any],
    champion_metrics: dict[str, Any] | None = None,
    p95_latency_ms: float = 0.0,
) -> dict[str, Any]:
    """Validate candidate metrics against promotion gates configured in configs/model.yaml."""
    cfg = load_yaml_config(get_settings().model_config_path).get("model", {})
    gates = cfg.get("promotion_gates", {})

    checks: dict[str, dict[str, Any]] = {}

    def _gate(name: str, passed: bool, value: Any, threshold: Any) -> None:
        checks[name] = {"passed": bool(passed), "value": value, "threshold": threshold}

    _gate(
        "min_labeled_samples",
        challenger_metrics.get("sample_size", 0) >= int(gates.get("min_labeled_samples", 200)),
        challenger_metrics.get("sample_size", 0),
        int(gates.get("min_labeled_samples", 200)),
    )
    _gate(
        "min_fraud_positives",
        challenger_metrics.get("positives", 0) >= int(gates.get("min_fraud_positives", 10)),
        challenger_metrics.get("positives", 0),
        int(gates.get("min_fraud_positives", 10)),
    )
    _gate(
        "min_pr_auc",
        challenger_metrics.get("pr_auc", 0.0) >= float(gates.get("min_pr_auc", 0.45)),
        challenger_metrics.get("pr_auc", 0.0),
        float(gates.get("min_pr_auc", 0.45)),
    )
    _gate(
        "min_recall",
        challenger_metrics.get("recall", 0.0) >= float(gates.get("min_recall", 0.65)),
        challenger_metrics.get("recall", 0.0),
        float(gates.get("min_recall", 0.65)),
    )
    _gate(
        "max_fpr",
        challenger_metrics.get("fpr", 1.0) <= float(gates.get("max_fpr", 0.08)),
        challenger_metrics.get("fpr", 1.0),
        float(gates.get("max_fpr", 0.08)),
    )
    _gate(
        "max_brier_score",
        challenger_metrics.get("brier_score", 1.0) <= float(gates.get("max_brier_score", 0.08)),
        challenger_metrics.get("brier_score", 1.0),
        float(gates.get("max_brier_score", 0.08)),
    )
    _gate(
        "max_p95_latency_ms",
        p95_latency_ms <= float(gates.get("max_p95_latency_ms", 150.0)),
        p95_latency_ms,
        float(gates.get("max_p95_latency_ms", 150.0)),
    )
    if champion_metrics and bool(gates.get("require_cost_improvement_or_parity", True)):
        tol = float(gates.get("cost_tolerance_ratio", 1.05))
        champ_cost = float(champion_metrics.get("expected_cost", 1e9))
        chall_cost = float(challenger_metrics.get("expected_cost", 1e9))
        _gate("cost_parity", chall_cost <= champ_cost * tol, chall_cost, round(champ_cost * tol, 2))

    all_passed = all(c["passed"] for c in checks.values())
    return {
        "all_passed": all_passed,
        "checks": checks,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
