"""Model explanation utilities (SHAP when installed; exact/perturbation attribution fallback)."""

from __future__ import annotations

from typing import Any

import numpy as np


def _unwrap_base_estimator(model: Any) -> Any:
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        return model.calibrated_classifiers_[0].estimator
    return model


def explain_prediction(
    model: Any,
    x_transformed: np.ndarray,
    feature_names: list[str],
    top_k: int = 8,
    baseline_vector: np.ndarray | None = None,
) -> dict[str, Any]:
    """Generate signed local feature contributions for a single transformed row."""
    x_row = np.asarray(x_transformed, dtype=float).reshape(1, -1)
    base_est = _unwrap_base_estimator(model)

    # 1. Preferred path: SHAP library if installed
    try:
        import shap  # type: ignore

        if hasattr(base_est, "coef_"):
            explainer = shap.LinearExplainer(base_est, baseline_vector.reshape(1, -1) if baseline_vector is not None else np.zeros_like(x_row))
        else:
            explainer = shap.TreeExplainer(base_est)
        vals = explainer.shap_values(x_row)
        if isinstance(vals, list):
            vals = vals[-1]
        shap_arr = np.asarray(vals, dtype=float).reshape(-1)
        method = "shap"
    except Exception:
        # 2. Exact linear contribution for Logistic Regression
        if hasattr(base_est, "coef_"):
            coef = np.asarray(base_est.coef_, dtype=float).reshape(-1)
            ref = baseline_vector.reshape(-1) if baseline_vector is not None else np.zeros_like(x_row[0])
            shap_arr = coef * (x_row[0] - ref)
            method = "exact_linear_log_odds_attribution"
        else:
            # 3. Deterministic leave-one-feature-out occlusion contribution vs baseline
            ref = baseline_vector.reshape(1, -1) if baseline_vector is not None else np.zeros_like(x_row)
            base_prob = float(model.predict_proba(x_row)[0, 1])
            shap_arr = np.zeros(x_row.shape[1], dtype=float)
            diffs = np.abs(x_row[0] - ref[0])
            # Evaluate non-trivial differing features for fast local latency (<15ms)
            candidate_idx = np.argsort(diffs)[::-1][: min(32, len(diffs))]
            perturbed = np.repeat(x_row, len(candidate_idx), axis=0)
            for out_i, feat_i in enumerate(candidate_idx):
                perturbed[out_i, feat_i] = ref[0, feat_i]
            if len(candidate_idx) > 0:
                pert_probs = model.predict_proba(perturbed)[:, 1]
                for out_i, feat_i in enumerate(candidate_idx):
                    shap_arr[feat_i] = base_prob - float(pert_probs[out_i])
            method = "occlusion_baseline_attribution"

    n_feats = min(len(feature_names), len(shap_arr))
    indices = np.argsort(np.abs(shap_arr[:n_feats]))[::-1][:top_k]
    top_contributions = []
    for idx in indices:
        contrib = float(shap_arr[idx])
        top_contributions.append(
            {
                "feature": feature_names[idx],
                "contribution": round(contrib, 5),
                "direction": "increases_risk" if contrib >= 0 else "decreases_risk",
                "transformed_value": round(float(x_row[0, idx]), 4),
            }
        )

    return {
        "method": method,
        "top_contributions": top_contributions,
        "attribution_sum": round(float(np.sum(shap_arr[:n_feats])), 5),
    }
