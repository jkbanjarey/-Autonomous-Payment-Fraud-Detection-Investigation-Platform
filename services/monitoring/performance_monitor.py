"""Delayed-label evaluation and data quality checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.evaluation.metrics import evaluate_predictions
from sentinelpay_core.config import get_settings, load_yaml_config


def check_data_quality(df: pd.DataFrame, required_columns: list[str] | None = None) -> dict[str, Any]:
    cfg = load_yaml_config(get_settings().monitoring_config_path).get("monitoring", {})
    max_missing = float(cfg.get("data_quality", {}).get("max_missing_rate", 0.35))
    req = required_columns or ["TransactionAmt", "ProductCD"]
    missing_cols = [c for c in req if c not in df.columns]
    missing_rates = {c: round(float(df[c].isna().mean()), 4) for c in df.columns}
    high_missing = {c: r for c, r in missing_rates.items() if r > max_missing}

    passed = len(missing_cols) == 0 and len(high_missing) == 0 and len(df) > 0
    return {
        "passed": passed,
        "row_count": int(len(df)),
        "missing_required_columns": missing_cols,
        "high_missing_columns": high_missing,
        "max_missing_rate_threshold": max_missing,
        "missing_rates": missing_rates,
    }


def evaluate_delayed_labels(
    labeled_df: pd.DataFrame,
    *,
    prob_column: str = "prediction_probability",
    label_column: str = "isFraud",
    threshold: float = 0.5,
) -> dict[str, Any]:
    if labeled_df.empty or prob_column not in labeled_df.columns or label_column not in labeled_df.columns:
        return {"status": "NO_LABELS", "sample_size": 0, "metrics": {}}
    valid = labeled_df.dropna(subset=[prob_column, label_column])
    if len(valid) < 20:
        return {"status": "INSUFFICIENT_LABELS", "sample_size": int(len(valid)), "metrics": {}}
    y_true = valid[label_column].to_numpy(dtype=int)
    y_prob = valid[prob_column].to_numpy(dtype=float)
    metrics = evaluate_predictions(y_true, y_prob, threshold=threshold)
    return {
        "status": "EVALUATED",
        "sample_size": int(len(valid)),
        "positives": int(np.sum(y_true == 1)),
        "metrics": metrics,
    }
