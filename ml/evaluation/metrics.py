"""Evaluation metrics, confidence intervals, calibration, and cost-sensitive threshold selection."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p_hat = successes / total
    denom = 1.0 + (z * z) / total
    center = (p_hat + (z * z) / (2.0 * total)) / denom
    half_width = z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * total)) / total) / denom
    return (round(max(0.0, center - half_width), 4), round(min(1.0, center + half_width), 4))


def expected_cost(
    fp: int,
    fn: int,
    false_positive_cost: float = 12.0,
    false_negative_cost: float = 180.0,
) -> float:
    return round(float(fp * false_positive_cost + fn * false_negative_cost), 2)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    false_positive_cost: float = 12.0,
    false_negative_cost: float = 180.0,
) -> dict[str, Any]:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(fp + tn, 1))
    recall = float(recall_score(y_true_arr, y_pred, zero_division=0))
    precision = float(precision_score(y_true_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))

    has_both_classes = len(np.unique(y_true_arr)) > 1
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.0
    pr_auc = float(average_precision_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.0
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))

    cost = expected_cost(int(fp), int(fn), false_positive_cost, false_negative_cost)
    cost_per_tx = round(cost / max(len(y_true_arr), 1), 4)

    return {
        "sample_size": int(len(y_true_arr)),
        "positives": int(y_true_arr.sum()),
        "negatives": int((y_true_arr == 0).sum()),
        "threshold": round(float(threshold), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "recall_ci_95": list(wilson_ci(int(tp), int(tp + fn))),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "fpr_ci_95": list(wilson_ci(int(fp), int(fp + tn))),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "expected_cost": cost,
        "expected_cost_per_tx": cost_per_tx,
        "cost_assumptions": {
            "false_positive_cost": false_positive_cost,
            "false_negative_cost": false_negative_cost,
        },
    }


def select_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    false_positive_cost: float = 12.0,
    false_negative_cost: float = 180.0,
    min_threshold: float = 0.02,
    max_threshold: float = 0.85,
    steps: int = 84,
) -> tuple[float, dict[str, Any]]:
    """Select operating threshold minimizing expected business cost on calibration data."""
    best_thr = 0.5
    best_metrics = evaluate_predictions(y_true, y_prob, 0.5, false_positive_cost, false_negative_cost)
    for thr in np.linspace(min_threshold, max_threshold, steps):
        m = evaluate_predictions(y_true, y_prob, float(thr), false_positive_cost, false_negative_cost)
        if m["expected_cost"] < best_metrics["expected_cost"]:
            best_thr = float(thr)
            best_metrics = m
    return round(best_thr, 4), best_metrics
