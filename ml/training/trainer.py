"""Training pipeline comparing Logistic Regression, XGBoost/HistGB, and optional LightGBM."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from ml.data.pipeline import load_or_generate_dataset, save_manifest, temporal_split
from ml.evaluation.metrics import evaluate_predictions, select_optimal_threshold
from ml.features.engineering import (
    ALL_MODEL_FEATURES,
    FEATURE_VERSION,
    build_point_in_time_features,
    get_feature_names,
    make_preprocessor,
)
from ml.registry.registry import ModelRegistry, try_log_to_mlflow
from sentinelpay_core.config import get_settings, load_yaml_config


def _build_estimators(cfg: dict[str, Any], pos_weight: float, random_state: int) -> list[tuple[str, Any]]:
    cands_cfg = cfg.get("candidates", {})
    lr_cfg = cands_cfg.get("logistic_regression", {})
    estimators: list[tuple[str, Any]] = [
        (
            "logistic_regression",
            LogisticRegression(
                C=float(lr_cfg.get("C", 0.5)),
                max_iter=int(lr_cfg.get("max_iter", 500)),
                class_weight=lr_cfg.get("class_weight", "balanced"),
                random_state=random_state,
            ),
        )
    ]

    try:
        from xgboost import XGBClassifier  # type: ignore

        xgb_cfg = cands_cfg.get("xgboost", {})
        estimators.append(
            (
                "xgboost",
                XGBClassifier(
                    n_estimators=int(xgb_cfg.get("n_estimators", 220)),
                    max_depth=int(xgb_cfg.get("max_depth", 5)),
                    learning_rate=float(xgb_cfg.get("learning_rate", 0.06)),
                    subsample=float(xgb_cfg.get("subsample", 0.85)),
                    colsample_bytree=float(xgb_cfg.get("colsample_bytree", 0.85)),
                    min_child_weight=float(xgb_cfg.get("min_child_weight", 3)),
                    scale_pos_weight=pos_weight,
                    eval_metric=xgb_cfg.get("eval_metric", "aucpr"),
                    random_state=random_state,
                    n_jobs=1,
                ),
            )
        )
    except ImportError:
        # Honest fallback using scikit-learn's native histogram gradient boosting
        estimators.append(
            (
                "hist_gradient_boosting",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    max_depth=5,
                    learning_rate=0.06,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            )
        )

    try:
        from lightgbm import LGBMClassifier  # type: ignore

        lgb_cfg = cands_cfg.get("lightgbm", {})
        estimators.append(
            (
                "lightgbm",
                LGBMClassifier(
                    n_estimators=int(lgb_cfg.get("n_estimators", 220)),
                    max_depth=int(lgb_cfg.get("max_depth", 6)),
                    learning_rate=float(lgb_cfg.get("learning_rate", 0.06)),
                    num_leaves=int(lgb_cfg.get("num_leaves", 31)),
                    subsample=float(lgb_cfg.get("subsample", 0.85)),
                    colsample_bytree=float(lgb_cfg.get("colsample_bytree", 0.85)),
                    scale_pos_weight=pos_weight,
                    random_state=random_state,
                    verbose=-1,
                ),
            )
        )
    except ImportError:
        pass

    return estimators


def run_training_pipeline(
    *,
    registry: ModelRegistry | None = None,
    version_prefix: str = "v1.0",
    promote_best: bool = True,
    synthetic_rows: int | None = None,
    random_state: int | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    model_cfg = load_yaml_config(settings.model_config_path).get("model", {})
    ds_cfg = model_cfg.get("dataset", {})
    split_cfg = model_cfg.get("split", {})
    cost_cfg = model_cfg.get("cost_matrix", {})
    fp_cost = float(cost_cfg.get("false_positive_cost", 12.0))
    fn_cost = float(cost_cfg.get("false_negative_cost", 180.0))
    seed = int(random_state if random_state is not None else model_cfg.get("random_state", 42))
    n_rows = int(synthetic_rows if synthetic_rows is not None else ds_cfg.get("synthetic_rows", 12000))

    raw_df, manifest = load_or_generate_dataset(
        ieee_cis_dir=Path(ds_cfg.get("ieee_cis_dir", "data/raw/ieee-cis")),
        synthetic_rows=n_rows,
        synthetic_fraud_rate=float(ds_cfg.get("synthetic_fraud_rate", 0.038)),
        random_state=seed,
    )

    featured_df = build_point_in_time_features(raw_df)
    splits = temporal_split(
        featured_df,
        train_ratio=float(split_cfg.get("train_ratio", 0.55)),
        val_ratio=float(split_cfg.get("val_ratio", 0.10)),
        calibration_ratio=float(split_cfg.get("calibration_ratio", 0.05)),
        test_ratio=float(split_cfg.get("test_ratio", 0.30)),
    )

    # Fit preprocessor strictly on training data (zero leakage)
    preprocessor = make_preprocessor()
    X_train = preprocessor.fit_transform(splits.train[ALL_MODEL_FEATURES])
    y_train = splits.train["isFraud"].to_numpy(dtype=int)
    X_val = preprocessor.transform(splits.val[ALL_MODEL_FEATURES])
    y_val = splits.val["isFraud"].to_numpy(dtype=int)
    X_cal = preprocessor.transform(splits.calibration[ALL_MODEL_FEATURES])
    y_cal = splits.calibration["isFraud"].to_numpy(dtype=int)
    X_test = preprocessor.transform(splits.test[ALL_MODEL_FEATURES])
    y_test = splits.test["isFraud"].to_numpy(dtype=int)

    feature_names = get_feature_names(preprocessor)
    baseline_vector = np.median(X_train, axis=0)
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    reg = registry or ModelRegistry()
    out_reports = Path(reports_dir or settings.reports_dir)
    out_reports.mkdir(parents=True, exist_ok=True)
    save_manifest(manifest, out_reports / "dataset_manifest.json")

    experiments: list[dict[str, Any]] = []
    estimators = _build_estimators(model_cfg, pos_weight=pos_weight, random_state=seed)

    best_entry: dict[str, Any] | None = None
    for idx, (algo_name, estimator) in enumerate(estimators, start=1):
        t0 = time.perf_counter()
        estimator.fit(X_train, y_train)
        fit_seconds = round(time.perf_counter() - t0, 3)

        # Calibrate probabilities using validation set (Prefit -> untouched test set)
        cal_method = model_cfg.get("calibration", {}).get("method", "sigmoid")
        calibrated = CalibratedClassifierCV(estimator=estimator, method=cal_method, cv="prefit")
        calibrated.fit(X_val, y_val)

        # Threshold selection strictly on calibration partition
        cal_probs = calibrated.predict_proba(X_cal)[:, 1]
        threshold, cal_metrics = select_optimal_threshold(
            y_cal, cal_probs, false_positive_cost=fp_cost, false_negative_cost=fn_cost
        )

        # Measure single-row local inference latency p95
        latencies_ms: list[float] = []
        sample_rows = X_test[: min(100, len(X_test))]
        for r_i in range(len(sample_rows)):
            ts = time.perf_counter()
            _ = calibrated.predict_proba(sample_rows[r_i : r_i + 1])[0, 1]
            latencies_ms.append((time.perf_counter() - ts) * 1000.0)
        p95_latency_ms = round(float(np.percentile(latencies_ms, 95)), 3) if latencies_ms else 0.0

        val_probs = calibrated.predict_proba(X_val)[:, 1]
        val_metrics = evaluate_predictions(
            y_val, val_probs, threshold=threshold, false_positive_cost=fp_cost, false_negative_cost=fn_cost
        )
        # Final untouched temporal test evaluation (NOT used for model selection or tuning)
        test_probs = calibrated.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_predictions(
            y_test, test_probs, threshold=threshold, false_positive_cost=fp_cost, false_negative_cost=fn_cost
        )

        model_version = f"{version_prefix}-{algo_name}"
        meta = {
            "algorithm": algo_name,
            "feature_version": FEATURE_VERSION,
            "dataset_source": manifest["dataset_source"],
            "dataset_checksum": manifest["checksum"],
            "split_id": splits.metadata["split_id"],
            "split_metadata": splits.metadata,
            "threshold": threshold,
            "fit_seconds": fit_seconds,
            "p95_latency_ms": p95_latency_ms,
            "metrics": {
                "validation": val_metrics,
                "calibration": cal_metrics,
                "test": test_metrics,
            },
            "evaluation_date": datetime.now(timezone.utc).isoformat(),
            "selection_criterion": "validation PR-AUC (test set untouched for selection)",
        }
        artifact_dir = reg.save_bundle(
            model_version=model_version,
            model=calibrated,
            preprocessor=preprocessor,
            feature_names=feature_names,
            baseline_vector=baseline_vector,
            metadata=meta,
        )

        mlflow_run_id = None
        if settings.mlflow_enabled:
            mlflow_run_id = try_log_to_mlflow(
                experiment_name=settings.mlflow_experiment_name,
                run_name=model_version,
                params={"algorithm": algo_name, "threshold": threshold, "split_id": splits.metadata["split_id"]},
                metrics={
                    "val_pr_auc": val_metrics["pr_auc"],
                    "val_roc_auc": val_metrics["roc_auc"],
                    "test_pr_auc": test_metrics["pr_auc"],
                    "test_recall": test_metrics["recall"],
                    "test_fpr": test_metrics["fpr"],
                    "p95_latency_ms": p95_latency_ms,
                },
                artifact_dir=artifact_dir,
                tracking_uri=settings.mlflow_tracking_uri,
            )

        entry = {
            "model_version": model_version,
            "algorithm": algo_name,
            "threshold": threshold,
            "fit_seconds": fit_seconds,
            "p95_latency_ms": p95_latency_ms,
            "val_pr_auc": val_metrics["pr_auc"],
            "val_roc_auc": val_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_recall": test_metrics["recall"],
            "test_fpr": test_metrics["fpr"],
            "test_f1": test_metrics["f1"],
            "test_brier": test_metrics["brier_score"],
            "test_expected_cost": test_metrics["expected_cost"],
            "mlflow_run_id": mlflow_run_id,
            "metrics": meta["metrics"],
            "artifact_uri": str(artifact_dir.resolve()),
        }
        experiments.append(entry)

        # Model selection strictly on validation PR-AUC (never test set!)
        if best_entry is None or entry["val_pr_auc"] > best_entry["val_pr_auc"]:
            best_entry = entry

    assert best_entry is not None
    # Save reference window sample for drift monitoring
    ref_sample = splits.train.sample(n=min(1000, len(splits.train)), random_state=seed).copy()
    ref_X = preprocessor.transform(ref_sample[ALL_MODEL_FEATURES])
    best_bundle = reg.load_bundle(best_entry["model_version"])
    ref_sample["prediction_probability"] = best_bundle["model"].predict_proba(ref_X)[:, 1]
    ref_sample.to_csv(out_reports / "reference_window.csv", index=False)

    # Save untouched test slice for shadow/delayed-label demonstrations
    test_sample = splits.test.copy()
    test_X = preprocessor.transform(test_sample[ALL_MODEL_FEATURES])
    test_sample["prediction_probability"] = best_bundle["model"].predict_proba(test_X)[:, 1]
    test_sample.to_csv(out_reports / "test_eval_snapshot.csv", index=False)

    if promote_best:
        # Promote baseline first if no previous version, then best so rollback target exists
        if len(experiments) > 1 and reg.get_active_pointer().get("active_version") is None:
            reg.promote_version(experiments[0]["model_version"], actor="training_pipeline")
        reg.promote_version(best_entry["model_version"], actor="training_pipeline")

    report = {
        "dataset_source": manifest["dataset_source"],
        "dataset_note": manifest["note"],
        "dataset_checksum": manifest["checksum"],
        "split_metadata": splits.metadata,
        "best_model_version": best_entry["model_version"],
        "best_algorithm": best_entry["algorithm"],
        "experiments": experiments,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_reports / "training_evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
