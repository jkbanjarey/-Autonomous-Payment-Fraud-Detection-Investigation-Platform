"""Train, calibrate, evaluate, and register fraud models reproducibly."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.models import ModelVersion
from database.session import init_db, session_scope
from ml.training.trainer import run_training_pipeline


def main() -> None:
    init_db()
    report = run_training_pipeline(promote_best=True)

    # Mirror registered models into PostgreSQL/SQLite model_versions table
    with session_scope() as session:
        for exp in report["experiments"]:
            existing = (
                session.query(ModelVersion)
                .filter(ModelVersion.model_version == exp["model_version"])
                .first()
            )
            is_best = exp["model_version"] == report["best_model_version"]
            if existing:
                existing.stage = "CHAMPION" if is_best else "CANDIDATE"
                existing.is_active = is_best
                existing.metrics = exp["metrics"]
            else:
                session.add(
                    ModelVersion(
                        model_version=exp["model_version"],
                        algorithm=exp["algorithm"],
                        stage="CHAMPION" if is_best else "CANDIDATE",
                        dataset_source=report["dataset_source"],
                        split_id=report["split_metadata"]["split_id"],
                        threshold=exp["threshold"],
                        metrics=exp["metrics"],
                        artifact_uri=exp["artifact_uri"],
                        is_active=is_best,
                    )
                )

    print(json.dumps({
        "dataset_source": report["dataset_source"],
        "best_model_version": report["best_model_version"],
        "split_id": report["split_metadata"]["split_id"],
        "experiments": [
            {
                "version": e["model_version"],
                "val_pr_auc": e["val_pr_auc"],
                "test_pr_auc": e["test_pr_auc"],
                "test_roc_auc": e["test_roc_auc"],
                "test_recall": e["test_recall"],
                "test_fpr": e["test_fpr"],
                "threshold": e["threshold"],
                "p95_latency_ms": e["p95_latency_ms"],
            }
            for e in report["experiments"]
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
