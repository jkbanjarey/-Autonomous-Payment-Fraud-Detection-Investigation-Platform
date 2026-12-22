"""Local versioned model registry with atomic pointer switch, rollback, and optional MLflow sync."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from sentinelpay_core.config import get_settings


class ModelRegistry:
    def __init__(
        self,
        registry_dir: Path | None = None,
        active_pointer_path: Path | None = None,
    ) -> None:
        settings = get_settings()
        self.registry_dir = Path(registry_dir or settings.model_registry_dir)
        self.active_pointer_path = Path(active_pointer_path or settings.active_model_pointer)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.active_pointer_path.parent.mkdir(parents=True, exist_ok=True)

    def version_dir(self, model_version: str) -> Path:
        return self.registry_dir / model_version

    def save_bundle(
        self,
        *,
        model_version: str,
        model: Any,
        preprocessor: Any,
        feature_names: list[str],
        baseline_vector: np.ndarray,
        metadata: dict[str, Any],
    ) -> Path:
        target = self.version_dir(model_version)
        target.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, target / "model.joblib")
        joblib.dump(preprocessor, target / "preprocessor.joblib")
        np.save(target / "baseline_vector.npy", np.asarray(baseline_vector, dtype=float))
        manifest = {
            **metadata,
            "model_version": model_version,
            "feature_names": feature_names,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "artifact_uri": str(target.resolve()),
        }
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return target

    def load_bundle(self, model_version: str) -> dict[str, Any]:
        target = self.version_dir(model_version)
        if not target.exists():
            raise FileNotFoundError(f"Model version not found in registry: {model_version}")
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        return {
            "model_version": model_version,
            "model": joblib.load(target / "model.joblib"),
            "preprocessor": joblib.load(target / "preprocessor.joblib"),
            "baseline_vector": np.load(target / "baseline_vector.npy"),
            "feature_names": manifest["feature_names"],
            "manifest": manifest,
        }

    def list_versions(self) -> list[dict[str, Any]]:
        versions: list[dict[str, Any]] = []
        active = self.get_active_pointer()
        active_ver = active.get("active_version")
        challenger_ver = active.get("challenger_version")
        for manifest_path in sorted(self.registry_dir.glob("*/manifest.json")):
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            ver = data["model_version"]
            data["is_active"] = ver == active_ver
            data["is_challenger"] = ver == challenger_ver
            versions.append(data)
        return versions

    def get_active_pointer(self) -> dict[str, Any]:
        if not self.active_pointer_path.exists():
            return {"active_version": None, "previous_version": None, "challenger_version": None}
        return json.loads(self.active_pointer_path.read_text(encoding="utf-8"))

    def _write_pointer_atomic(self, payload: dict[str, Any]) -> None:
        tmp = self.active_pointer_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.active_pointer_path)

    def promote_version(self, model_version: str, actor: str = "system") -> dict[str, Any]:
        if not self.version_dir(model_version).exists():
            raise FileNotFoundError(f"Cannot promote missing model version: {model_version}")
        current = self.get_active_pointer()
        prev = current.get("active_version")
        updated = {
            "active_version": model_version,
            "previous_version": prev if prev != model_version else current.get("previous_version"),
            "challenger_version": None if current.get("challenger_version") == model_version else current.get("challenger_version"),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "updated_by": actor,
        }
        self._write_pointer_atomic(updated)
        return updated

    def set_challenger(self, model_version: str | None) -> dict[str, Any]:
        if model_version is not None and not self.version_dir(model_version).exists():
            raise FileNotFoundError(f"Cannot set missing challenger version: {model_version}")
        current = self.get_active_pointer()
        current["challenger_version"] = model_version
        current["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._write_pointer_atomic(current)
        return current

    def rollback(self, target_version: str | None = None, actor: str = "system") -> dict[str, Any]:
        current = self.get_active_pointer()
        target = target_version or current.get("previous_version")
        if not target:
            raise ValueError("No previous model version available for rollback")
        if not self.version_dir(target).exists():
            raise FileNotFoundError(f"Rollback target version missing: {target}")
        updated = {
            "active_version": target,
            "previous_version": current.get("active_version"),
            "challenger_version": current.get("challenger_version"),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "updated_by": actor,
            "rolled_back_from": current.get("active_version"),
        }
        self._write_pointer_atomic(updated)
        return updated

    def delete_version(self, model_version: str) -> None:
        target = self.version_dir(model_version)
        if target.exists():
            shutil.rmtree(target)


def try_log_to_mlflow(
    *,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    artifact_dir: Path,
    tracking_uri: str,
) -> str | None:
    """Log training run to MLflow when explicitly enabled and installed."""
    try:
        import mlflow  # type: ignore

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v) for k, v in params.items()})
            flat_metrics = {
                k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))
            }
            mlflow.log_metrics(flat_metrics)
            mlflow.log_artifacts(str(artifact_dir))
            return run.info.run_id
    except Exception:
        return None
