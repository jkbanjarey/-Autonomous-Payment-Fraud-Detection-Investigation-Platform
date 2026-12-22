"""Reproducible data loading, validation, joining, manifest, and temporal splitting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ml.data.synthetic_generator import generate_synthetic_ieee_cis_data

REQUIRED_TX_COLUMNS = {
    "TransactionID",
    "isFraud",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "card1",
}


@dataclass
class TemporalSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    metadata: dict[str, Any]


def dataframe_checksum(df: pd.DataFrame) -> str:
    sample = df.sort_values("TransactionID").reset_index(drop=True)
    hashed = pd.util.hash_pandas_object(sample, index=False).values.tobytes()
    return hashlib.sha256(hashed).hexdigest()


def validate_raw_tables(tx_df: pd.DataFrame, id_df: pd.DataFrame | None = None) -> dict[str, Any]:
    errors: list[str] = []
    missing_cols = sorted(REQUIRED_TX_COLUMNS - set(tx_df.columns))
    if missing_cols:
        errors.append(f"Missing required transaction columns: {missing_cols}")
    if tx_df.empty:
        errors.append("Transaction dataframe is empty")
    if not errors:
        if tx_df["TransactionID"].duplicated().any():
            errors.append("Duplicate TransactionID values found in transaction table")
        if (tx_df["TransactionAmt"] <= 0).any():
            errors.append("Non-positive TransactionAmt values found")
        if not set(tx_df["isFraud"].dropna().unique()).issubset({0, 1}):
            errors.append("isFraud contains values outside {0, 1}")
        if tx_df["isFraud"].isna().any():
            errors.append("isFraud contains missing values")
        if tx_df["TransactionDT"].isna().any():
            errors.append("TransactionDT contains missing values")
    if id_df is not None and not id_df.empty:
        if "TransactionID" not in id_df.columns:
            errors.append("Identity table missing TransactionID column")
        elif id_df["TransactionID"].duplicated().any():
            errors.append("Duplicate TransactionID values found in identity table")

    missing_rates = {
        col: round(float(tx_df[col].isna().mean()), 4)
        for col in tx_df.columns
    }
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "row_count": int(len(tx_df)),
        "identity_row_count": int(len(id_df)) if id_df is not None else 0,
        "fraud_rate": round(float(tx_df["isFraud"].mean()), 5) if "isFraud" in tx_df.columns and len(tx_df) else 0.0,
        "missing_rates": missing_rates,
    }


def join_transaction_identity(tx_df: pd.DataFrame, id_df: pd.DataFrame | None = None) -> pd.DataFrame:
    if id_df is None or id_df.empty:
        merged = tx_df.copy()
        for col in ("DeviceType", "DeviceInfo"):
            if col not in merged.columns:
                merged[col] = "missing"
        return merged

    before_rows = len(tx_df)
    merged = tx_df.merge(id_df, on="TransactionID", how="left", validate="one_to_one")
    if len(merged) != before_rows:
        raise ValueError(f"Join cardinality mismatch: before={before_rows}, after={len(merged)}")
    return merged


def temporal_split(
    df: pd.DataFrame,
    train_ratio: float = 0.55,
    val_ratio: float = 0.10,
    calibration_ratio: float = 0.05,
    test_ratio: float = 0.30,
) -> TemporalSplits:
    total = round(train_ratio + val_ratio + calibration_ratio + test_ratio, 6)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    ordered = df.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    cal_end = val_end + int(n * calibration_ratio)

    train_df = ordered.iloc[:train_end].copy().reset_index(drop=True)
    val_df = ordered.iloc[train_end:val_end].copy().reset_index(drop=True)
    cal_df = ordered.iloc[val_end:cal_end].copy().reset_index(drop=True)
    test_df = ordered.iloc[cal_end:].copy().reset_index(drop=True)

    # Strict temporal ordering verification
    if not (train_df["TransactionDT"].max() <= val_df["TransactionDT"].min()):
        raise AssertionError("Temporal leakage detected between train and validation splits")
    if not (val_df["TransactionDT"].max() <= cal_df["TransactionDT"].min()):
        raise AssertionError("Temporal leakage detected between validation and calibration splits")
    if not (cal_df["TransactionDT"].max() <= test_df["TransactionDT"].min()):
        raise AssertionError("Temporal leakage detected between calibration and test splits")

    split_id = hashlib.sha256(
        f"{n}:{train_end}:{val_end}:{cal_end}:{ordered['TransactionDT'].min()}:{ordered['TransactionDT'].max()}".encode()
    ).hexdigest()[:12]

    def _stats(part: pd.DataFrame) -> dict[str, Any]:
        return {
            "rows": int(len(part)),
            "fraud_count": int(part["isFraud"].sum()),
            "fraud_rate": round(float(part["isFraud"].mean()), 5) if len(part) else 0.0,
            "dt_min": float(part["TransactionDT"].min()) if len(part) else 0.0,
            "dt_max": float(part["TransactionDT"].max()) if len(part) else 0.0,
        }

    metadata = {
        "split_id": f"tsplit-{split_id}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "calibration": calibration_ratio,
            "test": test_ratio,
        },
        "partitions": {
            "train": _stats(train_df),
            "val": _stats(val_df),
            "calibration": _stats(cal_df),
            "test": _stats(test_df),
        },
    }
    return TemporalSplits(train=train_df, val=val_df, calibration=cal_df, test=test_df, metadata=metadata)


def load_or_generate_dataset(
    ieee_cis_dir: Path,
    synthetic_rows: int = 12000,
    synthetic_fraud_rate: float = 0.038,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    tx_path = Path(ieee_cis_dir) / "train_transaction.csv"
    id_path = Path(ieee_cis_dir) / "train_identity.csv"

    if tx_path.exists():
        tx_df = pd.read_csv(tx_path)
        id_df = pd.read_csv(id_path) if id_path.exists() else None
        dataset_source = "ieee_cis"
    else:
        tx_df, id_df = generate_synthetic_ieee_cis_data(
            n_rows=synthetic_rows,
            fraud_rate=synthetic_fraud_rate,
            random_state=random_state,
        )
        dataset_source = "synthetic_ieee_cis_sim"

    validation = validate_raw_tables(tx_df, id_df)
    if not validation["valid"]:
        raise ValueError(f"Dataset validation failed: {validation['errors']}")

    merged = join_transaction_identity(tx_df, id_df)
    manifest = {
        "dataset_source": dataset_source,
        "checksum": dataframe_checksum(tx_df),
        "validation": validation,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Real IEEE-CIS dataset loaded from local disk."
            if dataset_source == "ieee_cis"
            else "Simulated synthetic dataset mirroring IEEE-CIS schema (no Kaggle files found)."
        ),
    }
    return merged, manifest


def save_manifest(manifest: dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
