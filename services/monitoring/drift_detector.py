"""PSI, categorical PSI, KS test with Benjamini-Hochberg correction, and 4 drift scenarios (R1-R4)."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from sentinelpay_core.config import get_settings, load_yaml_config
from sentinelpay_core.metrics import DRIFT_ALERTS_TOTAL


def calculate_numeric_psi(
    reference: np.ndarray,
    current: np.ndarray,
    num_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        # Low-cardinality numeric feature (e.g. small counts): fall back to fixed value bins
        min_v = float(min(ref.min(), cur.min()))
        max_v = float(max(ref.max(), cur.max()))
        if max_v <= min_v:
            return 0.0
        edges = np.linspace(min_v, max_v, min(num_bins, 6) + 1)

    edges = edges.copy()
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, 1.0)
    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return round(float(max(0.0, psi)), 5)


def calculate_categorical_psi(
    reference: pd.Series,
    current: pd.Series,
    eps: float = 1e-4,
) -> float:
    ref_s = reference.fillna("missing").astype(str)
    cur_s = current.fillna("missing").astype(str)
    if len(ref_s) == 0 or len(cur_s) == 0:
        return 0.0
    categories = sorted(set(ref_s.unique()).union(set(cur_s.unique())))
    ref_dist = ref_s.value_counts(normalize=True)
    cur_dist = cur_s.value_counts(normalize=True)
    psi = 0.0
    for cat in categories:
        r = max(float(ref_dist.get(cat, 0.0)), eps)
        c = max(float(cur_dist.get(cat, 0.0)), eps)
        psi += (c - r) * np.log(c / r)
    return round(float(max(0.0, psi)), 5)


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx = int(order[rank_idx])
        rank = rank_idx + 1
        val = min(prev, p_values[orig_idx] * m / rank)
        adjusted[orig_idx] = min(1.0, max(0.0, val))
        prev = adjusted[orig_idx]
    return [round(float(x), 6) for x in adjusted]


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    *,
    scenario: str = "live",
    window_label: str = "current_window",
) -> dict[str, Any]:
    cfg = load_yaml_config(get_settings().monitoring_config_path).get("monitoring", {})
    min_sample = int(cfg.get("min_sample_size", 100))
    psi_warn = float(cfg.get("psi", {}).get("warning_threshold", 0.10))
    psi_crit = float(cfg.get("psi", {}).get("critical_threshold", 0.20))
    num_bins = int(cfg.get("psi", {}).get("num_bins", 10))
    ks_min_stat = float(cfg.get("ks", {}).get("min_statistic", 0.08))
    ks_warn_p = float(cfg.get("ks", {}).get("warning_p_value", 0.05))
    ks_crit_p = float(cfg.get("ks", {}).get("critical_p_value", 0.01))

    sample_size = int(min(len(reference_df), len(current_df)))
    if sample_size < min_sample:
        return {
            "scenario": scenario,
            "window_label": window_label,
            "status": "INSUFFICIENT_DATA",
            "sample_size": sample_size,
            "min_sample_size": min_sample,
            "events": [],
            "note": (
                f"Sample size {sample_size} is below minimum {min_sample}; "
                "suppressing noisy drift alerts."
            ),
        }

    num_feats = [f for f in cfg.get("monitored_numeric_features", []) if f in reference_df.columns and f in current_df.columns]
    cat_feats = [f for f in cfg.get("monitored_categorical_features", []) if f in reference_df.columns and f in current_df.columns]

    events: list[dict[str, Any]] = []
    ks_raw: list[tuple[dict[str, Any], float]] = []

    for feat in num_feats:
        ref_vals = reference_df[feat].dropna().to_numpy(dtype=float)
        cur_vals = current_df[feat].dropna().to_numpy(dtype=float)
        if len(ref_vals) < 10 or len(cur_vals) < 10:
            continue
        psi = calculate_numeric_psi(ref_vals, cur_vals, num_bins=num_bins)
        severity = "CRITICAL" if psi >= psi_crit else ("WARNING" if psi >= psi_warn else "OK")
        events.append(
            {
                "event_id": f"drf-{uuid.uuid4().hex[:10]}",
                "scenario": scenario,
                "feature": feat,
                "metric_name": "PSI",
                "statistic": psi,
                "p_value": None,
                "adjusted_p_value": None,
                "threshold": psi_warn,
                "severity": severity,
                "window_label": window_label,
                "sample_size": int(len(cur_vals)),
                "details": {
                    "ref_mean": round(float(np.mean(ref_vals)), 4),
                    "cur_mean": round(float(np.mean(cur_vals)), 4),
                    "ref_std": round(float(np.std(ref_vals)), 4),
                    "cur_std": round(float(np.std(cur_vals)), 4),
                },
            }
        )
        ks_res = stats.ks_2samp(ref_vals, cur_vals)
        ks_raw.append(
            (
                {
                    "event_id": f"drf-{uuid.uuid4().hex[:10]}",
                    "scenario": scenario,
                    "feature": feat,
                    "metric_name": "KS",
                    "statistic": round(float(ks_res.statistic), 5),
                    "p_value": round(float(ks_res.pvalue), 6),
                    "threshold": ks_warn_p,
                    "window_label": window_label,
                    "sample_size": int(len(cur_vals)),
                    "details": {"min_statistic_guard": ks_min_stat},
                },
                float(ks_res.pvalue),
            )
        )

    # Multiple-comparison adjustment (Benjamini-Hochberg)
    if ks_raw:
        adj_ps = benjamini_hochberg([p for _, p in ks_raw])
        for (ev, _raw_p), adj_p in zip(ks_raw, adj_ps, strict=False):
            ev["adjusted_p_value"] = adj_p
            if adj_p < ks_crit_p and ev["statistic"] >= ks_min_stat:
                ev["severity"] = "CRITICAL"
            elif adj_p < ks_warn_p and ev["statistic"] >= ks_min_stat:
                ev["severity"] = "WARNING"
            else:
                ev["severity"] = "OK"
            events.append(ev)

    for feat in cat_feats:
        psi = calculate_categorical_psi(reference_df[feat], current_df[feat])
        severity = "CRITICAL" if psi >= psi_crit else ("WARNING" if psi >= psi_warn else "OK")
        events.append(
            {
                "event_id": f"drf-{uuid.uuid4().hex[:10]}",
                "scenario": scenario,
                "feature": feat,
                "metric_name": "CAT_PSI",
                "statistic": psi,
                "p_value": None,
                "adjusted_p_value": None,
                "threshold": psi_warn,
                "severity": severity,
                "window_label": window_label,
                "sample_size": int(len(current_df)),
                "details": {
                    "ref_top": str(reference_df[feat].mode().iloc[0]) if len(reference_df[feat].dropna()) else "missing",
                    "cur_top": str(current_df[feat].mode().iloc[0]) if len(current_df[feat].dropna()) else "missing",
                },
            }
        )

    warnings = [e for e in events if e["severity"] == "WARNING"]
    criticals = [e for e in events if e["severity"] == "CRITICAL"]
    for e in warnings + criticals:
        DRIFT_ALERTS_TOTAL.labels(severity=e["severity"], feature=e["feature"]).inc()

    overall = "CRITICAL" if criticals else ("WARNING" if warnings else "OK")
    return {
        "scenario": scenario,
        "window_label": window_label,
        "status": overall,
        "sample_size": int(len(current_df)),
        "min_sample_size": min_sample,
        "warning_count": len(warnings),
        "critical_count": len(criticals),
        "events": events,
        "note": (
            "Distribution drift is a monitoring signal, NOT standalone proof of model performance loss. "
            "Verify delayed-label metrics before promoting a retrained model."
        ),
    }


def simulate_drift_scenario(reference_df: pd.DataFrame, scenario: str, seed: int = 42) -> pd.DataFrame:
    """Create the four planned drift scenarios (R1 baseline, R2 amount, R3 velocity, R4 fraud pattern)."""
    rng = np.random.default_rng(seed)
    df = reference_df.copy().reset_index(drop=True)

    if scenario == "R1":
        # Stable baseline cycle
        noise = rng.normal(1.0, 0.03, size=len(df))
        df["TransactionAmt"] = np.round(np.maximum(1.0, df["TransactionAmt"] * noise), 2)
    elif scenario == "R2":
        # Amount distribution shift
        mult = rng.uniform(2.2, 3.8, size=len(df))
        df["TransactionAmt"] = np.round(df["TransactionAmt"] * mult + 180.0, 2)
        if "amt_zscore_vs_history" in df.columns:
            df["amt_zscore_vs_history"] = df["amt_zscore_vs_history"] + rng.normal(1.6, 0.4, size=len(df))
        if "prediction_probability" in df.columns:
            df["prediction_probability"] = np.clip(df["prediction_probability"] + 0.14, 0.0, 1.0)
    elif scenario == "R3":
        # Velocity & device behavior shift
        for col in ("tx_count_5m", "tx_count_1h", "tx_count_24h"):
            if col in df.columns:
                bump = rng.integers(2, 7, size=len(df)) if col == "tx_count_5m" else rng.integers(4, 15, size=len(df))
                df[col] = df[col] + bump
        if "tx_amt_sum_1h" in df.columns:
            df["tx_amt_sum_1h"] = df["tx_amt_sum_1h"] + rng.uniform(350.0, 1400.0, size=len(df))
        if "DeviceType" in df.columns:
            df["DeviceType"] = rng.choice(["mobile", "desktop"], size=len(df), p=[0.84, 0.16])
    elif scenario == "R4":
        # Fraud-pattern / product-channel shift
        if "ProductCD" in df.columns:
            df["ProductCD"] = rng.choice(["C", "S", "W", "H", "R"], size=len(df), p=[0.42, 0.28, 0.18, 0.07, 0.05])
        if "card4" in df.columns:
            df["card4"] = rng.choice(["discover", "american express", "mastercard", "visa"], size=len(df), p=[0.30, 0.25, 0.25, 0.20])
        if "dist1" in df.columns:
            df["dist1"] = np.abs(df["dist1"].fillna(20.0) * 2.5 + rng.normal(25.0, 8.0, size=len(df)))
        if "prediction_probability" in df.columns:
            df["prediction_probability"] = np.clip(df["prediction_probability"] * 1.65 + 0.08, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown drift scenario '{scenario}'. Expected one of R1, R2, R3, R4.")

    return df
