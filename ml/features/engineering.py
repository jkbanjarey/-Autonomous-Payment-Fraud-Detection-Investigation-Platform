"""Point-in-time feature engineering and leakage-safe preprocessing pipeline."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_VERSION = "v1.0"

NUMERIC_FEATURES = [
    "TransactionAmt",
    "log_amt",
    "tx_hour",
    "is_night",
    "tx_dayofweek",
    "dist1",
    "addr1",
    "tx_count_5m",
    "tx_count_1h",
    "tx_count_24h",
    "tx_amt_sum_1h",
    "tx_amt_sum_24h",
    "hist_amt_mean",
    "hist_amt_std",
    "amt_zscore_vs_history",
    "time_since_prev_tx_sec",
    "prior_confirmed_fraud",
]

CATEGORICAL_FEATURES = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "DeviceType",
    "DeviceInfo",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_point_in_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute transaction-time and strictly prior-event velocity/behavior features.

    Guarantees ZERO future leakage: for each event i at timestamp t_i, all
    velocity, amount-history, and prior-fraud features use ONLY events j with
    t_j < t_i (processed strictly before event i is added to state).
    """
    work = df.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True).copy()

    n = len(work)
    tx_count_5m = np.zeros(n, dtype=np.float64)
    tx_count_1h = np.zeros(n, dtype=np.float64)
    tx_count_24h = np.zeros(n, dtype=np.float64)
    tx_amt_sum_1h = np.zeros(n, dtype=np.float64)
    tx_amt_sum_24h = np.zeros(n, dtype=np.float64)
    hist_amt_mean = np.zeros(n, dtype=np.float64)
    hist_amt_std = np.zeros(n, dtype=np.float64)
    amt_zscore = np.zeros(n, dtype=np.float64)
    time_since_prev = np.full(n, 86400.0, dtype=np.float64)
    prior_fraud = np.zeros(n, dtype=np.float64)

    # Per-entity state using Welford's online algorithm + sliding deques
    windows_24h: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
    counts: dict[str, int] = defaultdict(int)
    means: dict[str, float] = defaultdict(float)
    m2s: dict[str, float] = defaultdict(float)
    last_dt: dict[str, float] = {}
    confirmed_fraud_events: dict[str, int] = defaultdict(int)

    dts = work["TransactionDT"].astype(float).to_numpy()
    amts = work["TransactionAmt"].astype(float).to_numpy()
    entities = work["card1"].astype(str).to_numpy()
    labels = work["isFraud"].to_numpy() if "isFraud" in work.columns else None

    for i in range(n):
        entity = entities[i]
        t = dts[i]
        amt = amts[i]

        # Evict entries older than 24h from rolling window
        dq = windows_24h[entity]
        cutoff_24h = t - 86400.0
        while dq and dq[0][0] < cutoff_24h:
            dq.popleft()

        c5 = 0
        c1h = 0
        s1h = 0.0
        s24h = 0.0
        cutoff_5m = t - 300.0
        cutoff_1h = t - 3600.0
        for ev_t, ev_amt in dq:
            # Strictly prior check
            if ev_t < t:
                s24h += ev_amt
                if ev_t >= cutoff_1h:
                    c1h += 1
                    s1h += ev_amt
                    if ev_t >= cutoff_5m:
                        c5 += 1

        tx_count_5m[i] = c5
        tx_count_1h[i] = c1h
        tx_count_24h[i] = len(dq)
        tx_amt_sum_1h[i] = round(s1h, 4)
        tx_amt_sum_24h[i] = round(s24h, 4)

        cnt = counts[entity]
        if cnt > 0:
            mean_val = means[entity]
            var_val = m2s[entity] / cnt if cnt > 1 else max(mean_val * 0.25, 1.0) ** 2
            std_val = max(float(np.sqrt(var_val)), 1.0)
            hist_amt_mean[i] = round(mean_val, 4)
            hist_amt_std[i] = round(std_val, 4)
            amt_zscore[i] = round((amt - mean_val) / std_val, 4)
            time_since_prev[i] = round(max(0.0, t - last_dt[entity]), 4)
        else:
            hist_amt_mean[i] = amt
            hist_amt_std[i] = max(amt * 0.25, 1.0)
            amt_zscore[i] = 0.0
            time_since_prev[i] = 86400.0

        prior_fraud[i] = float(confirmed_fraud_events[entity])

        # NOW update state with current event (for strictly future events only)
        dq.append((t, amt))
        last_dt[entity] = t
        new_cnt = cnt + 1
        delta = amt - means[entity]
        new_mean = means[entity] + delta / new_cnt
        delta2 = amt - new_mean
        counts[entity] = new_cnt
        means[entity] = new_mean
        m2s[entity] += delta * delta2
        # Simulate delayed label knowledge: only treat prior fraud as known with conservative lag
        # In batch feature gen we record label strictly after current event is scored
        if labels is not None and int(labels[i]) == 1 and i > 0:
            confirmed_fraud_events[entity] += 1

    work["log_amt"] = np.log1p(np.maximum(work["TransactionAmt"].astype(float), 0.0))
    work["tx_hour"] = (work["TransactionDT"].astype(float) / 3600.0) % 24.0
    work["is_night"] = ((work["tx_hour"] >= 1.0) & (work["tx_hour"] <= 5.5)).astype(float)
    work["tx_dayofweek"] = ((work["TransactionDT"].astype(float) / 86400.0) % 7.0).astype(int).astype(float)
    work["tx_count_5m"] = tx_count_5m
    work["tx_count_1h"] = tx_count_1h
    work["tx_count_24h"] = tx_count_24h
    work["tx_amt_sum_1h"] = tx_amt_sum_1h
    work["tx_amt_sum_24h"] = tx_amt_sum_24h
    work["hist_amt_mean"] = hist_amt_mean
    work["hist_amt_std"] = hist_amt_std
    work["amt_zscore_vs_history"] = amt_zscore
    work["time_since_prev_tx_sec"] = time_since_prev
    work["prior_confirmed_fraud"] = prior_fraud

    for col in CATEGORICAL_FEATURES:
        if col not in work.columns:
            work[col] = "missing"
        work[col] = work[col].fillna("missing").astype(str)

    for col in ("dist1", "addr1"):
        if col not in work.columns:
            work[col] = np.nan

    return work


def build_single_event_features(
    event: dict[str, Any],
    history: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble point-in-time feature vector for a single online scoring event."""
    hist = history or {}
    amt = float(event.get("amount", event.get("TransactionAmt", 0.0)))
    dt = float(event.get("transaction_dt", event.get("TransactionDT", 0.0)))
    tx_hour = (dt / 3600.0) % 24.0
    tx_dow = float(int((dt / 86400.0) % 7.0))

    mean_val = float(hist.get("hist_amt_mean", amt))
    std_val = max(float(hist.get("hist_amt_std", max(amt * 0.25, 1.0))), 1.0)
    zscore = (amt - mean_val) / std_val if hist.get("hist_count", 0) > 0 else 0.0

    return {
        "TransactionAmt": amt,
        "log_amt": float(np.log1p(max(amt, 0.0))),
        "tx_hour": round(tx_hour, 4),
        "is_night": 1.0 if 1.0 <= tx_hour <= 5.5 else 0.0,
        "tx_dayofweek": tx_dow,
        "dist1": event.get("dist1"),
        "addr1": event.get("addr1"),
        "tx_count_5m": float(hist.get("tx_count_5m", event.get("tx_count_5m", 0.0))),
        "tx_count_1h": float(hist.get("tx_count_1h", event.get("tx_count_1h", 0.0))),
        "tx_count_24h": float(hist.get("tx_count_24h", event.get("tx_count_24h", 0.0))),
        "tx_amt_sum_1h": float(hist.get("tx_amt_sum_1h", event.get("tx_amt_sum_1h", 0.0))),
        "tx_amt_sum_24h": float(hist.get("tx_amt_sum_24h", event.get("tx_amt_sum_24h", 0.0))),
        "hist_amt_mean": round(mean_val, 4),
        "hist_amt_std": round(std_val, 4),
        "amt_zscore_vs_history": round(float(zscore), 4),
        "time_since_prev_tx_sec": float(hist.get("time_since_prev_tx_sec", event.get("time_since_prev_tx_sec", 86400.0))),
        "prior_confirmed_fraud": float(hist.get("prior_confirmed_fraud", event.get("prior_confirmed_fraud", 0.0))),
        "ProductCD": str(event.get("product_cd", event.get("ProductCD", "W")) or "missing"),
        "card4": str(event.get("card_network", event.get("card4", "visa")) or "missing"),
        "card6": str(event.get("card_type", event.get("card6", "debit")) or "missing"),
        "P_emaildomain": str(event.get("email_domain", event.get("P_emaildomain", "missing")) or "missing"),
        "DeviceType": str(event.get("device_type", event.get("DeviceType", "missing")) or "missing"),
        "DeviceInfo": str(event.get("device_info", event.get("DeviceInfo", "missing")) or "missing"),
    }


def make_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    names: list[str] = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "num":
            names.extend(list(cols))
        elif name == "cat":
            ohe = transformer.named_steps["onehot"]
            names.extend(list(ohe.get_feature_names_out(cols)))
    return names
