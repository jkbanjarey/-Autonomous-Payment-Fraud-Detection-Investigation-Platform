"""Synthetic IEEE-CIS-schema dataset generator (clearly labeled simulation only)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_ieee_cis_data(
    n_rows: int = 12000,
    fraud_rate: float = 0.038,
    random_state: int = 42,
    start_dt: float = 86400.0,
    span_seconds: float = 86400.0 * 90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate chronologically ordered synthetic transaction & identity tables.

    Schema mirrors key IEEE-CIS fields so the exact same validation, join,
    point-in-time feature, and training pipeline runs with or without Kaggle CSVs.
    """
    rng = np.random.default_rng(random_state)

    # Generate sorted timestamps over a 90-day window
    dts = np.sort(rng.uniform(start_dt, start_dt + span_seconds, size=n_rows))

    n_cards = max(250, n_rows // 18)
    card_ids = rng.integers(1000, 1000 + n_cards, size=n_rows)
    tx_ids = np.arange(2987000, 2987000 + n_rows, dtype=np.int64)

    products = rng.choice(["W", "C", "H", "R", "S"], size=n_rows, p=[0.62, 0.14, 0.10, 0.09, 0.05])
    card4 = rng.choice(["visa", "mastercard", "american express", "discover"], size=n_rows, p=[0.61, 0.30, 0.05, 0.04])
    card6 = rng.choice(["debit", "credit"], size=n_rows, p=[0.68, 0.32])
    email_domains = rng.choice(
        ["gmail.com", "yahoo.com", "outlook.com", "icloud.com", "proton.me", "anonymous.org", "missing"],
        size=n_rows,
        p=[0.42, 0.18, 0.16, 0.10, 0.05, 0.03, 0.06],
    )
    addr1 = rng.choice([123, 204, 264, 299, 315, 330, 441, 494], size=n_rows)
    dist1 = np.abs(rng.lognormal(mean=2.3, sigma=1.1, size=n_rows))
    dist1_missing_mask = rng.random(n_rows) < 0.12
    dist1 = np.where(dist1_missing_mask, np.nan, np.round(dist1, 2))

    # Card-specific baseline spend levels
    card_baseline = rng.lognormal(mean=4.2, sigma=0.65, size=n_cards)
    card_idx = card_ids - 1000
    base_amt = card_baseline[card_idx]
    amounts = np.round(np.clip(rng.lognormal(mean=np.log(base_amt), sigma=0.65), 1.5, 18000.0), 2)

    # Inject realistic fraud bursts for a subset of cards
    fraud_card_set = set(rng.choice(np.arange(1000, 1000 + n_cards), size=max(15, n_cards // 12), replace=False))
    is_fraud_card = np.isin(card_ids, list(fraud_card_set))

    # Compute local prior-event density indicator purely for generating realistic labels
    # (the ML pipeline NEVER sees this latent helper — it computes point-in-time features independently)
    hours = ((dts / 3600.0) % 24.0)
    is_night = (hours >= 1.0) & (hours <= 5.5)
    amt_ratio = amounts / np.maximum(base_amt, 1.0)

    # Inject synthetic high-velocity bursts so velocity features carry realistic signal
    burst_idx = rng.choice(n_rows - 1, size=max(40, int(n_rows * 0.02)), replace=False)
    for idx in burst_idx:
        if idx + 1 < n_rows:
            dts[idx + 1] = dts[idx] + rng.uniform(8.0, 90.0)
            card_ids[idx + 1] = card_ids[idx]
            amounts[idx + 1] = np.round(amounts[idx] * rng.uniform(1.15, 2.2), 2)
    order = np.argsort(dts, kind="mergesort")
    dts = dts[order]
    card_ids = card_ids[order]
    amounts = amounts[order]
    products = products[order]
    card4 = card4[order]
    card6 = card6[order]
    email_domains = email_domains[order]
    addr1 = addr1[order]
    dist1 = dist1[order]
    is_fraud_card = np.isin(card_ids, list(fraud_card_set))
    hours = (dts / 3600.0) % 24.0
    is_night = (hours >= 1.0) & (hours <= 5.5)
    card_idx = card_ids - 1000
    amt_ratio = amounts / np.maximum(card_baseline[card_idx], 1.0)

    # Simple time gap to previous event for same card
    last_seen: dict[int, float] = {}
    gap_sec = np.full(n_rows, 86400.0)
    for i in range(n_rows):
        cid = int(card_ids[i])
        if cid in last_seen:
            gap_sec[i] = max(0.0, dts[i] - last_seen[cid])
        last_seen[cid] = float(dts[i])

    # Latent device attributes (correlated with fraud)
    has_identity = rng.random(n_rows) < 0.38
    device_type = rng.choice(["desktop", "mobile"], size=n_rows, p=[0.54, 0.46])
    device_info = rng.choice(
        ["Windows", "MacOS", "iOS Device", "Android", "Linux-Headless", "Unknown-Proxy"],
        size=n_rows,
        p=[0.38, 0.24, 0.18, 0.14, 0.04, 0.02],
    )

    # Logit risk score for probabilistic labels (stronger contrast so models learn real patterns)
    base_logit = (
        1.85 * (amt_ratio > 2.2).astype(float)
        + 1.35 * (amounts > 750.0).astype(float)
        + 2.15 * (gap_sec < 180.0).astype(float)
        + 0.95 * (gap_sec < 900.0).astype(float)
        + 0.85 * is_night.astype(float)
        + 1.15 * np.isin(products, ["C", "S"]).astype(float)
        + 1.25 * np.isin(email_domains, ["anonymous.org", "proton.me"]).astype(float)
        + 1.75 * np.isin(device_info, ["Linux-Headless", "Unknown-Proxy"]).astype(float)
        + 1.10 * is_fraud_card.astype(float)
        + 0.85 * (np.nan_to_num(dist1, nan=50.0) > 45.0).astype(float)
        + rng.normal(0.0, 0.35, size=n_rows)
    )
    # Solve intercept shift via bisection so mean probability matches target fraud_rate
    lo, hi = -15.0, 5.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        p_mean = float((1.0 / (1.0 + np.exp(-(base_logit + mid)))).mean())
        if p_mean > fraud_rate:
            hi = mid
        else:
            lo = mid
    prob_adj = 1.0 / (1.0 + np.exp(-(base_logit + 0.5 * (lo + hi))))
    is_fraud = (rng.random(n_rows) < prob_adj).astype(np.int64)

    tx_df = pd.DataFrame(
        {
            "TransactionID": tx_ids,
            "isFraud": is_fraud,
            "TransactionDT": np.round(dts, 2),
            "TransactionAmt": amounts,
            "ProductCD": products,
            "card1": card_ids.astype(np.int64),
            "card4": card4,
            "card6": card6,
            "addr1": addr1.astype(float),
            "dist1": dist1,
            "P_emaildomain": np.where(email_domains == "missing", np.nan, email_domains),
        }
    )

    id_mask = has_identity | (is_fraud == 1) & (rng.random(n_rows) < 0.65)
    id_df = pd.DataFrame(
        {
            "TransactionID": tx_ids[id_mask],
            "DeviceType": device_type[id_mask],
            "DeviceInfo": device_info[id_mask],
        }
    )
    return tx_df, id_df
