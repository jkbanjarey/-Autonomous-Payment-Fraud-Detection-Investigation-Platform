# Model Card — SentinelPay Fraud Risk Models

> **Important Disclosure:** Metrics below were measured on the **synthetic IEEE-CIS-schema simulation dataset** (`synthetic_ieee_cis_sim`, 12,000 chronologically ordered rows, ~3.8% fraud rate). They are **not** real IEEE-CIS Kaggle competition metrics or production benchmarks. Place real `train_transaction.csv` and `train_identity.csv` in `data/raw/ieee-cis/` and re-run `python scripts/train_and_register.py` to evaluate on real data.

## Evaluation Setup
- **Split ID:** `tsplit-b51d67279386`
- **Temporal Split:** 55% Train / 10% Validation / 5% Calibration / 30% Untouched Final Test
- **Selection Criterion:** Validation PR-AUC (final test set untouched during selection & threshold tuning)
- **Cost Assumptions (configurable):** FP = $12.00, FN = $180.00 (Bayes-optimal threshold ≈ `0.0625`)
- **Feature Version:** `v1.0` (strictly point-in-time velocity, Welford amount history, device/product/email attributes)
- **Evaluation Date:** 2026-12-21
- **Explainability:** SHAP when installed; exact linear log-odds attribution / baseline occlusion fallback otherwise.

## Measured Results (Temporal Test Set — Local Environment)
| Model Version | Algorithm | Threshold | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test Recall | Test FPR | Local p95 Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1.0-logistic_regression` *(champion)* | Logistic Regression (Platt calibrated) | `0.06` | `0.3168` | `0.2836` | `0.8388` | `0.6043` | `0.1346` | `1.854 ms` |
| `v1.0-hist_gradient_boosting` *(challenger)* | HistGradientBoostingClassifier (Platt calibrated) | `0.06` | `0.2247` | `0.1731` | `0.7587` | `0.5036` | `0.1306` | `43.246 ms` |

## Note on Installed Optional Libraries
In the current local Python 3.12 environment, `xgboost`, `lightgbm`, `shap`, and `mlflow` are optional extras (`pip install -e ".[ml]"`). When installed, the exact same training pipeline automatically runs XGBoost/LightGBM, SHAP `TreeExplainer`, and MLflow tracking.

## Intended Use & Limitations
- Intended exclusively for portfolio simulation and analyst-assistance demonstrations.
- **Not** intended for real payment authorization, credit decisions, or autonomous account actions.
- High false-positive rates at cost-sensitive thresholds reflect the 15:1 FN:FP cost ratio; tune `configs/model.yaml` and `configs/risk_policy.yaml` for specific business tolerances.
