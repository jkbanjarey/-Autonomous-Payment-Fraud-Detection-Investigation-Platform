# Data Dictionary & Leakage Controls — SentinelPay

## Raw / Schema Fields
| Field | Type | Availability | Leakage Note |
| --- | --- | --- | --- |
| `TransactionID` | int/str | Key only | Excluded from model features |
| `isFraud` | int (0/1) | Target label | Never included in feature matrix |
| `TransactionDT` | float | Decision time | Used for ordering & cyclical time derivations |
| `TransactionAmt` | float | Decision time | Positive amount in USD |
| `ProductCD` | str | Decision time | Categorical (`W`, `C`, `H`, `R`, `S`) |
| `card1` | int/str | Entity key | Used strictly for prior-history grouping, excluded as raw feature |
| `card4`, `card6` | str | Decision time | Network & card type |
| `addr1`, `dist1` | float | Decision time | Imputed strictly using training-set median |
| `P_emaildomain` | str | Decision time | Missing values filled as `"missing"` |
| `DeviceType`, `DeviceInfo` | str | Decision time | Joined 1:1 from identity table |

## Engineered Point-in-Time Features (`v1.0`)
| Feature | Leakage Control |
| --- | --- |
| `log_amt`, `tx_hour`, `is_night`, `tx_dayofweek` | Derived solely from current transaction |
| `tx_count_5m`, `tx_count_1h`, `tx_count_24h` | Strictly prior events (`t_prev < t_curr`) |
| `tx_amt_sum_1h`, `tx_amt_sum_24h` | Strictly prior events (`t_prev < t_curr`) |
| `hist_amt_mean`, `hist_amt_std`, `amt_zscore_vs_history` | Welford online stats over strictly prior events |
| `time_since_prev_tx_sec` | Gap from immediately prior event for same entity |
| `prior_confirmed_fraud` | Counts only fraud labels strictly earlier than current event |
