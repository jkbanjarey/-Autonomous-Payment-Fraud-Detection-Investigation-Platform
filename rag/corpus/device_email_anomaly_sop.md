# Device, Proxy, and Email Anomaly Review Guideline

Document ID: POL-DEV-005
Version: 1.0
Effective Date: 2026-01-15
Classification: Synthetic Portfolio Policy

## 1. High-Risk Device Indicators
Device signals such as `Linux-Headless`, `Unknown-Proxy`, or missing device metadata on high-value digital orders (`ProductCD` in `C` or `S`) indicate elevated automation or obfuscation risk. Privacy-oriented or anonymous email domains (`anonymous.org`, `proton.me`) are weak signals on their own and must never trigger a decline recommendation without corroborating evidence.

## 2. Geographic Distance Anomalies
Values of `dist1` significantly exceeding 45 units indicate unusual spatial separation between transaction origin indicators and billing metadata. Analysts should weigh distance anomalies alongside transaction amount z-score and account velocity.

## 3. Responsible AI and Fairness Note
Device and email attributes may reflect legitimate privacy-conscious users or underserved geographies. Reviewers must avoid treating single demographic-adjacent or privacy attributes as conclusive proof of fraud.
