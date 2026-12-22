# Deployment Guide — SentinelPay

## Local Zero-Dependency Quickstart (Python 3.12)
```bash
python scripts/init_db.py
python scripts/train_and_register.py
python scripts/evaluate_rag.py
python scripts/run_drift_simulation.py
python scripts/seed_demo.py
uvicorn services.api.main:app --host 0.0.0.0 --port 8000
# In a second terminal:
streamlit run apps/dashboard/app.py --server.port 8501
```

## Full Docker Compose Stack (PostgreSQL+pgvector, Redis, Kafka, MLflow, Prometheus, Grafana)
```bash
cp .env.example .env
docker compose up --build -d
```

## Optional Real IEEE-CIS Dataset
Place `train_transaction.csv` and `train_identity.csv` in `data/raw/ieee-cis/` (gitignored), then re-run `python scripts/train_and_register.py`. The pipeline automatically detects and validates the real dataset.

## AWS Portfolio Deployment Reference
Recommended modest architecture (shut down when idle):
- **ECS Fargate:** API + Dashboard containers
- **RDS PostgreSQL (`pgvector`):** Persistent store & vector embeddings
- **ElastiCache Redis:** Online point-in-time feature cache
- **S3:** Raw datasets, MLflow artifacts, evaluation snapshots
- **Secrets Manager + IAM:** JWT keys and DB credentials
- **CloudWatch:** Structured JSON logs and alarms
