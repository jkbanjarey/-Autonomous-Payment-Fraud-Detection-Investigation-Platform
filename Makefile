.PHONY: install dev-install init-db train eval-rag drift seed demo api dashboard test lint typecheck docker-up docker-down clean

install:
	python -m pip install -e ".[ml,agents,infra,dashboard,dev]"

init-db:
	python scripts/init_db.py

train:
	python scripts/train_and_register.py

eval-rag:
	python scripts/evaluate_rag.py

drift:
	python scripts/run_drift_simulation.py

seed:
	python scripts/seed_demo.py

api:
	uvicorn services.api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	streamlit run apps/dashboard/app.py --server.port 8501

test:
	pytest tests/

lint:
	ruff check .

typecheck:
	mypy services ml rag pipelines database sentinelpay_core

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

clean:
	python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
