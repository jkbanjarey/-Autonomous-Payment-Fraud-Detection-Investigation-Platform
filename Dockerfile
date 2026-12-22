FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY sentinelpay_core ./sentinelpay_core
COPY database ./database
COPY ml ./ml
COPY rag ./rag
COPY services ./services
COPY pipelines ./pipelines
COPY apps ./apps
COPY configs ./configs
COPY scripts ./scripts

RUN pip install --upgrade pip && pip install -e ".[ml,agents,infra,dashboard]"

EXPOSE 8000 8501

CMD ["uvicorn", "services.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
