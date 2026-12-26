FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BAD_DEBT_MODEL_PATH=/models/catboost_v3.joblib \
    BAD_DEBT_FEATURE_VERSION=v3

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data/versions/v3/schema.json ./data/versions/v3/schema.json
COPY deployment/constraints.txt ./deployment/constraints.txt
RUN python -m pip install --no-cache-dir -c deployment/constraints.txt '.[serving]'

EXPOSE 8000
CMD ["sh", "-c", "uvicorn bad_debt_prediction.web_app:app --host 0.0.0.0 --port ${PORT:-8000}"]
