FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    COFFEE_DB_PATH=/app/data/coffee.db \
    COFFEE_STORAGE_DIR=/app/storage \
    COFFEE_SAMPLES_DIR=/app/ml/artifacts/samples \
    COFFEE_BENCHMARK_REPORT_PATH=/app/ml/artifacts/benchmark_report.json \
    COFFEE_MODEL_BUNDLE_PATH=/app/ml/artifacts/model_bundle.joblib

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Pin ML runtime versions to ml/artifacts/model_contract.json so joblib
# deserialization matches the training environment without version skew.
RUN pip install --no-cache-dir \
    "fastapi>=0.110.0,<1.0" \
    "uvicorn[standard]>=0.29.0,<1.0" \
    "pydantic-settings>=2.6.0,<3.0" \
    "python-multipart>=0.0.9,<1.0" \
    "numpy==2.4.6" \
    "scipy==1.17.1" \
    "scikit-learn==1.9.1" \
    "joblib==1.6.0" \
    "scikit-image>=0.25.0" \
    "opencv-python>=4.8.0" \
    "pandas>=2.0.0" \
    "pillow>=10.0.0"

COPY ml /app/ml
COPY backend /app/backend

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data /app/storage /app/ml/artifacts/samples \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

# Single Uvicorn worker keeps SQLite writes contention-free while FastAPI sync
# endpoints still run OpenCV inference across its threadpool.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*"]
