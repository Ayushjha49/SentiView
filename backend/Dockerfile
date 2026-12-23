# SentiView backend: FastAPI + onnxruntime, code only.
# Build from the repo root (the context is an allowlist, see /.dockerignore):
#   docker build -f backend/Dockerfile --platform linux/amd64 -t sentiview-backend .
# No .env, data or model files are in the image. Settings come from the environment;
# model files are downloaded at startup from MODEL_BASE_URL (backend/src/model_store.py)
# into /app/models/stage4, unless a volume already holds them there.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000

WORKDIR /app

# Serving dependencies only: no TensorFlow, Keras, XGBoost, scikit-learn or SciPy.
COPY requirements/serve.txt /tmp/serve.txt
RUN pip install -r /tmp/serve.txt && rm /tmp/serve.txt

# A non-root user. The code stays owned by root (read-only for the server); only the
# folders written at run time belong to the app user.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app \
    && mkdir -p /app/models/stage4 /app/logs /app/backend/saved_ml_models /app/backend/saved_dl_models \
    && chown -R app:app /app/models /app/logs /app/backend/saved_ml_models /app/backend/saved_dl_models

COPY backend/ /app/backend/

USER app
WORKDIR /app/backend
EXPOSE 8000

# One worker: jobs, live progress and the public limits live in this process's memory.
# PORT can be changed at run time (shell form so ${PORT} is read then; exec keeps
# uvicorn as PID 1 so it gets the stop signal).
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --no-server-header"]
