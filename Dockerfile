FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.14 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy \
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MLFLOW_DISABLE_AGENT_HINT=1
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY configs ./configs
COPY sql ./sql
RUN uv sync --locked --no-dev
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "fraud_risk.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
