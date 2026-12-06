FROM python:3.13.2-slim-bookworm

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir uv==0.13.1

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

COPY src/ ./src/
COPY tests/ ./tests/
RUN uv sync --frozen

CMD ["uv", "run", "--no-sync", "apms", "run", "--accounts", "50", "--days", "504", "--adversarial"]
