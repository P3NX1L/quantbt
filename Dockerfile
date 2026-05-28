FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/ ./src/
COPY scripts/ ./scripts/
RUN pip install --no-cache-dir -e .

# Smoke-test on build: generate plots & metrics with synthetic data so the
# image ships with verified outputs in /app/artifacts.
RUN python -m scripts.run report

CMD ["python", "-m", "scripts.run", "momentum"]
