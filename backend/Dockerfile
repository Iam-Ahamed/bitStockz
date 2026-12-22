
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install "torch==2.5.0" \
    --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt

# Pin kombu<5.5 so celery==5.4.0 works with redis==5.2.0 (kombu 5.7+ requires redis>=6.1.0)
RUN pip install --no-cache-dir "kombu==5.4.2"

# Copy application
COPY . .

# Create non-root user
RUN useradd --create-home --shell /bin/bash bitstockz \
    && mkdir -p /app/data /app/artifacts \
    && chown -R bitstockz:bitstockz /app

USER bitstockz

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/api/v1/health || exit 1

# Start application (retry Alembic briefly if DB is finishing initdb restart)
CMD ["sh", "-c", "for i in $(seq 1 15); do alembic upgrade head && break; if [ \"$i\" = 15 ]; then exit 1; fi; echo \"Waiting for DB ($i/15)...\"; sleep 2; done && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
