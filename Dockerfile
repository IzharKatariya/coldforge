FROM python:3.11.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir \
    fastapi==0.111.0 \
    "uvicorn[standard]==0.29.0" \
    pydantic==2.7.0 \
    httpx==0.27.0 \
    python-dotenv==1.0.1 \
    pyyaml==6.0.1 \
    rich==13.7.1

EXPOSE 8000

CMD uvicorn serving.api:app --host 0.0.0.0 --port ${PORT:-8000}