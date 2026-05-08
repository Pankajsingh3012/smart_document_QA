FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --retries 10 --resume-retries 20 --timeout 120 -r requirements.txt

COPY . .

RUN chmod +x scripts/start-api.sh scripts/start-worker.sh

EXPOSE 8000
