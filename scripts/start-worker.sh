#!/usr/bin/env sh
set -e

celery -A app.worker.celery_app.celery_app worker --loglevel=info
