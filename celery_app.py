"""
Celery application — distributed task queue for RAXUS agents.

Fix #9: default REDIS_URL now includes /0 DB suffix, matching docker-compose.yml.

Broker  : Redis (already in your stack)
Backend : Redis (stores task results)

Workers are started separately:
  celery -A celery_app worker --loglevel=info --concurrency=4
"""
import os
from celery import Celery

# FIX #9: include /0 suffix to be consistent with docker-compose REDIS_URL
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery = Celery(
    "raxus",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

celery.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],

    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_reject_on_worker_lost=True,

    task_soft_time_limit=120,
    task_time_limit=180,

    result_expires=3600,
)