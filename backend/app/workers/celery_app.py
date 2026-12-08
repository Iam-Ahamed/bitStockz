"""Celery application configuration supporting 1m/3m/5m/15m/30m/1d/1wk intervals & EOD learning."""

from celery import Celery

from app.core.config import get_settings
from app.workers.scan_schedule import build_beat_schedule

settings = get_settings()

celery_app = Celery(
    "bitstockz",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    timezone=settings.MARKET_TIMEZONE,
    enable_utc=True,
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_track_started=True,
    worker_prefetch_multiplier=1,
    # Single source of truth: intervals live in app.workers.scan_schedule
    beat_schedule=build_beat_schedule(),
)
