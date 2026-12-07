"""Celery application configuration supporting 1m/3m/5m/15m/30m/1d/1wk intervals & EOD learning."""

from celery import Celery
from celery.schedules import crontab

from app.core.config import get_settings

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
    beat_schedule={
        "scan-1m-scalping": {
            "task": "app.workers.tasks.scheduled_interval_scan",
            "schedule": crontab(minute="*/1", hour="9-15", day_of_week="1-5"),
            "args": ("1m", "scalping"),
        },
        "scan-3m-scalping": {
            "task": "app.workers.tasks.scheduled_interval_scan",
            "schedule": crontab(minute="*/3", hour="9-15", day_of_week="1-5"),
            "args": ("3m", "scalping"),
        },
        "incremental-refresh-5m": {
            "task": "app.workers.tasks.scheduled_incremental_refresh",
            "schedule": crontab(minute="*/5", hour="9-15", day_of_week="1-5"),
            "args": (["5m", "15m", "30m", "1h"],),
        },
        "scan-15m-intraday": {
            "task": "app.workers.tasks.scheduled_interval_scan",
            "schedule": crontab(minute="*/15", hour="9-15", day_of_week="1-5"),
            "args": ("15m", "intraday"),
        },
        "scan-30m-short-term": {
            "task": "app.workers.tasks.scheduled_interval_scan",
            "schedule": crontab(minute="*/30", hour="9-15", day_of_week="1-5"),
            "args": ("30m", "short_term"),
        },
        "eod-daily-refresh": {
            "task": "app.workers.tasks.scheduled_incremental_refresh",
            "schedule": crontab(minute=45, hour=15, day_of_week="1-5"),
            "args": (["1d"],),
        },
        "weekly-swing-scan": {
            "task": "app.workers.tasks.scheduled_interval_scan",
            "schedule": crontab(minute=50, hour=15, day_of_week="5"),
            "args": ("1wk", "swing"),
        },
        "controlled-mlops-nightly": {
            "task": "app.workers.tasks.scheduled_model_evaluation",
            "schedule": crontab(minute=30, hour=16, day_of_week="1-5"),
        },
    },
)
