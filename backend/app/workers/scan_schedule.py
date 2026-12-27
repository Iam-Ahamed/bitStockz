"""Single scheduler table: the one source of truth for scheduled scans.

Celery beat reads it (``app.workers.celery_app``) and the optional in-process
scheduler reads it too (``app.services.automation_service``), so duplicate interval
definitions cannot drift apart again.
"""

from typing import Any, Dict, List

# interval -> canonical definition. ``seconds`` drives the in-process scheduler,
# ``cron`` drives Celery beat, ``task`` selects which beat task runs.
SCAN_INTERVALS: Dict[str, Dict[str, Any]] = {
    "1m": {
        "seconds": 60,
        "cron": {"minute": "*/1", "hour": "9-15", "day_of_week": "1-5"},
        "task": "scan",
        "horizon": "scalping",
        "intraday": True,
        "universe_setting": "CELERY_INTRADAY_SCAN_UNIVERSE",
        "default_enabled": False,
    },
    "3m": {
        "seconds": 180,
        "cron": {"minute": "*/3", "hour": "9-15", "day_of_week": "1-5"},
        "task": "scan",
        "horizon": "scalping",
        "intraday": True,
        "universe_setting": "CELERY_INTRADAY_SCAN_UNIVERSE",
        "default_enabled": False,
    },
    "5m": {
        "seconds": 300,
        "cron": {"minute": "*/5", "hour": "9-15", "day_of_week": "1-5"},
        "task": "scan",
        "horizon": "scalping",
        "intraday": True,
        "universe_setting": "CELERY_INTRADAY_SCAN_UNIVERSE",
        "default_enabled": True,
    },
    "15m": {
        "seconds": 900,
        "cron": {"minute": "*/15", "hour": "9-15", "day_of_week": "1-5"},
        "task": "scan",
        "horizon": "intraday",
        "intraday": True,
        "universe_setting": "CELERY_INTRADAY_SCAN_UNIVERSE",
        "default_enabled": True,
    },
    "30m": {
        "seconds": 1800,
        "cron": {"minute": "*/30", "hour": "9-15", "day_of_week": "1-5"},
        "task": "scan",
        "horizon": "intraday",
        "intraday": True,
        "universe_setting": "CELERY_INTRADAY_SCAN_UNIVERSE",
        "default_enabled": False,
    },
    "1d": {
        "seconds": 86400,
        "cron": {"minute": "45", "hour": "15", "day_of_week": "1-5"},
        "task": "refresh",
        "horizon": "short_term",
        "intraday": False,
        "universe_setting": "CELERY_EOD_SCAN_UNIVERSE",
        "default_enabled": True,
    },
    "1wk": {
        "seconds": 604800,
        "cron": {"minute": "50", "hour": "15", "day_of_week": "5"},
        "task": "scan",
        "horizon": "swing",
        "intraday": False,
        "universe_setting": "CELERY_EOD_SCAN_UNIVERSE",
        "default_enabled": True,
    },
}

# Intraday data refreshes and the nightly MLOps cycle are not scans but share the table.
AUXILIARY_JOBS: Dict[str, Dict[str, Any]] = {
    "incremental-refresh-intraday": {
        "cron": {"minute": "*/5", "hour": "9-15", "day_of_week": "1-5"},
        "task": "refresh",
        "timeframes": ["5m", "15m", "30m", "1h"],
    },
    "controlled-mlops-nightly": {
        "cron": {"minute": "30", "hour": "16", "day_of_week": "1-5"},
        "task": "mlops",
    },
    # Bounded autonomous research cycle after the EOD refresh and MLOps cycle have run.
    "research-lab-nightly": {
        "cron": {"minute": "15", "hour": "17", "day_of_week": "1-5"},
        "task": "research",
    },
    # Daily NSE UDiFF Bhavcopy + MTO delivery sync after exchange EOD publication (18:15 IST).
    "bhavcopy-sync-daily": {
        "cron": {"minute": "15", "hour": "18", "day_of_week": "1-5"},
        "task": "bhavcopy_sync",
    },
    "outcome-evaluation-daily": {
        "cron": {"minute": "30", "hour": "18", "day_of_week": "1-5"},
        "task": "outcome_eval",
    },
    # Phase 5: Daily frozen-strategy forward paper-test execution after EOD Bhavcopy sync.
    "forward-test-daily": {
        "cron": {"minute": "45", "hour": "18", "day_of_week": "1-5"},
        "task": "forward_test",
    },
}

INTERVAL_SECONDS: Dict[str, int] = {k: int(v["seconds"]) for k, v in SCAN_INTERVALS.items()}
INTERVAL_HORIZON_NAME: Dict[str, str] = {k: str(v["horizon"]) for k, v in SCAN_INTERVALS.items()}


def scan_timeframes() -> List[str]:
    """Return every scheduled scan interval, in ascending order (legacy contract)."""
    return list(SCAN_INTERVALS.keys())


def build_beat_schedule() -> Dict[str, Dict[str, Any]]:
    """Build the Celery beat schedule from the single interval table."""
    from celery.schedules import crontab

    schedule: Dict[str, Dict[str, Any]] = {}
    for interval, cfg in SCAN_INTERVALS.items():
        # Respect the same default_enabled flag the automation settings expose. Scheduling
        # the disabled 1m/3m/30m intervals made Celery enqueue overlapping full-universe
        # scans every few seconds, pegging the worker CPU during normal browsing.
        if cfg["task"] == "scan" and cfg.get("default_enabled", True):
            schedule[f"scan-{interval}-{cfg['horizon']}"] = {
                "task": "app.workers.tasks.scheduled_interval_scan",
                "schedule": crontab(**cfg["cron"]),
                "args": (interval, cfg["horizon"]),
            }
    for name, cfg in AUXILIARY_JOBS.items():
        if cfg["task"] == "refresh":
            schedule[name] = {
                "task": "app.workers.tasks.scheduled_incremental_refresh",
                "schedule": crontab(**cfg["cron"]),
                "args": (list(cfg.get("timeframes", [])),),
            }
        elif cfg["task"] == "mlops":
            schedule[name] = {
                "task": "app.workers.tasks.scheduled_model_evaluation",
                "schedule": crontab(**cfg["cron"]),
            }
        elif cfg["task"] == "research":
            schedule[name] = {
                "task": "app.workers.tasks.scheduled_research_cycle",
                "schedule": crontab(**cfg["cron"]),
            }
        elif cfg["task"] == "bhavcopy_sync":
            schedule[name] = {
                "task": "app.workers.tasks.scheduled_bhavcopy_sync",
                "schedule": crontab(**cfg["cron"]),
            }
        elif cfg["task"] == "outcome_eval":
            schedule[name] = {
                "task": "app.workers.tasks.scheduled_outcome_evaluation",
                "schedule": crontab(**cfg["cron"]),
            }
        elif cfg["task"] == "forward_test":
            schedule[name] = {
                "task": "app.workers.tasks.scheduled_forward_test_daily",
                "schedule": crontab(**cfg["cron"]),
            }
    return schedule
