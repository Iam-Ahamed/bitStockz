"""Import-safety smoke test for app.main, app.workers.tasks, and all app.* modules."""

from __future__ import annotations

import importlib
import pkgutil

import app
import app.main
import app.workers.tasks


def test_all_app_modules_import_cleanly():
    assert app.main.app is not None
    assert app.workers.tasks.celery_app is not None

    failures = []
    for mod_info in pkgutil.walk_packages(app.__path__, prefix=f"{app.__name__}."):
        try:
            importlib.import_module(mod_info.name)
        except Exception as exc:  # pragma: no cover - diagnostic on failure
            failures.append((mod_info.name, f"{type(exc).__name__}: {exc}"))

    assert not failures, f"Failed to import modules: {failures}"
