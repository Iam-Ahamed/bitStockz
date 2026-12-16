import pytest

from app.core.config import get_settings
from app.services.state_store import JsonStateStore, ResilientStateStore, _release_redis_lock


class _FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}

    def set(self, key: str, value: str, nx: bool = False, px: int | None = None) -> bool:
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    def eval(self, script: str, numkeys: int, key: str, token: str) -> int:
        if self.kv.get(key) == token:
            del self.kv[key]
            return 1
        return 0


class _FailingPrimary:
    backend = "postgres"

    def read(self):
        raise RuntimeError("postgres down")

    def write(self, payload):
        raise RuntimeError("postgres down")


def test_token_lock_cannot_be_released_by_another_holder() -> None:
    client = _FakeRedis()
    key = "bitstockz:state:lock:signal_decision_ledger"
    assert client.set(key, "holder-a-token", nx=True, px=5000) is True
    assert client.set(key, "holder-b-token", nx=True, px=5000) is False

    # Another holder with a different token cannot release holder A's lock
    assert _release_redis_lock(client, key, "holder-b-token") is False
    assert client.kv[key] == "holder-a-token"

    # Holder A can release with its own token
    assert _release_redis_lock(client, key, "holder-a-token") is True
    assert key not in client.kv


def test_resilient_store_falls_back_in_development(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("APP_ENV", "development")
    get_settings.cache_clear()

    fallback = JsonStateStore(tmp_path / "state.json")
    store = ResilientStateStore(_FailingPrimary(), fallback)

    store.write({"ok": True})
    assert store.read() == {"ok": True}


def test_resilient_store_raises_in_production_without_json_fallback(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DEBUG", "false")
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("SECRET_KEY", "s" * 32)
    monkeypatch.setenv("API_AUTH_KEY", "k" * 32)
    monkeypatch.setenv("ADMIN_PASSWORD", "p" * 16)
    get_settings.cache_clear()

    json_path = tmp_path / "state.json"
    fallback = JsonStateStore(json_path)
    store = ResilientStateStore(_FailingPrimary(), fallback)

    with pytest.raises(RuntimeError, match="postgres down"):
        store.write({"ok": True})
    assert not json_path.exists()

    with pytest.raises(RuntimeError, match="postgres down"):
        store.read()
