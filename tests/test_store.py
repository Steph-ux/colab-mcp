"""Tests for the persistent state store."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from colab_mcp.store import SessionState, Settings, SettingsStore, StateStore


def make_state(name="s1", endpoint="ep-1", **kw) -> SessionState:
    return SessionState(
        name=name, endpoint=endpoint, url="https://rt", token="tok", **kw
    )


def test_add_get_list_remove(tmp_path):
    store = StateStore(tmp_path / "sessions.json")
    assert store.list() == {}
    state = make_state()
    store.add(state)
    loaded = store.get("s1")
    assert loaded is not None
    assert loaded.endpoint == "ep-1"
    assert loaded.token == "tok"
    assert set(store.list()) == {"s1"}
    assert store.find_by_endpoint("ep-1").name == "s1"
    assert store.find_by_endpoint("nope") is None
    assert store.remove("s1") is True
    assert store.remove("s1") is False
    assert store.list() == {}


def test_update_fields_and_missing(tmp_path):
    store = StateStore(tmp_path / "sessions.json")
    store.add(make_state())
    updated = store.update("s1", kernel_id="k-9", token="tok2")
    assert updated.kernel_id == "k-9"
    assert updated.token == "tok2"
    assert store.get("s1").kernel_id == "k-9"
    assert store.update("missing", token="x") is None


def test_persistence_across_instances(tmp_path):
    path = tmp_path / "sessions.json"
    StateStore(path).add(make_state(name="persisted"))
    assert StateStore(path).get("persisted").endpoint == "ep-1"


def test_corrupt_file_is_treated_as_empty(tmp_path):
    path = tmp_path / "sessions.json"
    path.write_text("{not json", encoding="utf-8")
    assert StateStore(path).list() == {}


def test_invalid_entry_skipped(tmp_path):
    path = tmp_path / "sessions.json"
    path.write_text('{"bad": {"foo": 1}, "good": ' + make_state().model_dump_json() + "}", encoding="utf-8")
    store = StateStore(path)
    states = store.list()
    assert set(states) == {"good"}


def test_is_token_expiring():
    now = datetime.now(timezone.utc)
    fresh = make_state(token_expires_at=now + timedelta(hours=2))
    assert fresh.is_token_expiring() is False
    expiring = make_state(token_expires_at=now + timedelta(seconds=60))
    assert expiring.is_token_expiring() is True
    no_expiry = make_state(token_expires_at=None)
    assert no_expiry.is_token_expiring() is True
    naive = make_state(token_expires_at=(now + timedelta(hours=2)).replace(tzinfo=None))
    assert naive.is_token_expiring() is False


def test_settings_store(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    assert store.load() == Settings()
    store.save(Settings(default_session="gpu", tunnel_api_supported=True))
    loaded = store.load()
    assert loaded.default_session == "gpu"
    assert loaded.tunnel_api_supported is True
    assert SettingsStore(tmp_path / "settings.json").load().default_session == "gpu"
