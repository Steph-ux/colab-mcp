"""Tests for OAuth/ADC authentication plumbing (no real Google calls)."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
import requests
from google.oauth2.credentials import Credentials

from colab_mcp import config
from colab_mcp.auth import AuthManager, TokenStore
from colab_mcp.errors import AuthError, LoginRequiredError


def make_creds(token="tok", expiry=None, refresh_token="refresh-1") -> Credentials:
    if expiry is not None and expiry.tzinfo is not None:
        # google-auth credentials use naive UTC datetimes (same as utcnow()).
        expiry = expiry.astimezone(timezone.utc).replace(tzinfo=None)
    return Credentials(
        token=token,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id="cid",
        client_secret="csecret",
        scopes=config.SCOPES,
        expiry=expiry,
    )


class FakeOAuth2Session:
    def __init__(self, redirect_uri):
        self.scope = "openid email"
        self.redirect_uri = redirect_uri


class FakeFlow:
    def __init__(self, redirect_uri, provider):
        self.redirect_uri = redirect_uri
        self.provider = provider
        self.oauth2session = FakeOAuth2Session(redirect_uri)
        self.credentials = None
        self.seen_kwargs = {}

    def authorization_url(self, **kwargs):
        self.seen_kwargs = kwargs
        return f"https://accounts.google.com/o/oauth2/auth?redirect_uri={self.redirect_uri}&x=1", "state-1"

    def fetch_token(self, code):
        assert code == "good-code", f"unexpected code {code!r}"
        self.credentials = make_creds(
            expiry=datetime.now(timezone.utc) + timedelta(hours=1)
        )
        return {"scope": " ".join(config.SCOPES), "access_token": "tok"}


def test_token_store_roundtrip(tmp_path):
    store = TokenStore(tmp_path / "token.json")
    assert store.load() is None
    creds = make_creds(expiry=datetime.now(timezone.utc) + timedelta(hours=1))
    store.save(creds)
    assert store.path.exists()
    payload = json.loads(store.path.read_text(encoding="utf-8"))
    assert "refresh-1" == payload["refresh_token"]
    assert set(config.SCOPES) <= set(payload["scopes"])
    loaded = store.load()
    assert loaded.token == "tok"
    assert loaded.refresh_token == "refresh-1"
    assert loaded.expiry is not None
    assert store.delete() is True
    assert store.delete() is False
    assert store.load() is None


def test_token_store_corrupt_returns_none(tmp_path):
    store = TokenStore(tmp_path / "token.json")
    store.path.write_text("garbage", encoding="utf-8")
    assert store.load() is None


def test_status_unauthenticated(tmp_path):
    mgr = AuthManager(mode="oauth2", token_store=TokenStore(tmp_path / "t.json"))
    status = mgr.status(probe=False)
    assert status["authenticated"] is False
    assert status["token_present"] is False
    assert status["code"] == "login_required"
    assert status["mode"] == "oauth2"


def test_loopback_login_flow(tmp_path, monkeypatch):
    store = TokenStore(tmp_path / "t.json")
    mgr = AuthManager(mode="oauth2", token_store=store, open_browser=False)

    def fake_new_flow(redirect_uri=None):
        return FakeFlow(redirect_uri, mgr)

    monkeypatch.setattr(mgr, "_new_flow", fake_new_flow)
    payload = mgr.start_login(open_browser=False)
    assert payload["status"] == "pending"
    assert payload["method"] == "loopback"
    assert payload["redirect_uri"].startswith("http://localhost:")
    assert "accounts.google.com" in payload["auth_url"]

    # Before the browser calls back, poll keeps the login pending.
    pending = mgr.poll_login()
    assert pending["status"] == "pending"
    assert mgr.status(probe=False)["pending_login"] is True

    # Simulate the browser redirect to the local callback server.
    resp = requests.get(payload["redirect_uri"], params={"code": "good-code", "state": "state-1"}, timeout=5)
    assert resp.status_code == 200
    assert "autorisation reçue" in resp.text.lower() or "autoris" in resp.text.lower()

    done = mgr.poll_login()
    assert done["status"] == "authenticated"
    assert "colaboratory" in " ".join(done["scopes"])
    assert store.path.exists()

    status = mgr.status(probe=False)
    assert status["authenticated"] is True
    assert "colaboratory" in " ".join(status["scopes"])
    assert "pending_login" not in status


def test_loopback_login_wait_blocks_until_callback(tmp_path, monkeypatch):
    store = TokenStore(tmp_path / "t.json")
    mgr = AuthManager(mode="oauth2", token_store=store, open_browser=False)
    monkeypatch.setattr(mgr, "_new_flow", lambda redirect_uri=None: FakeFlow(redirect_uri, mgr))
    payload = mgr.start_login(open_browser=False)

    result = {}

    def waiter():
        result["res"] = mgr.wait_login(timeout=10)

    thread = threading.Thread(target=waiter)
    thread.start()
    time.sleep(0.2)
    requests.get(payload["redirect_uri"], params={"code": "good-code"}, timeout=5)
    thread.join(timeout=10)
    assert result["res"]["status"] == "authenticated"


def test_loopback_login_denied(tmp_path, monkeypatch):
    mgr = AuthManager(mode="oauth2", token_store=TokenStore(tmp_path / "t.json"), open_browser=False)
    monkeypatch.setattr(mgr, "_new_flow", lambda redirect_uri=None: FakeFlow(redirect_uri, mgr))
    payload = mgr.start_login(open_browser=False)
    resp = requests.get(payload["redirect_uri"], params={"error": "access_denied"}, timeout=5)
    assert resp.status_code == 400
    with pytest.raises(AuthError, match="refusé"):
        mgr.poll_login()


def test_remote_login_complete(tmp_path, monkeypatch):
    store = TokenStore(tmp_path / "t.json")
    mgr = AuthManager(mode="oauth2", token_store=store, open_browser=False)
    monkeypatch.setattr(mgr, "_new_flow", lambda redirect_uri=None: FakeFlow(redirect_uri, mgr))
    payload = mgr.start_login(method="remote")
    assert payload["method"] == "remote"
    assert payload["redirect_uri"] == config.REMOTE_REDIRECT_URI
    # Polling in remote mode does nothing until the code is supplied.
    assert mgr.poll_login()["status"] == "pending"
    done = mgr.complete_login("good-code")
    assert done["status"] == "authenticated"
    assert store.load().token == "tok"


def test_complete_without_pending_login(tmp_path):
    mgr = AuthManager(mode="oauth2", token_store=TokenStore(tmp_path / "t.json"), open_browser=False)
    with pytest.raises(AuthError, match="Aucun login"):
        mgr.complete_login("abc")


def test_complete_bad_code_raises(tmp_path, monkeypatch):
    mgr = AuthManager(mode="oauth2", token_store=TokenStore(tmp_path / "t.json"), open_browser=False)
    monkeypatch.setattr(mgr, "_new_flow", lambda redirect_uri=None: FakeFlow(redirect_uri, mgr))
    mgr.start_login(method="remote")
    with pytest.raises(AuthError, match="Échange du code"):
        mgr.complete_login("wrong-code")


def test_token_refresh_and_persistence(tmp_path, monkeypatch):
    store = TokenStore(tmp_path / "t.json")
    expired = make_creds(
        token="old", expiry=datetime.now(timezone.utc) - timedelta(minutes=5)
    )
    store.save(expired)
    mgr = AuthManager(mode="oauth2", token_store=store, open_browser=False)

    def fake_refresh(self, request):
        self.token = "new-token"
        self.expiry = datetime.now(timezone.utc) + timedelta(hours=1)

    monkeypatch.setattr(Credentials, "refresh", fake_refresh)
    assert mgr.get_access_token() == "new-token"
    assert TokenStore(tmp_path / "t.json").load().token == "new-token"


def test_expired_without_refresh_token_requires_login(tmp_path):
    store = TokenStore(tmp_path / "t.json")
    store.save(make_creds(token="old", refresh_token=None,
                          expiry=datetime.now(timezone.utc) - timedelta(minutes=5)))
    mgr = AuthManager(mode="oauth2", token_store=store, open_browser=False)
    with pytest.raises(LoginRequiredError, match="refresh token"):
        mgr.get_access_token()


def test_logout_removes_token(tmp_path, monkeypatch):
    store = TokenStore(tmp_path / "t.json")
    store.save(make_creds(expiry=datetime.now(timezone.utc) + timedelta(hours=1)))
    mgr = AuthManager(mode="oauth2", token_store=store, open_browser=False)
    res = mgr.logout()
    assert res == {"status": "logged_out", "token_removed": True}
    assert not store.path.exists()
    assert mgr.status(probe=False)["authenticated"] is False


def test_invalid_oauth_config_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    mgr = AuthManager(mode="oauth2", token_store=TokenStore(tmp_path / "t.json"),
                      client_config_path=bad, open_browser=False)
    with pytest.raises(AuthError, match="invalide"):
        mgr.start_login(open_browser=False)


def test_bundled_oauth_client_is_valid():
    mgr = AuthManager(mode="oauth2", token_store=TokenStore(), open_browser=False)
    cfg = mgr._client_config()
    assert "installed" in cfg
    assert cfg["installed"]["client_id"].endswith(".apps.googleusercontent.com")
    assert "token_uri" in cfg["installed"]


def test_adc_mode_errors_without_credentials(tmp_path, monkeypatch):
    import google.auth

    def raise_default(*a, **k):
        raise Exception("no adc")

    monkeypatch.setattr(google.auth, "default", raise_default)
    mgr = AuthManager(mode="adc", token_store=TokenStore(tmp_path / "t.json"), open_browser=False)
    with pytest.raises(LoginRequiredError):
        mgr.credentials()
    with pytest.raises(AuthError, match="ADC"):
        mgr.start_login()


def test_status_probe_sets_email(tmp_path, monkeypatch):
    store = TokenStore(tmp_path / "t.json")
    store.save(make_creds(expiry=datetime.now(timezone.utc) + timedelta(hours=1)))
    mgr = AuthManager(mode="oauth2", token_store=store, open_browser=False)

    class FakeResp:
        ok = True

        def json(self):
            return {"email": "user@example.com", "name": "User"}

    class FakeSession:
        def get(self, url, timeout=20):
            assert "userinfo" in url
            return FakeResp()

    monkeypatch.setattr(mgr, "authorized_session", lambda: FakeSession())
    status = mgr.status(probe=True)
    assert status["authenticated"] is True
    assert status["email"] == "user@example.com"
    assert status["name"] == "User"
