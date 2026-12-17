"""Authentication for Google Colab.

Supports two credential providers:

* ``oauth2`` (default) — the same public installed-app OAuth client shipped by
  the official ``google-colab-cli``.  Two consent flows are implemented:
  a local loopback callback (opens the browser, captures the code
  automatically) and a remote copy-paste flow for headless environments.
* ``adc`` — Application Default Credentials.  User credentials minted by
  ``gcloud auth application-default login`` must include the
  ``colaboratory`` scope or every Colab API call fails with HTTP 403.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import socket
import threading
import time
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import google.auth
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from . import config
from .errors import AuthError, LoginRequiredError

logger = logging.getLogger(__name__)


class TokenStore:
    """Persists the OAuth user credentials as JSON (owner-only ACL)."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else config.TOKEN_PATH

    def load(self) -> Credentials | None:
        if not self.path.exists():
            return None
        try:
            info = json.loads(self.path.read_text(encoding="utf-8"))
            expiry = None
            if info.get("expiry"):
                parsed = datetime.fromisoformat(str(info["expiry"]).replace("Z", "+00:00"))
                # google-auth compares expiry against a naive UTC clock.
                if parsed.tzinfo is not None:
                    parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
                expiry = parsed
            return Credentials(
                token=info.get("token"),
                refresh_token=info.get("refresh_token"),
                token_uri=info.get("token_uri") or "https://oauth2.googleapis.com/token",
                client_id=info.get("client_id"),
                client_secret=info.get("client_secret"),
                scopes=info.get("scopes") or list(config.SCOPES),
                expiry=expiry,
            )
        except Exception as exc:  # corrupt token file → treat as absent
            logger.warning("Could not read token file %s: %s", self.path, exc)
            return None

    def save(self, creds: Credentials) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        expiry = creds.expiry
        if expiry is not None and expiry.tzinfo is not None:
            expiry = expiry.astimezone(timezone.utc).replace(tzinfo=None)
        payload = {
            "token": creds.token,
            "refresh_token": creds.refresh_token,
            "token_uri": creds.token_uri or "https://oauth2.googleapis.com/token",
            "client_id": creds.client_id,
            "client_secret": creds.client_secret,
            "scopes": list(creds.scopes or config.SCOPES),
            "expiry": expiry.isoformat() if expiry else None,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        with contextlib.suppress(OSError):
            os.chmod(self.path, 0o600)

    def delete(self) -> bool:
        if self.path.exists():
            with contextlib.suppress(OSError):
                self.path.unlink()
            return True
        return False


class PendingLoginStore:
    """Persists a pending OAuth login across processes (owner-only ACL).

    Only the short-lived PKCE ``code_verifier``, the redirect URI and the auth
    URL are written: the file holds no token, and it is removed as soon as the
    login completes, is cancelled, or expires.
    """

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else config.CONFIG_DIR / config.PENDING_LOGIN_FILENAME

    def load(self) -> dict[str, Any] | None:
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read pending login file %s: %s", self.path, exc)
            return None
        if not isinstance(data, dict) or not data.get("code_verifier"):
            return None
        return data

    def save(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        with contextlib.suppress(OSError):
            os.chmod(self.path, 0o600)

    def delete(self) -> bool:
        if self.path.exists():
            with contextlib.suppress(OSError):
                self.path.unlink()
            return True
        return False


class _CallbackHandler(BaseHTTPRequestHandler):
    """Receives the OAuth redirect on http://localhost:<port>/."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/":
            self.send_response(404)
            self.end_headers()
            return
        params = parse_qs(parsed.query)
        self.server.auth_queue.put(params)  # type: ignore[attr-defined]
        ok = "code" in params
        title = "Colab MCP — autorisation reçue" if ok else "Colab MCP — autorisation refusée"
        message = (
            "Vous pouvez fermer cet onglet et revenir à votre agent."
            if ok
            else "La connexion a été refusée ou a échoué. Retournez dans votre agent."
        )
        body = (
            "<!doctype html><html lang='fr'><head><meta charset='utf-8'>"
            f"<title>{title}</title></head>"
            "<body style='font-family:system-ui;display:flex;min-height:100vh;"
            "align-items:center;justify-content:center;background:#0b1020;color:#e8ecf8'>"
            f"<div style='text-align:center;padding:2rem'><h1>{title}</h1>"
            f"<p>{message}</p></div></body></html>"
        )
        self.send_response(200 if ok else 400)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body.encode("utf-8"))))
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))


class _CallbackServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    auth_queue: "queue.Queue[dict[str, list[str]]]"


class PendingLogin:
    def __init__(
        self,
        flow: InstalledAppFlow,
        server: _CallbackServer | None,
        auth_url: str,
        redirect_uri: str,
        method: str,
        created_at: float | None = None,
        code_verifier: str | None = None,
    ):
        self.flow = flow
        self.server = server
        self.auth_url = auth_url
        self.redirect_uri = redirect_uri
        self.method = method
        self.created_at = created_at if created_at is not None else time.time()
        self.code_verifier = code_verifier
        # True when the login was rebuilt from disk in a later process.
        self.resumed = False
        self.thread: threading.Thread | None = None
        if server is not None:
            self.thread = threading.Thread(target=server.serve_forever, daemon=True)
            self.thread.start()

    def wait_code(self, timeout: float = 0.0) -> str | None:
        """Return the authorization code if the browser already called back."""
        if self.server is None:
            return None
        try:
            params = self.server.auth_queue.get(timeout=timeout) if timeout > 0 else \
                self.server.auth_queue.get_nowait()
        except queue.Empty:
            return None
        if "error" in params:
            raise AuthError(f"Google a refusé l'autorisation: {params['error'][0]}")
        if "code" not in params:
            raise AuthError("Réponse OAuth sans code d'autorisation.")
        return params["code"][0]

    def close(self) -> None:
        if self.server is None:
            return
        with contextlib.suppress(Exception):
            self.server.shutdown()
        with contextlib.suppress(Exception):
            self.server.server_close()


class AuthManager:
    """Resolves Google credentials and runs the OAuth consent flows."""

    def __init__(
        self,
        mode: str | None = None,
        token_store: TokenStore | None = None,
        client_config_path: Path | None = None,
        open_browser: bool = True,
        pending_store: PendingLoginStore | None = None,
    ):
        self.mode = (mode or config.AUTH_MODE).lower()
        self.tokens = token_store or TokenStore()
        # Keep the pending ticket beside the token file, so tests and CLI
        # overrides never touch the real config directory.
        self.pending = pending_store or PendingLoginStore(
            Path(self.tokens.path).parent / config.PENDING_LOGIN_FILENAME
        )
        self.client_config_path = client_config_path
        self.open_browser = open_browser
        self._lock = threading.RLock()
        self._pending: PendingLogin | None = None
        self._cached: Credentials | None = None

    # ------------------------------------------------------------------ config
    def _client_config(self) -> dict[str, Any]:
        path = self.client_config_path
        if path is None and os.environ.get("COLAB_MCP_OAUTH_CONFIG"):
            path = Path(os.environ["COLAB_MCP_OAUTH_CONFIG"])
        if path is None:
            path = Path(__file__).with_name("oauth_client.json")
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:
            raise AuthError(f"Configuration OAuth introuvable ou invalide: {path} ({exc})")
        if "installed" not in data and "web" not in data:
            raise AuthError("Configuration OAuth invalide: clé 'installed' ou 'web' absente.")
        return data

    # ------------------------------------------------------------- credentials
    def _adc_credentials(self) -> Credentials:
        try:
            creds, _ = google.auth.default(scopes=list(config.SCOPES))
        except Exception as exc:
            raise LoginRequiredError(
                "Aucun credential ADC trouvé. Exécutez `gcloud auth application-default login` "
                "avec les scopes Colab, ou utilisez le mode OAuth2."
            ) from exc
        if not creds.valid:
            try:
                creds.refresh(Request())
            except Exception as exc:
                raise LoginRequiredError(f"Impossible de rafraîchir les credentials ADC: {exc}") from exc
        return creds

    def _oauth_credentials(self) -> Credentials:
        creds = self._cached or self.tokens.load()
        if creds is None:
            raise LoginRequiredError(
                "Non authentifié. Appelez `colab_auth_login` pour autoriser l'accès à Colab."
            )
        if not creds.valid:
            if not creds.refresh_token:
                raise LoginRequiredError("Session OAuth expirée sans refresh token; reconnectez-vous.")
            try:
                creds.refresh(Request())
            except RefreshError as exc:
                raise LoginRequiredError(
                    f"Session OAuth révoquée ou expirée ({exc}). Appelez `colab_auth_login`."
                ) from exc
            except Exception as exc:
                raise AuthError(f"Échec du rafraîchissement OAuth: {exc}") from exc
            self.tokens.save(creds)
        self._cached = creds
        return creds

    def credentials(self, force_refresh: bool = False) -> Credentials:
        with self._lock:
            if force_refresh:
                self._cached = None
            if self.mode == "adc":
                return self._adc_credentials()
            return self._oauth_credentials()

    def get_access_token(self) -> str:
        return self.credentials().token

    def authorized_session(self) -> AuthorizedSession:
        """A requests.Session that injects and refreshes the bearer token."""
        return AuthorizedSession(self.credentials())

    # ------------------------------------------------------------------ status
    def status(self, probe: bool = True) -> dict[str, Any]:
        with self._lock:
            result: dict[str, Any] = {
                "mode": self.mode,
                "config_dir": str(self.tokens.path.parent),
                "token_file": str(self.tokens.path),
                "token_present": self.tokens.path.exists(),
                "authenticated": False,
            }
            try:
                creds = self.credentials()
                result["authenticated"] = True
                result["expires_at"] = creds.expiry.isoformat() if creds.expiry else None
                result["scopes"] = list(creds.scopes or config.SCOPES)
                if probe:
                    try:
                        resp = self.authorized_session().get(
                            "https://www.googleapis.com/oauth2/v3/userinfo", timeout=20
                        )
                        if resp.ok:
                            info = resp.json()
                            result["email"] = info.get("email")
                            result["name"] = info.get("name")
                            result["picture"] = info.get("picture")
                        else:
                            result["probe_status"] = resp.status_code
                    except Exception as exc:
                        result["probe_error"] = str(exc)
            except AuthError as exc:
                result["error"] = str(exc)
                result["code"] = exc.code
            pending = self._pending or self._restore_pending()
            if pending is not None:
                age = max(0.0, time.time() - pending.created_at)
                result["pending_login"] = True
                result["pending_auth_url"] = pending.auth_url
                result["pending_method"] = pending.method
                result["pending_age_seconds"] = round(age, 1)
                result["pending_expires_in_seconds"] = round(
                    max(0.0, config.PENDING_LOGIN_TTL - age), 1
                )
                if pending.resumed:
                    result["pending_resumed"] = True
            return result

    # ------------------------------------------------------------------- login
    def _new_flow(self, redirect_uri: str | None = None) -> InstalledAppFlow:
        flow = InstalledAppFlow.from_client_config(
            self._client_config(), config.SCOPES, redirect_uri=redirect_uri
        )
        return flow

    def start_login(
        self,
        open_browser: bool | None = None,
        port: int = 0,
        login_hint: str | None = None,
        method: str = "loopback",
    ) -> dict[str, Any]:
        """Begin an OAuth consent flow and return the URL to visit."""
        with self._lock:
            if self.mode == "adc":
                raise AuthError("Le mode ADC est actif (COLAB_MCP_AUTH=adc); pas de login OAuth.")
            if self._pending is None:
                # An earlier process may have left a live ticket on disk:
                # reuse it instead of showing a second consent screen.
                self._restore_pending()
            if self._pending is not None:
                if time.time() - self._pending.created_at < config.PENDING_LOGIN_TTL:
                    return self._login_payload(self._pending)
                self._close_pending()

            method = (method or "loopback").lower()
            if method == "remote":
                flow = self._new_flow(config.REMOTE_REDIRECT_URI)
                kwargs: dict[str, Any] = {"access_type": "offline", "prompt": "consent",
                                          "token_usage": "remote"}
                if login_hint:
                    kwargs["login_hint"] = login_hint
                auth_url, _ = flow.authorization_url(**kwargs)
                pending = PendingLogin(
                    flow, None, auth_url, config.REMOTE_REDIRECT_URI, "remote",
                    code_verifier=getattr(flow, "code_verifier", None),
                )
                self._pending = pending
                self._save_pending(pending)
                return self._login_payload(pending)

            # Loopback flow: bind first so the redirect URI carries the real port.
            server = _CallbackServer(("127.0.0.1", port), _CallbackHandler)
            server.auth_queue = queue.Queue()
            bound_port = server.server_address[1]
            redirect_uri = f"http://localhost:{bound_port}/"
            flow = self._new_flow(redirect_uri)
            kwargs = {"access_type": "offline", "prompt": "consent"}
            if login_hint:
                kwargs["login_hint"] = login_hint
            auth_url, _ = flow.authorization_url(**kwargs)
            pending = PendingLogin(
                flow, server, auth_url, redirect_uri, "loopback",
                code_verifier=getattr(flow, "code_verifier", None),
            )
            self._pending = pending
            self._save_pending(pending)
            should_open = self.open_browser if open_browser is None else open_browser
            if should_open:
                with contextlib.suppress(Exception):
                    webbrowser.open(auth_url)
            return self._login_payload(pending)

    @staticmethod
    def _login_payload(pending: PendingLogin) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": "pending",
            "method": pending.method,
            "auth_url": pending.auth_url,
            "redirect_uri": pending.redirect_uri,
            "expires_in_seconds": round(
                max(0.0, config.PENDING_LOGIN_TTL - (time.time() - pending.created_at)), 1
            ),
            "instructions": (
                "Ouvrez auth_url dans un navigateur, approuvez l'accès, puis appelez "
                "`colab_auth_status` (loopback: capture automatique). En mode remote, "
                "copiez le code affiché par Google et appelez `colab_auth_complete`."
            ),
        }
        if pending.resumed:
            payload["resumed"] = True
            payload["note"] = (
                "Login repris depuis le disque après redémarrage du serveur: le callback "
                "local n'existe plus, fournissez le code avec `colab_auth_complete`."
            )
        return payload

    def _close_pending(self) -> None:
        if self._pending is not None:
            if self._pending.server is not None:
                self._pending.close()
            self._pending = None
        self.pending.delete()

    def _save_pending(self, pending: PendingLogin) -> None:
        """Persist the PKCE verifier so a restart does not orphan the login."""
        if not pending.code_verifier:
            return
        self.pending.save({
            "version": 1,
            "redirect_uri": pending.redirect_uri,
            "code_verifier": pending.code_verifier,
            "auth_url": pending.auth_url,
            "method": pending.method,
            "created_at": pending.created_at,
        })

    def _restore_pending(self) -> PendingLogin | None:
        """Rebuild a login saved by an earlier process, if it is still fresh."""
        if self._pending is not None:
            return self._pending
        data = self.pending.load()
        if data is None:
            return None
        created_at = float(data.get("created_at") or 0.0)
        if created_at <= 0 or time.time() - created_at > config.PENDING_LOGIN_TTL:
            self.pending.delete()
            return None
        redirect_uri = str(data.get("redirect_uri") or config.REMOTE_REDIRECT_URI)
        method = str(data.get("method") or "remote")
        try:
            flow = self._new_flow(redirect_uri)
        except AuthError:
            return None
        flow.code_verifier = data["code_verifier"]
        pending = PendingLogin(
            flow, None, str(data.get("auth_url") or ""), redirect_uri, method,
            created_at=created_at, code_verifier=data["code_verifier"],
        )
        pending.resumed = True
        self._pending = pending
        return pending

    def _finish(self, code: str) -> dict[str, Any]:
        pending = self._pending
        if pending is None:
            raise AuthError("Aucun login en attente.")
        flow = pending.flow
        # Prevent oauthlib from raising on scope changes (same as official CLI).
        flow.oauth2session.scope = None
        try:
            token = flow.fetch_token(code=code)
        except Exception as exc:
            raise AuthError(f"Échange du code OAuth échoué: {exc}") from exc
        flow.oauth2session.scope = token.get("scope")
        creds = flow.credentials
        self.tokens.save(creds)
        self._cached = creds
        self._close_pending()
        payload = {
            "status": "authenticated",
            "expires_at": creds.expiry.isoformat() if creds.expiry else None,
            "scopes": list(creds.scopes or config.SCOPES),
        }
        if pending.method == "loopback":
            payload["note"] = "Le navigateur peut être fermé."
        return payload

    def poll_login(self) -> dict[str, Any]:
        """Complete a pending loopback login if Google has redirected back."""
        with self._lock:
            if self._pending is None and self._restore_pending() is None:
                return {"status": "no_pending_login"}
            if self._pending.method == "remote":
                return self._login_payload(self._pending)
            code = self._pending.wait_code(timeout=0.0)
            if code is None:
                return self._login_payload(self._pending)
            return self._finish(code)

    def wait_login(self, timeout: float = 120.0) -> dict[str, Any]:
        """Block (used by tests/scripts) until the loopback callback arrives."""
        deadline = time.time() + timeout
        with self._lock:
            if self._pending is None:
                return {"status": "no_pending_login"}
            pending = self._pending
        while time.time() < deadline:
            if pending.method == "remote":
                return self._login_payload(pending)
            with self._lock:
                code = pending.wait_code(timeout=0.5)
                if code is not None:
                    return self._finish(code)
        raise AuthError("Délai d'attente du callback OAuth dépassé.")

    def complete_login(self, code: str) -> dict[str, Any]:
        """Finish a login from a manually supplied authorization code."""
        with self._lock:
            if self._pending is None and self._restore_pending() is None:
                # Nothing in memory and nothing usable on disk: the ticket
                # expired, was already consumed, or was never saved.
                raise AuthError(
                    "Aucun login en attente (ticket expiré ou déjà utilisé). "
                    "Appelez d'abord `colab_auth_login(method='remote')`."
                )
            return self._finish(code.strip())

    def logout(self) -> dict[str, Any]:
        with self._lock:
            self._close_pending()
            removed = self.tokens.delete()
            self._cached = None
            return {"status": "logged_out", "token_removed": removed}
