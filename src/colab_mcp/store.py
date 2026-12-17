"""Persistent session/settings state for colab-mcp (JSON + file lock)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from filelock import FileLock
from pydantic import BaseModel, ConfigDict, Field

from . import config


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SessionState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    endpoint: str
    url: str
    token: str
    token_expires_at: datetime | None = None
    variant: str = "DEFAULT"
    accelerator: str = "NONE"
    machine_shape: str = "STANDARD"
    kernel_id: str | None = None
    session_id: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    last_used_at: datetime | None = None
    running: str | None = None

    def is_token_expiring(self, margin_seconds: int = config.TOKEN_REFRESH_MARGIN_SECONDS) -> bool:
        if self.token_expires_at is None:
            return True
        expires = self.token_expires_at
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        return (expires - _utcnow()).total_seconds() < margin_seconds


class Settings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    default_session: str | None = None
    tunnel_api_supported: bool | None = None
    public_api_supported: bool | None = None


class _JsonFile:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = FileLock(f"{self.path}.lock")

    def _read(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            text = self.path.read_text(encoding="utf-8")
            if not text.strip():
                return {}
            data = json.loads(text)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write(self, data: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass


class StateStore(_JsonFile):
    """Named Colab sessions persisted across MCP server restarts."""

    def __init__(self, path: Path | str | None = None):
        super().__init__(path or config.SESSIONS_PATH)

    def list(self) -> dict[str, SessionState]:
        with self._lock:
            raw = self._read()
        out: dict[str, SessionState] = {}
        for name, payload in raw.items():
            try:
                out[name] = SessionState.model_validate(payload)
            except Exception:
                continue
        return out

    def get(self, name: str) -> SessionState | None:
        return self.list().get(name)

    def add(self, state: SessionState) -> None:
        with self._lock:
            raw = self._read()
            raw[state.name] = state.model_dump(mode="json")
            self._write(raw)

    def update(self, name: str, **fields: Any) -> SessionState | None:
        with self._lock:
            raw = self._read()
            if name not in raw:
                return None
            current = SessionState.model_validate(raw[name])
            updated = current.model_copy(update=fields)
            raw[name] = updated.model_dump(mode="json")
            self._write(raw)
            return updated

    def remove(self, name: str) -> bool:
        with self._lock:
            raw = self._read()
            if name not in raw:
                return False
            del raw[name]
            self._write(raw)
            return True

    def find_by_endpoint(self, endpoint: str) -> SessionState | None:
        for state in self.list().values():
            if state.endpoint == endpoint:
                return state
        return None


class SettingsStore(_JsonFile):
    def __init__(self, path: Path | str | None = None):
        super().__init__(path or config.SETTINGS_PATH)

    def load(self) -> Settings:
        with self._lock:
            raw = self._read()
        try:
            return Settings.model_validate(raw)
        except Exception:
            return Settings()

    def save(self, settings: Settings) -> None:
        with self._lock:
            self._write(settings.model_dump(mode="json"))
