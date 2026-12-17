"""Remote filesystem access through the runtime's Jupyter contents API.

Adapted from ``google-colab-cli`` (Copyright 2026 Google LLC, Apache-2.0) —
``colab_cli/contents.py``.  Extended with write / mkdir / rename / exists.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

import requests

from .errors import APIError, FileOperationError

REQUEST_TIMEOUT = (30, 300)


class ContentsClient:
    """CRUD over ``/api/contents`` of one Colab runtime."""

    def __init__(self, base_url: str, token: str, timeout: tuple[int, int] = REQUEST_TIMEOUT,
                 auth_token: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        # Optional Jupyter bearer token (local/test servers; the Colab proxy
        # authenticates through the ``colab-runtime-proxy-token`` query param).
        self.auth_token = auth_token

    # ------------------------------------------------------------- transport
    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_data: dict[str, Any] | None = None,
    ) -> Any:
        clean = str(path).strip("/")
        quoted = quote(clean, safe="/")
        url = f"{self.base_url}/api/contents/{quoted}"
        req_params: dict[str, Any] = {
            "authuser": "0",
            "colab-runtime-proxy-token": self.token,
        }
        if params:
            req_params.update(params)
        headers = {"X-Colab-Client-Agent": "colab-cli"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        try:
            resp = requests.request(
                method, url, params=req_params, json=json_data, timeout=self.timeout,
                headers=headers,
            )
        except requests.RequestException as exc:
            raise APIError(f"{method} /api/contents/{clean} — erreur réseau: {exc}") from exc
        if resp.status_code == 404:
            raise FileNotFoundError(f"Fichier ou dossier introuvable: {path!r}")
        if not resp.ok:
            raise APIError(
                f"{method} /api/contents/{clean} → HTTP {resp.status_code}",
                status_code=resp.status_code,
                body=resp.text[:2000],
            )
        if method.upper() == "DELETE":
            return None
        if not resp.text.strip():
            return None
        return resp.json()

    # ---------------------------------------------------------------- reads
    def list_dir(self, path: str = "") -> dict[str, Any]:
        return self._request("GET", path) or {}

    def stat(self, path: str) -> dict[str, Any]:
        data = self._request("GET", path, params={"content": "0"}) or {}
        return self._normalize_entry(data)

    def exists(self, path: str) -> bool:
        try:
            self._request("GET", path, params={"content": "0"})
            return True
        except FileNotFoundError:
            return False

    def read_bytes(self, path: str) -> dict[str, Any]:
        data = self._request("GET", path, params={"content": "1"}) or {}
        if data.get("type") == "directory":
            raise IsADirectoryError(f"Impossible de lire un dossier: {path}")
        content = data.get("content")
        fmt = data.get("format")
        if fmt == "base64":
            raw = base64.b64decode(content or "")
        elif fmt == "json":
            raw = json.dumps(content, indent=2, ensure_ascii=False).encode("utf-8")
        else:
            raw = str(content if content is not None else "").encode("utf-8")
        return {
            "name": data.get("name"),
            "path": data.get("path", path),
            "mimetype": data.get("mimetype", "application/octet-stream"),
            "format": fmt,
            "size": len(raw),
            "bytes": raw,
        }

    # --------------------------------------------------------------- writes
    def write_bytes(self, path: str, data: bytes, fmt: str = "base64") -> dict[str, Any]:
        clean = str(path).strip("/")
        if not clean:
            raise FileOperationError("Chemin distant vide.")
        parent = clean.rsplit("/", 1)[0] if "/" in clean else ""
        if parent:
            self._ensure_dir(parent)
        name = clean.rsplit("/", 1)[-1]
        payload: dict[str, Any] = {
            "name": name,
            "path": clean,
            "type": "file",
            "format": "base64",
            "content": base64.b64encode(data).decode("ascii"),
            "chunk": 1,
        }
        return self._request("PUT", clean, json_data=payload) or {}

    def write_text(self, path: str, text: str) -> dict[str, Any]:
        return self.write_bytes(path, text.encode("utf-8"))

    def upload(self, local_path: str | Path, remote_path: str) -> dict[str, Any]:
        src = Path(local_path)
        if not src.is_file():
            raise FileOperationError(f"Fichier local introuvable: {src}")
        result = self.write_bytes(remote_path, src.read_bytes())
        return {
            "local": str(src),
            "remote": remote_path,
            "size": src.stat().st_size,
            "action": "uploaded",
            "entry": result,
        }

    def download(self, remote_path: str, local_path: str | Path) -> dict[str, Any]:
        data = self.read_bytes(remote_path)
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data["bytes"])
        return {
            "remote": remote_path,
            "local": str(dst),
            "size": data["size"],
            "action": "downloaded",
        }

    def _put_directory(self, clean: str) -> dict[str, Any]:
        name = clean.rsplit("/", 1)[-1]
        payload = {"name": name, "path": clean, "type": "directory"}
        return self._request("PUT", clean, json_data=payload) or {}

    def _ensure_dir(self, path: str) -> None:
        clean = str(path).strip("/")
        if not clean:
            return
        current = ""
        for part in clean.split("/"):
            current = f"{current}/{part}" if current else part
            if not self.exists(current):
                self._put_directory(current)

    def mkdir(self, path: str) -> dict[str, Any]:
        clean = str(path).strip("/")
        if not clean:
            raise FileOperationError("Chemin distant vide.")
        self._ensure_dir(clean)
        return {"name": clean.rsplit("/", 1)[-1], "path": clean, "type": "directory",
                "action": "mkdir"}

    def delete(self, path: str) -> dict[str, Any]:
        self._request("DELETE", path)
        return {"path": path, "action": "deleted"}

    def _copy_tree(self, src: str, dst: str) -> None:
        self._ensure_dir(dst)
        for entry in self.list_entries(src):
            child_src = f"{src}/{entry['name']}"
            child_dst = f"{dst}/{entry['name']}"
            if entry.get("type") == "directory":
                self._copy_tree(child_src, child_dst)
            else:
                data = self.read_bytes(child_src)
                self.write_bytes(child_dst, data["bytes"])

    def rename(self, old_path: str, new_path: str) -> dict[str, Any]:
        """Move a file or directory.

        Jupyter's contents API has no rename endpoint (POST only creates new
        untitled files), so this copies then deletes the source.
        """
        old_clean = str(old_path).strip("/")
        new_clean = str(new_path).strip("/")
        if not old_clean or not new_clean:
            raise FileOperationError("Chemins source/destination requis.")
        if old_clean == new_clean:
            return {"from": old_path, "to": new_path, "action": "moved"}
        if self.exists(new_clean):
            raise FileOperationError(f"La destination existe déjà: {new_path!r}")
        info = self._request("GET", old_clean, params={"content": "0"}) or {}
        if info.get("type") == "directory":
            self._copy_tree(old_clean, new_clean)
            self.delete(old_clean)
        else:
            data = self.read_bytes(old_clean)
            parent = new_clean.rsplit("/", 1)[0] if "/" in new_clean else ""
            if parent:
                self._ensure_dir(parent)
            self.write_bytes(new_clean, data["bytes"])
            self.delete(old_clean)
        return {"from": old_path, "to": new_path, "action": "moved"}

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _normalize_entry(entry: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": entry.get("name"),
            "path": entry.get("path"),
            "type": entry.get("type"),
            "mimetype": entry.get("mimetype"),
            "size": entry.get("size"),
            "last_modified": entry.get("last_modified"),
            "writable": entry.get("writable"),
            "format": entry.get("format"),
        }

    def list_entries(self, path: str = "") -> list[dict[str, Any]]:
        data = self.list_dir(path)
        if data.get("type") != "directory":
            raise FileOperationError(f"Pas un dossier: {path!r}")
        return [self._normalize_entry(e) for e in (data.get("content") or [])]
