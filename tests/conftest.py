"""Shared test utilities: a threaded fake HTTP backend."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import pytest


@dataclass
class CapturedRequest:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8")) if self.body else None

    def q(self, key: str) -> str | None:
        values = self.query.get(key)
        return values[0] if values else None


Response = tuple[int, Any] | tuple[int, Any, dict[str, str]]


class FakeBackend:
    """Tiny HTTP server whose behaviour is a Python function per test."""

    def __init__(self) -> None:
        self.requests: list[CapturedRequest] = []
        self.lock = threading.Lock()
        self._handler: Callable[[CapturedRequest], Response] = (
            lambda req: (404, {"error": "no handler"})
        )
        backend = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _handle(self) -> None:
                parsed = urlparse(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                req = CapturedRequest(
                    method=self.command,
                    path=parsed.path,
                    query=parse_qs(parsed.query),
                    headers={k.lower(): v for k, v in self.headers.items()},
                    body=body,
                )
                with backend.lock:
                    backend.requests.append(req)
                    handler = backend._handler
                try:
                    result = handler(req)
                    status, payload = result[0], result[1]
                    extra = result[2] if len(result) > 2 else {}
                except Exception as exc:  # surface handler bugs as HTTP 500
                    status, payload, extra = 500, {"error": f"{type(exc).__name__}: {exc}"}, {}
                if isinstance(payload, (dict, list)):
                    raw = json.dumps(payload).encode("utf-8")
                    ctype = "application/json"
                elif isinstance(payload, str):
                    raw = payload.encode("utf-8")
                    ctype = "text/plain; charset=utf-8"
                else:
                    raw = payload or b""
                    ctype = "application/octet-stream"
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                for key, value in extra.items():
                    self.send_header(key, value)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(raw)

            do_GET = _handle
            do_POST = _handle
            do_PUT = _handle
            do_DELETE = _handle
            do_PATCH = _handle

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def on(self, handler: Callable[[CapturedRequest], Response]) -> "FakeBackend":
        self._handler = handler
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def backend() -> FakeBackend:
    b = FakeBackend()
    try:
        yield b
    finally:
        b.stop()
