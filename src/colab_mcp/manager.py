"""Orchestration layer: sessions, executions (sync/async), files, system, Drive."""

from __future__ import annotations

import json
import logging
import re
import shlex
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from . import config, notebooks
from .auth import AuthManager
from .client import (
    ACCELERATOR_CATALOG,
    ColabClient,
    resolve_runtime_options,
)
from .contents import ContentsClient
from .errors import (
    APIError,
    AuthError,
    ColabMCPError,
    ExecutionError,
    ExecutionTimeoutError,
    FileOperationError,
    NoActiveSessionError,
    SessionNotFoundError,
)
from .runtime import ColabRuntime
from .store import SessionState, SettingsStore, StateStore

logger = logging.getLogger(__name__)

_PKG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-\[\],<>=!~@/]*$")
_SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,40}$")

_GLOB_SCRIPT = """
import glob as _glob, json as _json
print("__COLAB_GLOB__" + _json.dumps(_glob.glob({pattern!r}, recursive=True)))
"""

_SYSINFO_SCRIPT = r"""
import json as _json, os as _os, platform as _platform, shutil as _shutil, socket as _socket, subprocess as _sp
_info = {
    "python": _platform.python_version(),
    "platform": _platform.platform(),
    "hostname": _socket.gethostname(),
    "cpu_count": _os.cpu_count(),
    "cwd": _os.getcwd(),
    "cuda_visible_devices": _os.environ.get("CUDA_VISIBLE_DEVICES"),
}
try:
    with open("/proc/meminfo") as _f:
        _mem = {}
        for _line in _f:
            if ":" in _line:
                _k, _v = _line.split(":", 1)
                _mem[_k.strip()] = int(_v.strip().split()[0]) * 1024
        _info["memory_total_bytes"] = _mem.get("MemTotal")
        _info["memory_available_bytes"] = _mem.get("MemAvailable")
except Exception as _e:
    _info["memory_error"] = str(_e)
try:
    _du = _shutil.disk_usage("/content" if _os.path.isdir("/content") else "/")
    _info["disk_total_bytes"], _info["disk_used_bytes"], _info["disk_free_bytes"] = _du.total, _du.used, _du.free
except Exception as _e:
    _info["disk_error"] = str(_e)
try:
    _out = _sp.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15,
    )
    _gpus = []
    if _out.returncode == 0:
        for _line in _out.stdout.strip().splitlines():
            _parts = [p.strip() for p in _line.split(",")]
            if len(_parts) >= 8:
                _gpus.append({
                    "index": int(_parts[0]), "name": _parts[1],
                    "memory_total_mb": float(_parts[2]), "memory_used_mb": float(_parts[3]),
                    "memory_free_mb": float(_parts[4]), "utilization_gpu_pct": float(_parts[5]),
                    "temperature_c": float(_parts[6]), "driver_version": _parts[7],
                })
    _info["gpus"] = _gpus
    _info["nvidia_smi"] = _out.returncode == 0
except Exception as _e:
    _info["gpus"] = []
    _info["nvidia_smi"] = False
    _info["gpu_error"] = str(_e)
print("__COLAB_SYSINFO__" + _json.dumps(_info))
"""


def _tail(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[-limit:], True


def summarize_outputs(
    outputs: list[dict[str, Any]],
    *,
    include_images: bool = False,
    max_chars: int = config.MAX_OUTPUT_CHARS,
) -> dict[str, Any]:
    """Turn raw kernel outputs into a compact, size-bounded summary."""
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    result_text: str | None = None
    images: list[dict[str, str]] = []
    display_texts: list[str] = []
    data_keys: set[str] = set()
    errors: list[dict[str, Any]] = []
    truncated = False

    for out in outputs:
        otype = out.get("output_type")
        if otype == "stream":
            text = out.get("text", "") or ""
            if out.get("name") == "stderr":
                stderr_parts.append(text)
            else:
                stdout_parts.append(text)
        elif otype in ("execute_result", "display_data"):
            data = out.get("data") or {}
            for key in data:
                data_keys.add(key)
            plain = data.get("text/plain")
            if otype == "execute_result" and plain is not None:
                result_text = plain if isinstance(plain, str) else "".join(plain)
            elif plain is not None and otype == "display_data":
                display_texts.append(plain if isinstance(plain, str) else "".join(plain))
            for mime in ("image/png", "image/jpeg"):
                if mime in data:
                    payload = data[mime]
                    if isinstance(payload, list):
                        payload = "".join(payload)
                    if include_images:
                        images.append({"mime": mime, "data": payload})
                    else:
                        images.append({"mime": mime, "data": f"<{len(payload)} chars base64 omis>"})
        elif otype == "error":
            errors.append({
                "ename": out.get("ename", "Error"),
                "evalue": out.get("evalue", ""),
                "traceback": [str(t) for t in (out.get("traceback") or [])],
            })

    stdout, t1 = _tail("".join(stdout_parts), max_chars)
    stderr, t2 = _tail("".join(stderr_parts), max_chars)
    truncated = t1 or t2
    if result_text is not None:
        result_text, t3 = _tail(result_text, max_chars)
        truncated = truncated or t3

    summary: dict[str, Any] = {
        "stdout": stdout,
        "stderr": stderr,
        "result": result_text,
        "display_texts": display_texts,
        "data_keys": sorted(data_keys),
        "images": images,
        "errors": errors,
        "truncated": truncated,
    }
    return summary


def _parse_propagation_response(resp: requests.Response) -> dict[str, Any]:
    text = getattr(resp, "text", "") or ""
    for candidate in (text, text.split("\n", 1)[-1], text.rsplit("\n", 1)[-1]):
        candidate = candidate.strip()
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return {}


@dataclass
class ExecutionJob:
    id: str
    session: str
    code: str
    status: str = "running"
    outputs: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    thread: threading.Thread | None = None


class ColabManager:
    """High-level API used by the MCP tools (and directly by the test-suite)."""

    def __init__(
        self,
        auth: AuthManager | None = None,
        store: StateStore | None = None,
        settings: SettingsStore | None = None,
        client_factory: Callable[[], Any] | None = None,
        runtime_factory: Callable[..., Any] | None = None,
        contents_factory: Callable[[str, str], Any] | None = None,
    ):
        self.auth = auth or AuthManager()
        self.store = store or StateStore()
        self.settings = settings or SettingsStore()
        self._client_factory = client_factory or (
            lambda: ColabClient(self.auth.authorized_session)
        )
        self._runtime_factory = runtime_factory or (lambda **kw: ColabRuntime(**kw))
        self._contents_factory = contents_factory or (
            lambda url, token: ContentsClient(url, token)
        )
        self._client: Any = None
        self._runtimes: dict[str, Any] = {}
        self._runtime_lock = threading.RLock()
        self._exec_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._jobs: "OrderedDict[str, ExecutionJob]" = OrderedDict()
        self._jobs_lock = threading.Lock()
        self._drive_auth_urls: dict[str, str] = {}
        # Pending consent tickets: {session: {token, auth_url, created_at}}.
        # Kept across calls so that "approve the link, then call again" works
        # without minting a new ticket (which would discard the approval).
        self._drive_pending: dict[str, dict[str, Any]] = {}

    # ---------------------------------------------------------------- client
    @property
    def client(self):
        if self._client is None:
            self._client = self._client_factory()
        return self._client

    def reset_client(self) -> None:
        self._client = None
        with self._runtime_lock:
            self._runtimes.clear()

    # ------------------------------------------------------------- sessions
    def _lock_for(self, endpoint: str) -> threading.Lock:
        with self._locks_guard:
            return self._exec_locks.setdefault(endpoint, threading.Lock())

    def _default_name(self) -> str | None:
        return self.settings.load().default_session

    def _set_default(self, name: str | None) -> None:
        settings = self.settings.load()
        settings.default_session = name
        self.settings.save(settings)

    def resolve_name(self, name: str | None = None) -> str:
        if name:
            return name
        sessions = self.store.list()
        if not sessions:
            raise NoActiveSessionError(
                "Aucune session Colab active. Créez-en une avec `colab_runtime_assign`."
            )
        default = self._default_name()
        if default and default in sessions:
            return default
        if len(sessions) == 1:
            return next(iter(sessions))
        raise NoActiveSessionError(
            f"Plusieurs sessions actives ({', '.join(sorted(sessions))}); "
            "précisez le paramètre `session`."
        )

    def _refresh_from_server(self, state: SessionState) -> SessionState:
        assignments = self.client.list_assignments()
        match = next((a for a in assignments if a.endpoint == state.endpoint), None)
        if match is None:
            self.store.remove(state.name)
            if self._default_name() == state.name:
                self._set_default(None)
            raise SessionNotFoundError(
                f"La session '{state.name}' n'existe plus côté Colab (VM expirée ou arrêtée)."
            )
        updated = self.store.update(
            state.name,
            token=match.token,
            url=match.url,
            token_expires_at=match.expires_at,
            variant=match.variant,
            accelerator=match.accelerator,
            machine_shape=match.machine_shape,
        )
        rt = self._runtimes.get(state.endpoint)
        if rt is not None and getattr(rt, "_kernel_client", None) is None:
            rt.token = match.token
            rt.url = match.url
        return updated or state

    def get_session(self, name: str | None = None, auto_refresh: bool = True) -> SessionState:
        resolved = self.resolve_name(name)
        state = self.store.get(resolved)
        if state is None:
            raise SessionNotFoundError(f"Session '{resolved}' introuvable.")
        if auto_refresh and state.is_token_expiring():
            state = self._refresh_from_server(state)
        self.store.update(resolved, last_used_at=datetime.now(timezone.utc))
        return state

    @staticmethod
    def session_dict(state: SessionState) -> dict[str, Any]:
        return {
            "name": state.name,
            "endpoint": state.endpoint,
            "accelerator": state.accelerator,
            "variant": state.variant,
            "machine_shape": state.machine_shape,
            "url": state.url,
            "token_expires_at": state.token_expires_at.isoformat() if state.token_expires_at else None,
            "kernel_id": state.kernel_id,
            "session_id": state.session_id,
            "created_at": state.created_at.isoformat(),
            "last_used_at": state.last_used_at.isoformat() if state.last_used_at else None,
            "running": state.running,
            "notebook_url": ColabClient.notebook_url(state.endpoint),
        }

    def accelerators(self) -> list[dict[str, Any]]:
        return ACCELERATOR_CATALOG

    def assign(
        self,
        name: str | None = None,
        accelerator: str = "T4",
        high_mem: bool = False,
        reuse_existing: bool = True,
        set_default: bool = True,
    ) -> dict[str, Any]:
        # Fail fast with a clear auth error before allocating anything.
        self.auth.credentials()
        name = name or f"colab-{uuid.uuid4().hex[:6]}"
        if not _SESSION_NAME_RE.match(name):
            raise ColabMCPError(
                "Nom de session invalide (lettres/chiffres/._-, 1 à 41 caractères)."
            )
        existing = self.store.get(name)
        if existing is not None and reuse_existing:
            try:
                state = self.get_session(name)
                return {"status": "existing", "session": self.session_dict(state)}
            except SessionNotFoundError:
                pass
        elif existing is not None:
            raise ColabMCPError(f"La session '{name}' existe déjà. Utilisez un autre nom ou arrêtez-la.")

        variant, acc, shape = resolve_runtime_options(accelerator, high_mem)
        info = self.client.assign(
            notebook_hash=uuid.uuid4(), variant=variant, accelerator=acc, shape=shape
        )
        state = SessionState(
            name=name,
            endpoint=info.endpoint,
            url=info.url,
            token=info.token,
            token_expires_at=info.expires_at,
            variant=info.variant,
            accelerator=info.accelerator,
            machine_shape=info.machine_shape,
        )
        self.store.add(state)
        if set_default or self._default_name() is None:
            self._set_default(name)
        return {"status": "created", "session": self.session_dict(state)}

    def sync_sessions(self) -> tuple[dict[str, SessionState], list[Any]]:
        assignments = self.client.list_assignments()
        by_endpoint = {a.endpoint: a for a in assignments}
        default = self._default_name()
        for name, state in list(self.store.list().items()):
            match = by_endpoint.get(state.endpoint)
            if match is None:
                self.store.remove(name)
                if default == name:
                    self._set_default(None)
                continue
            if (
                match.token != state.token
                or match.url != state.url
                or match.expires_at != state.token_expires_at
            ):
                self.store.update(
                    name,
                    token=match.token,
                    url=match.url,
                    token_expires_at=match.expires_at,
                    variant=match.variant,
                    accelerator=match.accelerator,
                    machine_shape=match.machine_shape,
                )
        return self.store.list(), assignments

    def list_sessions(self, sync: bool = True) -> dict[str, Any]:
        assignments: list[Any] = []
        sync_error: str | None = None
        if sync:
            try:
                _, assignments = self.sync_sessions()
            except AuthError as exc:
                sync_error = str(exc)
            except APIError as exc:
                sync_error = str(exc)
        local = self.store.list()
        known = {s.endpoint for s in local.values()}
        return {
            "default": self._default_name(),
            "sessions": [self.session_dict(s) for s in local.values()],
            "server_assignments": [
                {
                    **a.to_dict(),
                    "tracked": a.endpoint in known,
                    "name": next((s.name for s in local.values() if s.endpoint == a.endpoint), None),
                }
                for a in assignments
            ],
            "sync_error": sync_error,
        }

    def status(self, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        info = self.session_dict(state)
        rt = self._runtimes.get(state.endpoint)
        if rt is not None:
            info["connected"] = getattr(rt, "_kernel_client", None) is not None
            info["kernel_id_live"] = getattr(rt, "kernel_id", None) or state.kernel_id
        else:
            info["connected"] = False
        return info

    def set_default_session(self, name: str) -> dict[str, Any]:
        if self.store.get(name) is None:
            raise SessionNotFoundError(f"Session '{name}' introuvable.")
        self._set_default(name)
        return {"default_session": name}

    def stop(self, name: str | None = None, all_sessions: bool = False) -> dict[str, Any]:
        stopped: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        if all_sessions:
            local: dict[str, SessionState] = {}
            assignments: list[Any] = []
            try:
                local, assignments = self.sync_sessions()
            except (AuthError, APIError) as exc:
                raise ColabMCPError(f"Impossible de synchroniser les sessions: {exc}") from exc
            for s in list(local.values()):
                try:
                    self._stop_one(s)
                    stopped.append({"name": s.name, "endpoint": s.endpoint})
                except Exception as exc:
                    errors.append({"name": s.name, "error": str(exc)})
            for a in assignments:
                if any(x["endpoint"] == a.endpoint for x in stopped):
                    continue
                try:
                    self.client.unassign(a.endpoint)
                    stopped.append({"name": None, "endpoint": a.endpoint})
                except Exception as exc:
                    errors.append({"endpoint": a.endpoint, "error": str(exc)})
            self._set_default(None)
            return {"stopped": stopped, "errors": errors}

        resolved = self.resolve_name(name)
        state = self.store.get(resolved)
        if state is not None:
            self._stop_one(state)
            stopped.append({"name": state.name, "endpoint": state.endpoint})
        else:
            # Allow stopping an orphan server-side assignment by endpoint.
            assignments = self.client.list_assignments()
            if any(a.endpoint == resolved for a in assignments):
                self.client.unassign(resolved)
                stopped.append({"name": None, "endpoint": resolved})
            else:
                raise SessionNotFoundError(f"Session '{resolved}' introuvable.")
        return {"stopped": stopped, "errors": errors}

    def _stop_one(self, state: SessionState) -> None:
        rt = self._runtimes.pop(state.endpoint, None)
        if rt is not None:
            try:
                rt.close(shutdown_kernel=False)
            except Exception:
                logger.debug("Erreur fermeture runtime", exc_info=True)
        try:
            self.client.unassign(state.endpoint)
        except APIError as exc:
            if exc.status_code not in (404, 410):
                raise
        self.store.remove(state.name)
        self._drive_auth_urls.pop(state.name, None)
        self._drive_pending.pop(state.name, None)
        if self._default_name() == state.name:
            self._set_default(None)

    # ------------------------------------------------------------- runtime
    def _drop_runtime(self, endpoint: str, rt: Any) -> None:
        """Forget ``rt`` and close its channels (never fails the caller)."""
        with self._runtime_lock:
            if self._runtimes.get(endpoint) is rt:
                self._runtimes.pop(endpoint, None)
        if rt is None:
            return
        try:
            rt.close()
        except Exception as exc:  # a dead socket often throws on close
            logger.debug("Fermeture du runtime %s impossible: %s", endpoint, exc)

    def _get_runtime(self, state: SessionState):
        with self._runtime_lock:
            rt = self._runtimes.get(state.endpoint)
            if rt is not None:
                # A runtime whose websocket closed would make every later call
                # hang until the idle timeout: drop it and reconnect.  Custom
                # runtimes without ``is_alive`` are assumed healthy.
                alive = getattr(rt, "is_alive", None)
                if callable(alive) and not alive():
                    logger.warning(
                        "Runtime %s injoignable (socket fermé): reconnexion.",
                        state.endpoint,
                    )
                    self._drop_runtime(state.endpoint, rt)
                    rt = None
                else:
                    if getattr(rt, "_kernel_client", None) is None:
                        rt.url = state.url
                        rt.token = state.token
                    return rt

            def on_kernel(kid: str) -> None:
                self.store.update(state.name, kernel_id=kid)

            def on_session(sid: str) -> None:
                self.store.update(state.name, session_id=sid)

            rt = self._runtime_factory(
                url=state.url,
                token=state.token,
                kernel_id=state.kernel_id,
                on_kernel_started=on_kernel,
                on_session_started=on_session,
            )
            self._runtimes[state.endpoint] = rt
            return rt

    def execute(
        self,
        name: str | None = None,
        code: str = "",
        timeout: float | None = None,
        on_output: Callable[[dict[str, Any]], None] | None = None,
        allow_stdin: bool = False,
        _attempt: int = 0,
    ) -> dict[str, Any]:
        if timeout is None:
            timeout = config.KERNEL_IDLE_TIMEOUT
        state = self.get_session(name)
        try:
            return self._execute_once(state, code, timeout, on_output, allow_stdin)
        except ExecutionError as exc:
            self._drop_runtime(state.endpoint, self._runtimes.get(state.endpoint))
            # Colab stops idle kernels and leaves the websocket open: the cell
            # never reached the kernel, so replaying it once on a fresh kernel
            # is safe (and is what makes a server feel alive after a pause).
            if getattr(exc, "kernel_never_started", False) and _attempt < 1:
                logger.warning(
                    "Kernel disparu avant réception de la cellule: "
                    "reconnexion et nouvel essai."
                )
                result = self.execute(
                    name=state.name, code=code, timeout=timeout,
                    on_output=on_output, allow_stdin=allow_stdin,
                    _attempt=_attempt + 1,
                )
                # The replay ran on a brand-new kernel: every variable and
                # import from earlier cells is gone, the caller must know.
                result["kernel_restarted"] = True
                return result
            raise

    def _execute_once(
        self,
        state: SessionState,
        code: str,
        timeout: float,
        on_output: Callable[[dict[str, Any]], None] | None,
        allow_stdin: bool,
    ) -> dict[str, Any]:
        lock = self._lock_for(state.endpoint)
        with lock:
            rt = self._get_runtime(state)
            self.store.update(state.name, running="execute",
                              last_used_at=datetime.now(timezone.utc))
            try:
                return rt.execute(code, timeout=timeout, on_output=on_output,
                                  allow_stdin=allow_stdin)
            except ExecutionTimeoutError:
                # A timeout normally leaves the kernel busy with a long cell:
                # keep the connection, but forget it if the socket died.
                alive = getattr(rt, "is_alive", None)
                if callable(alive) and not alive():
                    self._drop_runtime(state.endpoint, rt)
                raise
            except ExecutionError:
                # Transport loss (socket closed / listener died).  The cell is
                # deliberately *not* replayed here: whether it ran is unknown.
                # Dropping the runtime makes the next call connect cleanly.
                self._drop_runtime(state.endpoint, rt)
                raise
            finally:
                self.store.update(state.name, running=None)

    def execute_tool(self, name: str | None = None, code: str = "",
                     timeout: float | None = None, include_images: bool = False) -> dict[str, Any]:
        result = self.execute(name, code, timeout=timeout)
        summary = summarize_outputs(result["outputs"], include_images=include_images)
        return {
            "status": result["status"],
            "execution_count": result.get("execution_count"),
            "duration_seconds": result.get("duration"),
            "session": self.resolve_name(name),
            "kernel_restarted": result.get("kernel_restarted", False),
            **summary,
        }

    # ---------------------------------------------------------- async jobs
    def execute_async(self, name: str | None = None, code: str = "",
                      timeout: float | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        job = ExecutionJob(
            id="exec_" + uuid.uuid4().hex[:12], session=state.name, code=code
        )

        def run() -> None:
            def on_output(out: dict[str, Any]) -> None:
                with self._jobs_lock:
                    job.outputs.append(out)

            try:
                res = self.execute(state.name, code, timeout=timeout, on_output=on_output)
                with self._jobs_lock:
                    job.result = res
                    job.status = "error" if res.get("status") == "error" else "done"
                    job.finished_at = time.time()
            except ExecutionTimeoutError as exc:
                with self._jobs_lock:
                    job.status = "timeout"
                    job.error = str(exc)
                    job.finished_at = time.time()
            except Exception as exc:  # keep the job observable
                with self._jobs_lock:
                    job.status = "error"
                    job.error = str(exc)
                    job.finished_at = time.time()

        with self._jobs_lock:
            self._jobs[job.id] = job
            while len(self._jobs) > config.MAX_RETAINED_JOBS:
                self._jobs.popitem(last=False)
        job.thread = threading.Thread(target=run, daemon=True, name=f"colab-{job.id}")
        job.thread.start()
        return self.job_dict(job)

    def _get_job(self, job_id: str) -> ExecutionJob:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise ColabMCPError(f"Job d'exécution inconnu: {job_id}")
        return job

    def job_dict(self, job: ExecutionJob) -> dict[str, Any]:
        with self._jobs_lock:
            outputs = list(job.result["outputs"]) if job.result else list(job.outputs)
            payload: dict[str, Any] = {
                "job_id": job.id,
                "session": job.session,
                "status": job.status,
                "started_at": job.started_at,
                "finished_at": job.finished_at,
                "output_count": len(outputs),
                "error": job.error,
            }
            if job.result is not None:
                payload["result"] = {
                    "status": job.result.get("status"),
                    "execution_count": job.result.get("execution_count"),
                    "duration_seconds": job.result.get("duration"),
                    **summarize_outputs(job.result.get("outputs", [])),
                }
        return payload

    def get_execution(self, job_id: str, cursor: int = 0,
                      include_images: bool = False) -> dict[str, Any]:
        job = self._get_job(job_id)
        payload = self.job_dict(job)
        with self._jobs_lock:
            outputs = list(job.result["outputs"]) if job.result else list(job.outputs)
        total = len(outputs)
        cursor = max(0, min(int(cursor or 0), total))
        new_outputs = outputs[cursor:]
        payload["outputs"] = [
            summarize_outputs([out], include_images=include_images) for out in new_outputs
        ]
        payload["cursor"] = cursor
        payload["next_cursor"] = total
        payload["has_more"] = False
        return payload

    def list_executions(self) -> list[dict[str, Any]]:
        with self._jobs_lock:
            jobs = list(self._jobs.values())
        return [
            {
                "job_id": j.id,
                "session": j.session,
                "status": j.status,
                "started_at": j.started_at,
                "finished_at": j.finished_at,
                "output_count": len(j.result["outputs"]) if j.result else len(j.outputs),
            }
            for j in jobs
        ]

    def wait_execution(self, job_id: str, timeout: float = 60.0) -> dict[str, Any]:
        job = self._get_job(job_id)
        if job.thread is not None:
            job.thread.join(timeout=timeout)
        return self.job_dict(job)

    def interrupt(self, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        rt = self._runtimes.get(state.endpoint)
        if rt is None or getattr(rt, "_kernel_client", None) is None:
            raise ColabMCPError(
                f"Aucune connexion kernel active pour la session '{state.name}'."
            )
        rt.interrupt()
        return {"status": "interrupt_sent", "session": state.name}

    def restart_kernel(self, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        rt = self._get_runtime(state)
        rt.restart()
        return {
            "status": "restarted",
            "session": state.name,
            "kernel_id": getattr(rt, "kernel_id", None) or state.kernel_id,
        }

    def kernel_info(self, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        rt = self._get_runtime(state)
        rt.kernel_client  # connect (starts a kernel if none exists)
        model = None
        kernels: list[dict[str, Any]] = []
        try:
            model = rt.refresh_kernel_model()
        except Exception as exc:
            model = {"error": str(exc)}
        try:
            kernels = rt.list_kernels()
        except Exception:
            pass
        return {
            "session": state.name,
            "kernel_id": getattr(rt, "kernel_id", None) or state.kernel_id,
            "model": model,
            "kernels": kernels,
        }

    def keepalive(self, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        state = self._refresh_from_server(state)
        rt = self._get_runtime(state)
        res = rt.execute("pass", timeout=60, silent=True)
        return {
            "status": "ok" if res.get("status") == "ok" else res.get("status"),
            "session": state.name,
            "token_expires_at": state.token_expires_at.isoformat() if state.token_expires_at else None,
            "kernel_id": getattr(rt, "kernel_id", None),
        }

    def usage(self) -> dict[str, Any]:
        return {"ccu": self.client.ccu_info()}

    # --------------------------------------------------------------- files
    def _contents(self, state: SessionState) -> ContentsClient:
        return self._contents_factory(state.url, state.token)

    def fs_ls(self, path: str = "", name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        entries = self._contents(state).list_entries(path)
        return {"session": state.name, "path": path or "/", "count": len(entries), "entries": entries}

    def fs_read(self, path: str, name: str | None = None, max_bytes: int = 2_000_000) -> dict[str, Any]:
        state = self.get_session(name)
        data = self._contents(state).read_bytes(path)
        raw: bytes = data["bytes"]
        truncated = len(raw) > max_bytes
        raw = raw[:max_bytes]
        try:
            content = raw.decode("utf-8")
            encoding = "utf-8"
        except UnicodeDecodeError:
            import base64

            content = base64.b64encode(raw).decode("ascii")
            encoding = "base64"
        return {
            "session": state.name,
            "path": data.get("path") or path,
            "name": data.get("name"),
            "mimetype": data.get("mimetype"),
            "size": data["size"],
            "encoding": encoding,
            "content": content,
            "truncated": truncated,
        }

    def fs_write(self, path: str, content: str, name: str | None = None,
                 encoding: str = "utf-8") -> dict[str, Any]:
        import base64

        state = self.get_session(name)
        raw = base64.b64decode(content) if encoding == "base64" else content.encode("utf-8")
        entry = self._contents(state).write_bytes(path, raw)
        return {
            "session": state.name,
            "path": path,
            "size": len(raw),
            "action": "written",
            "entry": ContentsClient._normalize_entry(entry),
        }

    def fs_upload(self, local_path: str, remote_path: str, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        result = self._contents(state).upload(local_path, remote_path)
        result["session"] = state.name
        return result

    def fs_download(self, remote_path: str, local_path: str, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        result = self._contents(state).download(remote_path, local_path)
        result["session"] = state.name
        return result

    def fs_delete(self, path: str, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        result = self._contents(state).delete(path)
        result["session"] = state.name
        return result

    def fs_mkdir(self, path: str, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        result = self._contents(state).mkdir(path)
        return {"session": state.name, "path": path, "action": "mkdir", "entry": result}

    def fs_move(self, old_path: str, new_path: str, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        result = self._contents(state).rename(old_path, new_path)
        result["session"] = state.name
        return result

    def fs_exists(self, path: str, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        return {"session": state.name, "path": path, "exists": self._contents(state).exists(path)}

    def fs_glob(self, pattern: str, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        res = self.execute(state.name, _GLOB_SCRIPT.format(pattern=pattern), timeout=60)
        summary = summarize_outputs(res["outputs"])
        stdout = summary["stdout"]
        marker = "__COLAB_GLOB__"
        if marker not in stdout:
            raise FileOperationError(f"Glob échoué: {summary['stderr'] or stdout[:500]}")
        raw = stdout.split(marker, 1)[1].strip().splitlines()[0]
        return {"session": state.name, "pattern": pattern, "matches": json.loads(raw)}

    # --------------------------------------------------------------- shell
    def shell(self, command: str, name: str | None = None, timeout: float = 300.0) -> dict[str, Any]:
        state = self.get_session(name)
        wrapper = (
            "import subprocess, sys\n"
            f"_cmd = {command!r}\n"
            "_p = subprocess.run(_cmd, shell=True, capture_output=True, text=True)\n"
            "sys.stdout.write(_p.stdout)\n"
            "sys.stderr.write(_p.stderr)\n"
            "print('__COLAB_EXIT_CODE__=' + str(_p.returncode))\n"
        )
        res = self.execute(state.name, wrapper, timeout=timeout)
        summary = summarize_outputs(res["outputs"])
        stdout = summary["stdout"]
        marker = "__COLAB_EXIT_CODE__="
        exit_code = None
        if marker in stdout:
            before, after = stdout.rsplit(marker, 1)
            stdout = before
            try:
                exit_code = int(after.strip().splitlines()[0])
            except ValueError:
                exit_code = None
        return {
            "session": state.name,
            "command": command,
            "stdout": stdout,
            "stderr": summary["stderr"],
            "exit_code": exit_code,
            "status": "ok" if exit_code == 0 else "error",
        }

    # -------------------------------------------------------------- system
    def system_info(self, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        res = self.execute(state.name, _SYSINFO_SCRIPT, timeout=120)
        summary = summarize_outputs(res["outputs"])
        stdout = summary["stdout"]
        marker = "__COLAB_SYSINFO__"
        if marker not in stdout:
            raise ColabMCPError(f"system_info échoué: {summary['stderr'] or stdout[:500]}")
        raw = stdout.split(marker, 1)[1].strip().splitlines()[0]
        return {"session": state.name, **json.loads(raw)}

    def gpu_info(self, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        info = self.system_info(state.name)
        return {"session": state.name, "gpus": info.get("gpus", []),
                "nvidia_smi": info.get("nvidia_smi", False),
                "cuda_visible_devices": info.get("cuda_visible_devices")}

    def pip_install(self, packages: list[str], name: str | None = None,
                    upgrade: bool = False) -> dict[str, Any]:
        state = self.get_session(name)
        if not packages:
            raise ColabMCPError("Aucun paquet fourni.")
        clean: list[str] = []
        for pkg in packages:
            pkg = (pkg or "").strip()
            if not pkg:
                continue
            if not _PKG_RE.match(pkg):
                raise ColabMCPError(f"Nom de paquet invalide: {pkg!r}")
            clean.append(shlex.quote(pkg))
        if not clean:
            raise ColabMCPError("Aucun paquet valide fourni.")
        cmd = "%pip install " + ("--upgrade " if upgrade else "") + " ".join(clean)
        res = self.execute(state.name, cmd, timeout=900)
        summary = summarize_outputs(res["outputs"])
        ok = res.get("status") == "ok" and not summary["errors"]
        return {
            "session": state.name,
            "status": "ok" if ok else "error",
            "command": cmd,
            "stdout_tail": summary["stdout"][-4000:],
            "stderr_tail": summary["stderr"][-4000:],
            "errors": summary["errors"],
        }

    def pip_list(self, name: str | None = None) -> dict[str, Any]:
        state = self.get_session(name)
        code = (
            "import json as _j, subprocess as _sp, sys as _s\n"
            "_out = _sp.check_output([_s.executable, '-m', 'pip', 'list', '--format=json']).decode()\n"
            "print('__COLAB_PIP__' + _out.replace('\\n', ' '))\n"
        )
        res = self.execute(state.name, code, timeout=120)
        summary = summarize_outputs(res["outputs"])
        stdout = summary["stdout"]
        marker = "__COLAB_PIP__"
        if marker not in stdout:
            raise ColabMCPError(f"pip_list échoué: {summary['stderr'] or stdout[:500]}")
        packages = json.loads(stdout.split(marker, 1)[1].strip())
        return {"session": state.name, "count": len(packages), "packages": packages}

    # ------------------------------------------------------------ notebooks
    def notebook_create(self, path: str, cells: list[dict[str, Any]] | None = None,
                        overwrite: bool = False) -> dict[str, Any]:
        return notebooks.create_notebook(path, cells=cells, overwrite=overwrite)

    def notebook_read(self, path: str) -> dict[str, Any]:
        return notebooks.summarize(path)

    def notebook_add_cell(self, path: str, source: str, cell_type: str = "code",
                          index: int | None = None) -> dict[str, Any]:
        return notebooks.add_cell(path, source, cell_type=cell_type, index=index)

    def notebook_edit_cell(self, path: str, index: int, source: str | None = None,
                           cell_type: str | None = None) -> dict[str, Any]:
        return notebooks.edit_cell(path, index, source=source, cell_type=cell_type)

    def notebook_delete_cell(self, path: str, index: int) -> dict[str, Any]:
        return notebooks.delete_cell(path, index)

    def notebook_move_cell(self, path: str, from_index: int, to_index: int) -> dict[str, Any]:
        return notebooks.move_cell(path, from_index, to_index)

    def notebook_export(self, path: str, output_path: str | None = None) -> dict[str, Any]:
        return notebooks.export_script(path, output_path)

    def notebook_run(
        self,
        path: str,
        name: str | None = None,
        cell_indices: list[int] | None = None,
        timeout: float | None = None,
        stop_on_error: bool = True,
        save_outputs: bool = True,
    ) -> dict[str, Any]:
        nb = notebooks.load_notebook(path)
        if cell_indices is None:
            indices = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
        else:
            indices = list(cell_indices)
        results: list[dict[str, Any]] = []
        overall = "ok"
        for idx in indices:
            if idx < 0 or idx >= len(nb.cells):
                results.append({"index": idx, "status": "error", "error": "index hors limites"})
                overall = "error"
                if stop_on_error:
                    break
                continue
            cell = nb.cells[idx]
            if cell.cell_type != "code":
                results.append({"index": idx, "status": "skipped", "reason": "cellule non-code"})
                continue
            src = notebooks.cell_source(cell)
            res = self.execute(name, src, timeout=timeout)
            nb.cells[idx].outputs = notebooks.runtime_outputs_to_nb(res["outputs"])
            nb.cells[idx].execution_count = res.get("execution_count")
            summary = summarize_outputs(res["outputs"])
            results.append({
                "index": idx,
                "status": res["status"],
                "execution_count": res.get("execution_count"),
                "duration_seconds": res.get("duration"),
                "summary": summary,
            })
            if res["status"] == "error":
                overall = "error"
                if stop_on_error:
                    break
        saved = False
        if save_outputs:
            notebooks.save_notebook(path, nb)
            saved = True
        return {"path": str(Path(path).expanduser().resolve()), "status": overall,
                "cells": results, "saved": saved}

    # ----------------------------------------------------------------- drive
    def _send_colab_reply(self, wsclient: Any, deserialize_msg: dict[str, Any], msg_id: Any) -> None:
        reply = wsclient.session.msg(
            "input_reply",
            {"value": {"type": "colab_reply", "colab_msg_id": msg_id}},
        )
        if "header" in deserialize_msg:
            reply["parent_header"] = deserialize_msg["header"]
        logger.debug("Drive colab_reply: %s",
                     json.dumps(reply, ensure_ascii=False, default=str)[:800])
        wsclient.stdin_channel.send(reply)

    def _propagate_drive_credentials(
        self,
        state: SessionState,
        *,
        wait_seconds: float = 0.0,
        open_browser: bool = True,
        poll_interval: float | None = None,
        opener: Callable[[str], Any] | None = None,
        keepalive: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        """Propagate Drive credentials into the runtime, waiting for consent.

        Mirrors ``google-colab-cli``: GET a propagation token, POST a dry run,
        and if Google asks for consent, keep the kernel call pending while the
        user approves in the browser.  The same token is reused for the final
        (non-dry-run) propagation so the approval stays valid.  Colab reclaims
        runtimes that lose their websocket, hence the in-call wait.

        Important: every ``dryrun=true`` POST mints a *new* consent ticket
        (fresh ``state`` token in ``unauthorized_redirect_uri``), which
        invalidates the link the user is currently approving.  The dry run is
        therefore issued exactly once; the consent wait polls ``dryrun=false``
        instead, which returns 4xx until the ticket is granted and 200 once the
        credentials are actually propagated.
        """
        url = f"{config.COLAB_DOMAIN}/tun/m/credentials-propagation/{state.endpoint}"
        params = {
            "authuser": "0",
            "authtype": "dfs_ephemeral",
            "version": "2",
            "dryrun": "true",
            "propagate": "true",
            "record": "false",
        }
        sess = self.auth.authorized_session()

        # A previous call may have returned ``auth_required``.  If the user
        # approved that link in the meantime, the ticket we stored is already
        # valid: propagate with it instead of minting a new one (a new ticket
        # would silently discard the approval the user just granted).
        resume = self._drive_pending.get(state.name)
        if resume:
            age = time.time() - float(resume.get("created_at") or 0)
            if age <= config.DRIVE_CONSENT_TTL:
                try:
                    resp = sess.post(
                        url,
                        params=dict(params, dryrun="false"),
                        headers={"x-goog-colab-token": resume["token"]},
                        timeout=120,
                        files={"file_id": (None, "empty.ipynb")},
                    )
                    data = _parse_propagation_response(resp)
                except requests.RequestException:
                    logger.debug("Reprise de propagation Drive échouée", exc_info=True)
                    resp, data = None, {}
                if resp is not None and resp.status_code == 200 and data.get("success") is not False:
                    self._drive_pending.pop(state.name, None)
                    self._drive_auth_urls.pop(state.name, None)
                    return {"ok": True, "resumed": True}
            self._drive_pending.pop(state.name, None)

        resp = sess.get(url, params=params, timeout=60)
        data = _parse_propagation_response(resp)
        token = data.get("token") if resp.status_code == 200 else None
        if not token:
            return {"ok": False, "status": resp.status_code,
                    "error": data.get("error") or data.get("message") or "propagation refusée"}

        headers = {"x-goog-colab-token": token}
        files = {"file_id": (None, "empty.ipynb")}
        resp = sess.post(url, params=params, headers=headers, timeout=120, files=files)
        data = _parse_propagation_response(resp)
        approved = bool(data.get("success"))
        if not approved:
            uri = data.get("unauthorized_redirect_uri")
            if not uri:
                return {"ok": False, "status": resp.status_code,
                        "error": data.get("error") or data.get("message")
                        or "autorisation Drive requise"}
            self._drive_auth_urls[state.name] = uri
            self._drive_pending[state.name] = {
                "token": token,
                "auth_url": uri,
                "created_at": time.time(),
            }
            opened = False
            if open_browser:
                try:
                    (opener or webbrowser.open)(uri)
                    opened = True
                except Exception:
                    logger.debug("Ouverture du navigateur impossible", exc_info=True)
            pending = {
                "ok": False,
                "status": "auth_required",
                "auth_url": uri,
                "browser_opened": opened,
            }
            if wait_seconds <= 0:
                return pending

            # Poll the real propagation: a repeated ``dryrun=true`` would mint
            # a new consent ticket and cancel the approval in progress, while
            # ``dryrun=false`` simply answers 4xx until the ticket is granted
            # and 200 once the credentials are pushed to the runtime.
            interval = config.DRIVE_AUTH_POLL_INTERVAL if poll_interval is None else poll_interval
            interval = max(0.1, interval)
            deadline = time.monotonic() + wait_seconds
            params["dryrun"] = "false"
            last_status = None
            last_data: dict[str, Any] = {}
            approved_uri = uri
            keepalive_interval = config.DRIVE_AUTH_KEEPALIVE
            last_ping = time.monotonic()
            while time.monotonic() < deadline:
                time.sleep(min(interval, max(0.0, deadline - time.monotonic())))
                if keepalive is not None and keepalive_interval > 0:
                    if time.monotonic() - last_ping >= keepalive_interval:
                        last_ping = time.monotonic()
                        try:
                            keepalive()
                        except Exception:
                            logger.debug("Keepalive Drive échoué", exc_info=True)
                resp = sess.post(url, params=params, headers=headers, timeout=120, files=files)
                data = _parse_propagation_response(resp)
                last_status, last_data = resp.status_code, data
                if resp.status_code == 200 and data.get("success") is not False:
                    approved = True
                    break
                if resp.status_code in (400, 401, 403):
                    # Consent not granted yet (or the runtime is not ready).
                    continue
                return {"ok": False, "status": resp.status_code,
                        "propagated": bool(data.get("success")),
                        "error": data.get("error") or data.get("message")
                        or "propagation refusée pendant l'attente du consentement",
                        "browser_opened": opened}
            if not approved:
                pending["timed_out"] = True
                pending["wait_seconds"] = wait_seconds
                pending["last_status"] = last_status
                pending["last_error"] = (last_data.get("error")
                                         or last_data.get("message"))
                pending["auth_url"] = approved_uri
                return pending
            self._drive_auth_urls.pop(state.name, None)
            self._drive_pending.pop(state.name, None)
            return {"ok": True}

        # Credentials were already granted by a previous consent: push them now.
        params["dryrun"] = "false"
        resp = sess.post(url, params=params, headers=headers, timeout=120, files=files)
        data = _parse_propagation_response(resp)
        # The endpoint can answer HTTP 200 with {"success": false}: checking the
        # body (as google-colab-cli PR #343 does) avoids reporting a false
        # positive and letting drive.mount fail 120 s later.
        if resp.status_code != 200 or data.get("success") is False:
            return {"ok": False, "status": resp.status_code,
                    "propagated": bool(data.get("success")),
                    "error": data.get("error") or data.get("message")
                    or "propagation finale échouée"}
        self._drive_auth_urls.pop(state.name, None)
        self._drive_pending.pop(state.name, None)
        return {"ok": True}

    def drive_mount(
        self,
        name: str | None = None,
        mountpoint: str = "/content/drive",
        wait_seconds: float | None = None,
        open_browser: bool | None = None,
    ) -> dict[str, Any]:
        state = self.get_session(name)
        if wait_seconds is None:
            wait_seconds = config.DRIVE_AUTH_WAIT
        if open_browser is None:
            open_browser = config.DRIVE_OPEN_BROWSER
        outcome: dict[str, Any] = {}

        # 1. Make sure the VM is booted and the kernel is connected: the runtime
        #    must exist before credentials can be propagated to its metadata
        #    server, and the kernel call keeps the VM from being reclaimed.
        self.execute(state.name, "print('drive-ready')", timeout=180)

        # 2. Propagate the credentials first.  `drive.mount()` only asks the
        #    frontend for auth when the metadata server has no credentials yet;
        #    propagating beforehand makes the mount immediate.
        outcome.update(self._propagate_drive_credentials(
            state,
            wait_seconds=wait_seconds,
            open_browser=open_browser,
            # Colab reclaims runtimes that stay silent for a few minutes; ping
            # the kernel while the user is approving the consent page.
            keepalive=lambda: self.execute(state.name, "pass", timeout=60),
        ))

        def pending_response() -> dict[str, Any]:
            return {
                "status": "auth_required",
                "session": state.name,
                "auth_url": outcome.get("auth_url"),
                "browser_opened": bool(outcome.get("browser_opened")),
                "timed_out": bool(outcome.get("timed_out")),
                "wait_seconds": wait_seconds,
                "last_status": outcome.get("last_status"),
                "last_error": outcome.get("last_error"),
                "instructions": (
                    "Ouvrez auth_url dans le navigateur (MÊME compte Google que Colab), "
                    "accordez l'accès Drive, puis relancez `colab_drive_mount`."
                ),
            }

        if outcome.get("ok") is False and outcome.get("auth_url"):
            return pending_response()
        if outcome.get("ok") is False:
            return {"status": "error", "session": state.name, "detail": outcome}

        # 3. Mount.  Credentials are now in place, so this returns immediately.
        #    The hook below stays as a fallback for the case where Colab asks
        #    for a fresh auth request anyway (expired credentials).
        rt = self._get_runtime(state)
        workers: list[threading.Thread] = []
        hook_outcome: dict[str, Any] = {}

        def hook(deserialize_msg: dict[str, Any], wsclient: Any) -> bool:
            content = deserialize_msg.get("content", {}) or {}
            request = content.get("request", {}) or {}
            if request.get("authType") != "dfs_ephemeral":
                return False
            msg_id = (deserialize_msg.get("metadata") or {}).get("colab_msg_id")
            logger.debug("Drive colab_request: %s",
                         json.dumps(deserialize_msg, ensure_ascii=False)[:1500])

            # The propagation HTTP calls (and the consent wait) can take
            # minutes; running them inline would block the websocket reader
            # thread, delay pong replies and make the Colab proxy drop the
            # connection.
            def worker() -> None:
                try:
                    hook_outcome.update(self._propagate_drive_credentials(
                        state,
                        wait_seconds=wait_seconds,
                        open_browser=open_browser,
                    ))
                except Exception as exc:
                    hook_outcome.update({"ok": False, "error": str(exc)})
                finally:
                    try:
                        self._send_colab_reply(wsclient, deserialize_msg, msg_id)
                    except Exception:
                        logger.debug("Impossible d'envoyer colab_reply", exc_info=True)

            t = threading.Thread(target=worker, daemon=True, name="colab-drive-auth")
            workers.append(t)
            t.start()
            return True

        rt.colab_request_hook = hook
        # `drive.mount`'s own timeout (default 120 s) only covers a fallback
        # consent round-trip; the long wait already happened above.
        exec_timeout = max(300.0, float(wait_seconds) + 120.0)
        kernel_timeout_ms = int(exec_timeout * 1000)
        code = (
            "from google.colab import drive\n"
            f"drive.mount({mountpoint!r}, timeout_ms={kernel_timeout_ms})\n"
            "import os\n"
            "print('__COLAB_MOUNTED__=' + str(os.path.ismount(%r)))\n" % mountpoint
        )
        res = self.execute(state.name, code, timeout=exec_timeout, allow_stdin=True)
        rt.colab_request_hook = None
        for t in workers:
            t.join(timeout=5)
        summary = summarize_outputs(res["outputs"])
        if hook_outcome.get("auth_url"):
            outcome = hook_outcome
            return pending_response()
        return {
            "status": "mounted" if res.get("status") == "ok" else "error",
            "session": state.name,
            "mountpoint": mountpoint,
            "propagation": outcome or {"ok": True},
            "execution_status": res.get("status"),
            "execution_count": res.get("execution_count"),
            "errors": summary["errors"],
            "stdout": summary["stdout"][-3000:],
            "stderr": summary["stderr"][-2000:],
        }

    def drive_status(self, name: str | None = None,
                     mountpoint: str = "/content/drive") -> dict[str, Any]:
        state = self.get_session(name)
        code = (
            "import os\n"
            f"_p = {mountpoint!r}\n"
            "print('__COLAB_DRIVE__=' + ('mounted' if os.path.ismount(_p) else ('dir' if os.path.isdir(_p) else 'absent')))\n"
        )
        res = self.execute(state.name, code, timeout=60)
        summary = summarize_outputs(res["outputs"])
        marker = "__COLAB_DRIVE__="
        status = "unknown"
        if marker in summary["stdout"]:
            status = summary["stdout"].split(marker, 1)[1].strip().splitlines()[0]
        return {"session": state.name, "mountpoint": mountpoint, "status": status,
                "pending_auth_url": self._drive_auth_urls.get(state.name)}
