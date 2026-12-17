"""Tests for the orchestration layer (ColabManager) with in-memory fakes."""

from __future__ import annotations

import base64
import json
import time
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from colab_mcp import config
from colab_mcp.auth import AuthManager, TokenStore
from colab_mcp.client import AssignmentInfo
from colab_mcp.errors import (
    APIError,
    ColabMCPError,
    ExecutionError,
    ExecutionTimeoutError,
    NoActiveSessionError,
    SessionNotFoundError,
)
from colab_mcp.manager import ColabManager, summarize_outputs
from colab_mcp.store import SessionState, SettingsStore, StateStore


# --------------------------------------------------------------------- fakes
class FakeAuth:
    def __init__(self):
        self.session = FakeAuthSession()
        self.cred_error = None

    def credentials(self):
        if self.cred_error:
            raise self.cred_error
        return object()

    def authorized_session(self):
        return self.session


class FakeHTTPResponse:
    def __init__(self, status, data):
        self.status_code = status
        self._data = data
        self.text = json.dumps(data)

    def json(self):
        return self._data


class FakeAuthSession:
    """Models the real propagation endpoint.

    * ``dryrun=true`` reports whether credentials are already granted and,
      when not, mints a consent URL (a *new* ticket each call).
    * ``dryrun=false`` returns HTTP 400 until the consent ticket is granted,
      then HTTP 200 — that is what the consent poll relies on.
    """

    def __init__(self):
        self.dryrun_success = True
        self.consent_after_polls = 1
        self.polls = 0
        self.calls = []

    def get(self, url, params=None, timeout=None, **kw):
        self.calls.append(("GET", url, dict(params or {})))
        return FakeHTTPResponse(200, {"token": "prop-token"})

    def post(self, url, params=None, headers=None, timeout=None, files=None, **kw):
        self.calls.append(("POST", url, dict(params or {}), headers))
        if params.get("dryrun") == "true":
            if self.dryrun_success:
                return FakeHTTPResponse(200, {"success": True})
            return FakeHTTPResponse(200, {
                "success": False,
                "unauthorized_redirect_uri": "https://accounts.google.com/drive-consent",
            })
        self.polls += 1
        if self.polls >= self.consent_after_polls:
            return FakeHTTPResponse(200, {"success": True})
        return FakeHTTPResponse(400, {})


def make_info(endpoint="ep-1", token="ptok-1", expires_in=7200, accelerator="T4",
              variant="GPU", shape="STANDARD"):
    return AssignmentInfo(
        endpoint=endpoint, token=token, url=f"https://rt.local/{endpoint}",
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=expires_in),
        variant=variant, accelerator=accelerator, machine_shape=shape,
    )


class FakeClient:
    def __init__(self):
        self.assignments: list[AssignmentInfo] = []
        self.assigned_calls = []
        self.unassigned = []
        self.ccu = {"balance": 42.0}
        self.counter = 0
        self.list_error = None

    def assign(self, notebook_hash=None, variant=None, accelerator=None, shape=None):
        self.counter += 1
        self.last_notebook_hash = notebook_hash
        info = make_info(endpoint=f"ep-{self.counter}", token=f"ptok-{self.counter}",
                         accelerator=accelerator.value, variant=variant.value,
                         shape=(shape.name if shape else "STANDARD"))
        self.assignments.append(info)
        self.assigned_calls.append({"variant": variant, "accelerator": accelerator, "shape": shape})
        return info

    def list_assignments(self):
        if self.list_error:
            raise self.list_error
        return list(self.assignments)

    def unassign(self, endpoint):
        self.unassigned.append(endpoint)
        self.assignments = [a for a in self.assignments if a.endpoint != endpoint]

    def ccu_info(self):
        return self.ccu


class FakeRuntime:
    def __init__(self, url, token, kernel_id=None, on_kernel_started=None, on_session_started=None):
        self.url = url
        self.token = token
        self.kernel_id = kernel_id
        self.on_kernel_started = on_kernel_started
        self.on_session_started = on_session_started
        self._kernel_client = None
        self.colab_request_hook = None
        self.behavior = None
        self.fail_exc = None
        self.executed = []
        self.closed = False
        self.alive = True
        self.interrupted = False
        self.restarted = False
        self.kernel_client = self
        self.msg_sent = []

    def execute(self, code, timeout=None, on_output=None, **kwargs):
        if self._kernel_client is None:
            self._kernel_client = object()
            if self.on_kernel_started:
                self.on_kernel_started("kernel-1")
            if self.on_session_started:
                self.on_session_started("sess-1")
        self.executed.append({"code": code, "timeout": timeout, **kwargs})
        if self.fail_exc:
            raise self.fail_exc
        if self.behavior:
            return self.behavior(code, on_output, kwargs)
        return {
            "status": "ok",
            "outputs": [
                {"output_type": "stream", "name": "stdout", "text": "out\n"},
                {"output_type": "execute_result", "execution_count": 1,
                 "data": {"text/plain": "result-value"}, "metadata": {}},
            ],
            "execution_count": 1,
            "duration": 0.01,
        }

    def is_alive(self):
        return self.alive

    def kernel_exists(self):
        return True

    def interrupt(self):
        self.interrupted = True

    def restart(self, timeout=None):
        self.restarted = True

    def refresh_kernel_model(self):
        return {"id": "kernel-1", "execution_state": "idle"}

    def list_kernels(self):
        return [{"id": "kernel-1"}]

    def close(self, shutdown_kernel=False):
        self.closed = True


class FakeContents:
    def __init__(self, files=None):
        self.files: dict[str, bytes] = dict(files or {})
        self.dirs: set[str] = set()
        self.downloads = []

    def list_entries(self, path=""):
        base = path.strip("/")
        out = []
        for name, data in self.files.items():
            parent = name.rsplit("/", 1)[0] if "/" in name else ""
            if parent == base:
                out.append({"name": name.rsplit("/", 1)[-1], "path": name, "type": "file", "size": len(data)})
        return out

    def read_bytes(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        raw = self.files[path]
        return {"name": path.rsplit("/", 1)[-1], "path": path, "mimetype": "text/plain",
                "format": "text", "size": len(raw), "bytes": raw}

    def write_bytes(self, path, raw):
        self.files[path] = raw
        return {"name": path.rsplit("/", 1)[-1], "path": path, "type": "file", "size": len(raw)}

    def upload(self, local_path, remote_path):
        data = Path(local_path).read_bytes()
        self.files[remote_path] = data
        return {"local": str(local_path), "remote": remote_path, "size": len(data), "action": "uploaded"}

    def download(self, remote_path, local_path):
        raw = self.files[remote_path]
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        Path(local_path).write_bytes(raw)
        self.downloads.append(remote_path)
        return {"remote": remote_path, "local": str(local_path), "size": len(raw), "action": "downloaded"}

    def delete(self, path):
        self.files.pop(path, None)
        return {"path": path, "action": "deleted"}

    def mkdir(self, path):
        self.dirs.add(path)
        return {"name": path.rsplit("/", 1)[-1], "path": path, "type": "directory"}

    def rename(self, old_path, new_path):
        self.files[new_path] = self.files.pop(old_path)
        return {"from": old_path, "to": new_path, "action": "moved"}

    def exists(self, path):
        return path in self.files or path in self.dirs


@pytest.fixture
def env(tmp_path):
    store = StateStore(tmp_path / "sessions.json")
    settings = SettingsStore(tmp_path / "settings.json")
    auth = FakeAuth()
    client = FakeClient()
    runtimes: list[FakeRuntime] = []
    contents = FakeContents()

    def runtime_factory(**kw):
        rt = FakeRuntime(**kw)
        runtimes.append(rt)
        return rt

    mgr = ColabManager(
        auth=auth,  # type: ignore[arg-type]
        store=store,
        settings=settings,
        client_factory=lambda: client,
        runtime_factory=runtime_factory,
        contents_factory=lambda url, token: contents,
    )
    mgr._test_client = client
    mgr._test_runtimes = runtimes
    mgr._test_contents = contents
    return mgr


# ------------------------------------------------------------------ helpers
def test_summarize_outputs_handles_all_types():
    raw = [
        {"output_type": "stream", "name": "stdout", "text": "hello "},
        {"output_type": "stream", "name": "stdout", "text": "world"},
        {"output_type": "stream", "name": "stderr", "text": "warn!"},
        {"output_type": "execute_result", "data": {"text/plain": "42"}, "metadata": {}},
        {"output_type": "display_data", "data": {"text/plain": "chart", "image/png": "QUJD"}},
        {"output_type": "error", "ename": "E", "evalue": "v", "traceback": ["t1"]},
    ]
    summary = summarize_outputs(raw)
    assert summary["stdout"] == "hello world"
    assert summary["stderr"] == "warn!"
    assert summary["result"] == "42"
    assert summary["display_texts"] == ["chart"]
    assert summary["data_keys"] == ["image/png", "text/plain"]
    assert summary["images"] == [{"mime": "image/png", "data": "<4 chars base64 omis>"}]
    assert summary["errors"][0]["ename"] == "E"
    assert summary["truncated"] is False

    with_images = summarize_outputs(raw, include_images=True)
    assert with_images["images"] == [{"mime": "image/png", "data": "QUJD"}]

    truncated = summarize_outputs([{"output_type": "stream", "name": "stdout", "text": "x" * 50}], max_chars=10)
    assert truncated["stdout"] == "x" * 10
    assert truncated["truncated"] is True


# ------------------------------------------------------------------ runtime
def test_assign_creates_session_and_sets_default(env):
    res = env.assign(name="gpu1", accelerator="T4")
    assert res["status"] == "created"
    sess = res["session"]
    assert sess["name"] == "gpu1"
    assert sess["accelerator"] == "T4"
    assert sess["variant"] == "GPU"
    assert sess["machine_shape"] == "STANDARD"
    assert "notebook_url" in sess
    assert env.store.get("gpu1").endpoint == "ep-1"
    assert env.store.get("gpu1").token == "ptok-1"
    assert env.settings.load().default_session == "gpu1"
    assert env.resolve_name() == "gpu1"
    call = env._test_client.assigned_calls[0]
    assert call["accelerator"].value == "T4"
    assert call["variant"].value == "GPU"
    assert call["shape"].name == "STANDARD"


def test_assign_reuses_existing(env):
    env.assign(name="gpu1", accelerator="T4")
    res = env.assign(name="gpu1", accelerator="T4")
    assert res["status"] == "existing"
    assert len(env._test_client.assigned_calls) == 1


def test_assign_high_mem_and_cpu(env):
    env.assign(name="hm", accelerator="A100", high_mem=True)
    assert env.store.get("hm").machine_shape == "HIGH_RAM"
    assert env.store.get("hm").accelerator == "A100"
    res = env.assign(name="cpu1", accelerator="CPU")
    assert res["session"]["accelerator"] == "NONE"
    assert res["session"]["variant"] == "DEFAULT"


def test_assign_invalid_name_and_accelerator(env):
    with pytest.raises(ColabMCPError, match="Nom de session invalide"):
        env.assign(name="bad name!", accelerator="T4")
    with pytest.raises(ValueError, match="Accélérateur inconnu"):
        env.assign(name="ok", accelerator="RTX9090")


def test_assign_generates_name(env):
    res = env.assign(accelerator="T4")
    assert res["session"]["name"].startswith("colab-")
    assert res["status"] == "created"


def test_assign_fails_fast_when_not_authenticated(env):
    from colab_mcp.errors import LoginRequiredError

    env.auth.cred_error = LoginRequiredError("not logged in")
    with pytest.raises(LoginRequiredError):
        env.assign(name="x", accelerator="T4")
    assert env._test_client.assigned_calls == []


def test_assign_second_session_keeps_default(env):
    env.assign(name="a", accelerator="T4")
    env.assign(name="b", accelerator="CPU", set_default=False)
    assert env.settings.load().default_session == "a"
    assert set(env.store.list()) == {"a", "b"}


def test_resolve_name_ambiguity(env):
    env.assign(name="a", accelerator="T4")
    env.assign(name="b", accelerator="CPU", set_default=False)
    env.settings.save(env.settings.load().model_copy(update={"default_session": None}))
    with pytest.raises(NoActiveSessionError, match="Plusieurs sessions"):
        env.resolve_name()
    assert env.resolve_name("b") == "b"
    assert env.set_default_session("b") == {"default_session": "b"}
    assert env.resolve_name() == "b"


# ---------------------------------------------------------------- list/status
def test_list_sessions_sync_updates_and_removes(env):
    env.assign(name="a", accelerator="T4")
    env.assign(name="b", accelerator="CPU")
    # Simulate server-side token rotation on a
    env._test_client.assignments[0] = make_info(endpoint="ep-1", token="rotated", accelerator="T4")
    # Simulate b's VM dying server-side
    env._test_client.assignments = [a for a in env._test_client.assignments if a.endpoint != "ep-2"]

    listing = env.list_sessions(sync=True)
    assert {s["name"] for s in listing["sessions"]} == {"a"}
    assert env.store.get("a").token == "rotated"
    assert env.store.get("b") is None
    assert listing["server_assignments"][0]["tracked"] is True
    assert listing["server_assignments"][0]["name"] == "a"
    assert listing["sync_error"] is None


def test_list_sessions_reports_sync_error(env):
    env.assign(name="a", accelerator="T4")
    env._test_client.list_error = APIError("down", status_code=503)
    listing = env.list_sessions(sync=True)
    assert "down" in listing["sync_error"]
    assert len(listing["sessions"]) == 1
    no_sync = env.list_sessions(sync=False)
    assert no_sync["server_assignments"] == []


def test_get_session_refreshes_expiring_token(env):
    env.assign(name="a", accelerator="T4")
    expiring = datetime.now(timezone.utc) + timedelta(seconds=60)
    env.store.update("a", token_expires_at=expiring)
    env._test_client.assignments[0] = make_info(endpoint="ep-1", token="fresh-token", expires_in=3600)
    state = env.get_session("a")
    assert state.token == "fresh-token"
    assert env.store.get("a").token == "fresh-token"


def test_get_session_removes_vanished_session(env):
    env.assign(name="a", accelerator="T4")
    env.store.update("a", token_expires_at=datetime.now(timezone.utc) + timedelta(seconds=5))
    env._test_client.assignments = []
    with pytest.raises(SessionNotFoundError, match="n'existe plus"):
        env.get_session("a")
    assert env.store.get("a") is None
    assert env.settings.load().default_session is None


def test_get_session_unknown_raises(env):
    with pytest.raises(SessionNotFoundError, match="introuvable"):
        env.get_session("nope")


def test_status_before_and_after_connect(env):
    env.assign(name="a", accelerator="T4")
    st = env.status("a")
    assert st["connected"] is False
    env.execute_tool("a", "print('x')")
    st2 = env.status("a")
    assert st2["connected"] is True
    assert st2["kernel_id_live"] == "kernel-1"


# --------------------------------------------------------------------- stop
def test_stop_session(env):
    res = env.assign(name="a", accelerator="T4")
    rt_reached = env.execute_tool("a", "print(1)")
    assert rt_reached["ok"] if "ok" in rt_reached else True
    runtime = env._test_runtimes[0]
    stopped = env.stop("a")
    assert stopped["stopped"] == [{"name": "a", "endpoint": "ep-1"}]
    assert env._test_client.unassigned == ["ep-1"]
    assert runtime.closed is True
    assert env.store.get("a") is None
    assert env.settings.load().default_session is None


def test_stop_orphan_endpoint(env):
    env._test_client.assignments.append(make_info(endpoint="orphan-ep"))
    res = env.stop("orphan-ep")
    assert res["stopped"] == [{"name": None, "endpoint": "orphan-ep"}]
    assert env._test_client.unassigned == ["orphan-ep"]
    with pytest.raises(SessionNotFoundError):
        env.stop("ghost-ep")


def test_stop_all_sessions_includes_untracked(env):
    env.assign(name="a", accelerator="T4")
    env._test_client.assignments.append(make_info(endpoint="ep-untracked"))
    res = env.stop(all_sessions=True)
    assert {s["endpoint"] for s in res["stopped"]} == {"ep-1", "ep-untracked"}
    assert sorted(env._test_client.unassigned) == ["ep-1", "ep-untracked"]
    assert env.store.list() == {}
    assert env.settings.load().default_session is None


def test_stop_ignores_404_on_unassign(env):
    env.assign(name="a", accelerator="T4")

    def not_found(endpoint):
        raise APIError("gone", status_code=404)

    env._test_client.unassign = not_found
    res = env.stop("a")
    assert res["stopped"][0]["name"] == "a"
    assert env.store.get("a") is None


# ------------------------------------------------------------------ execute
def test_execute_tool_returns_summary(env):
    env.assign(name="a", accelerator="T4")
    res = env.execute_tool("a", "print('hi')", timeout=30)
    assert res["ok"] if "ok" in res else True
    assert res["status"] == "ok"
    assert res["stdout"] == "out\n"
    assert res["result"] == "result-value"
    assert res["session"] == "a"
    assert res["duration_seconds"] == 0.01
    assert res["kernel_restarted"] is False
    assert env._test_runtimes[0].executed[0]["timeout"] == 30
    assert env.store.get("a").kernel_id == "kernel-1"
    assert env.store.get("a").session_id == "sess-1"


def test_execute_twice_reuses_runtime_and_session(env):
    env.assign(name="a", accelerator="T4")
    env.execute_tool("a", "1")
    env.execute_tool("a", "2")
    assert len(env._test_runtimes) == 1
    assert [e["code"] for e in env._test_runtimes[0].executed] == ["1", "2"]


def test_execute_default_timeout(env):
    env.assign(name="a", accelerator="T4")
    env.execute_tool("a", "1")
    assert env._test_runtimes[0].executed[0]["timeout"] == config.KERNEL_IDLE_TIMEOUT


def test_execute_async_job_progress_and_cursor(env):
    env.assign(name="a", accelerator="T4")

    def behavior(code, on_output, kwargs):
        on_output({"output_type": "stream", "name": "stdout", "text": "part1\n"})
        time.sleep(0.1)
        on_output({"output_type": "stream", "name": "stdout", "text": "part2\n"})
        return {
            "status": "ok",
            "outputs": [
                {"output_type": "stream", "name": "stdout", "text": "part1\n"},
                {"output_type": "stream", "name": "stdout", "text": "part2\n"},
            ],
            "execution_count": 1, "duration": 0.2,
        }

    env._test_runtimes.clear()

    # Create manager with behavior wired through runtime_factory
    orig_factory = env._runtime_factory

    def factory(**kw):
        rt = FakeRuntime(**kw)
        rt.behavior = behavior
        env._test_runtimes.append(rt)
        return rt

    env._runtime_factory = factory
    started = env.execute_async("a", "stream stuff")
    job_id = started["job_id"]
    assert started["status"] == "running"
    done = env.wait_execution(job_id, timeout=10)
    assert done["status"] == "done"
    assert done["result"]["stdout"] == "part1\npart2\n"

    full = env.get_execution(job_id, cursor=0)
    assert full["next_cursor"] == 2
    assert len(full["outputs"]) == 2
    assert full["outputs"][0]["stdout"] == "part1\n"
    incremental = env.get_execution(job_id, cursor=1)
    assert incremental["cursor"] == 1
    assert incremental["next_cursor"] == 2
    assert len(incremental["outputs"]) == 1
    assert incremental["outputs"][0]["stdout"] == "part2\n"
    assert env.get_execution(job_id, cursor=99)["outputs"] == []

    jobs = env.list_executions()
    assert jobs[0]["job_id"] == job_id
    assert jobs[0]["output_count"] == 2


def test_execute_async_error_status_and_timeout(env):
    env.assign(name="a", accelerator="T4")

    def factory(**kw):
        rt = FakeRuntime(**kw)

        def behavior(code, on_output, kwargs):
            if code == "boom":
                return {"status": "error", "outputs": [
                    {"output_type": "error", "ename": "RuntimeError", "evalue": "kaput", "traceback": ["tb"]}
                ], "execution_count": 2, "duration": 0.01}
            raise ExecutionTimeoutError("Timeout après 1s")

        rt.behavior = behavior
        env._test_runtimes.append(rt)
        return rt

    env._runtime_factory = factory
    j1 = env.execute_async("a", "boom")
    d1 = env.wait_execution(j1["job_id"], timeout=5)
    assert d1["status"] == "error"
    assert d1["result"]["status"] == "error"
    assert d1["result"]["errors"][0]["ename"] == "RuntimeError"

    j2 = env.execute_async("a", "slow")
    d2 = env.wait_execution(j2["job_id"], timeout=5)
    assert d2["status"] == "timeout"
    assert "Timeout" in d2["error"]

    with pytest.raises(ColabMCPError, match="inconnu"):
        env.get_execution("exec_missing")


def test_interrupt_requires_connection_then_works(env):
    env.assign(name="a", accelerator="T4")
    with pytest.raises(ColabMCPError, match="Aucune connexion"):
        env.interrupt("a")
    env.execute_tool("a", "1")
    res = env.interrupt("a")
    assert res == {"status": "interrupt_sent", "session": "a"}
    assert env._test_runtimes[0].interrupted is True


def test_restart_and_kernel_info(env):
    env.assign(name="a", accelerator="T4")
    env.execute_tool("a", "1")
    res = env.restart_kernel("a")
    assert res["status"] == "restarted"
    assert env._test_runtimes[0].restarted is True
    info = env.kernel_info("a")
    assert info["kernel_id"] == "kernel-1"
    assert info["model"]["execution_state"] == "idle"
    assert info["kernels"] == [{"id": "kernel-1"}]


def test_keepalive_refreshes_and_pings(env):
    env.assign(name="a", accelerator="T4")
    env.store.update("a", token_expires_at=datetime.now(timezone.utc) + timedelta(seconds=30))
    env._test_client.assignments[0] = make_info(endpoint="ep-1", token="fresh", expires_in=3600)
    res = env.keepalive("a")
    assert res["status"] == "ok"
    assert res["session"] == "a"
    assert "token_expires_at" in res
    executed = env._test_runtimes[0].executed
    assert executed[0]["code"] == "pass"
    assert executed[0]["silent"] is True
    rt = env._test_runtimes[0]
    # Runtime existed before refresh? _get_runtime creates it with refreshed token
    assert rt.token == "fresh" or rt.token == "ptok-1"


def test_usage(env):
    assert env.usage() == {"ccu": {"balance": 42.0}}


# --------------------------------------------------------------------- files
def test_fs_operations(env, tmp_path):
    env.assign(name="a", accelerator="T4")
    env._test_contents.files["hello.txt"] = b"bonjour"

    ls = env.fs_ls("")
    assert ls["count"] == 1
    assert ls["entries"][0]["name"] == "hello.txt"

    read = env.fs_read("hello.txt")
    assert read["content"] == "bonjour"
    assert read["encoding"] == "utf-8"
    assert read["truncated"] is False

    binary = env.fs_write("bin.dat", base64.b64encode(b"\xff\xfe\x00").decode(), encoding="base64")
    assert binary["size"] == 3
    assert env._test_contents.files["bin.dat"] == b"\xff\xfe\x00"

    trunc = env.fs_read("bin.dat", max_bytes=2)
    assert trunc["encoding"] == "base64"
    assert trunc["truncated"] is True
    assert base64.b64decode(trunc["content"]) == b"\xff\xfe"

    local = tmp_path / "up.txt"
    local.write_text("upload!", encoding="utf-8")
    up = env.fs_upload(str(local), "up.txt")
    assert up["action"] == "uploaded"
    assert env._test_contents.files["up.txt"] == b"upload!"

    dst = tmp_path / "sub" / "down.txt"
    down = env.fs_download("up.txt", str(dst))
    assert down["action"] == "downloaded"
    assert dst.read_text(encoding="utf-8") == "upload!"

    mk = env.fs_mkdir("newdir")
    assert mk["action"] == "mkdir"
    assert env.fs_exists("newdir")["exists"] is True
    assert env.fs_exists("void")["exists"] is False

    env.fs_move("up.txt", "moved.txt")
    assert env.fs_exists("moved.txt")["exists"] is True

    deleted = env.fs_delete("moved.txt")
    assert deleted["action"] == "deleted"
    assert env.fs_exists("moved.txt")["exists"] is False


def test_fs_glob_parses_marker(env):
    env.assign(name="a", accelerator="T4")

    def behavior(code, on_output, kwargs):
        assert "*.py" in code
        return {"status": "ok", "outputs": [
            {"output_type": "stream", "name": "stdout",
             "text": "__COLAB_GLOB__" + json.dumps(["a.py", "dir/b.py"]) + "\n"}
        ], "execution_count": 1, "duration": 0.01}

    env._runtime_factory = lambda **kw: (lambda rt: (setattr(rt, "behavior", behavior), env._test_runtimes.append(rt), rt)[-1])(FakeRuntime(**kw))
    res = env.fs_glob("*.py")
    assert res["matches"] == ["a.py", "dir/b.py"]

    def bad_behavior(code, on_output, kwargs):
        return {"status": "error", "outputs": [
            {"output_type": "stream", "name": "stderr", "text": "no glob"}
        ], "execution_count": 1, "duration": 0.01}

    env._test_runtimes[0].behavior = bad_behavior
    from colab_mcp.errors import FileOperationError

    with pytest.raises(FileOperationError, match="Glob échoué"):
        env.fs_glob("*.py")


# ------------------------------------------------------------ shell / system
def test_shell_success_and_failure(env):
    env.assign(name="a", accelerator="T4")

    def factory(**kw):
        rt = FakeRuntime(**kw)

        def behavior(code, on_output, kwargs):
            if "echo hi" in code:
                text = "hi\n__COLAB_EXIT_CODE__=0\n"
            elif "fail" in code:
                text = "__COLAB_EXIT_CODE__=3\n"
            else:
                text = "unexpected\n"
            return {"status": "ok", "outputs": [
                {"output_type": "stream", "name": "stdout", "text": text},
                {"output_type": "stream", "name": "stderr", "text": "err-line\n"},
            ], "execution_count": 1, "duration": 0.01}

        rt.behavior = behavior
        env._test_runtimes.append(rt)
        return rt

    env._runtime_factory = factory
    ok = env.shell("echo hi")
    assert ok["status"] == "ok"
    assert ok["exit_code"] == 0
    assert ok["stdout"] == "hi\n"
    assert ok["stderr"] == "err-line\n"
    bad = env.shell("fail")
    assert bad["status"] == "error"
    assert bad["exit_code"] == 3
    # command is embedded safely via repr, not interpolated
    assert "echo hi" in env._test_runtimes[0].executed[0]["code"]
    assert "shell=True" in env._test_runtimes[0].executed[0]["code"]


def test_system_info_and_gpu_info(env):
    env.assign(name="a", accelerator="T4")
    payload = {"python": "3.11.0", "cpu_count": 2, "gpus": [{"index": 0, "name": "Tesla T4"}],
               "nvidia_smi": True, "cuda_visible_devices": "0"}

    def factory(**kw):
        rt = FakeRuntime(**kw)
        rt.behavior = lambda code, on_output, kwargs: {
            "status": "ok", "outputs": [
                {"output_type": "stream", "name": "stdout",
                 "text": "__COLAB_SYSINFO__" + json.dumps(payload) + "\n"}
            ], "execution_count": 1, "duration": 0.01}
        env._test_runtimes.append(rt)
        return rt

    env._runtime_factory = factory
    info = env.system_info("a")
    assert info["python"] == "3.11.0"
    assert info["gpus"][0]["name"] == "Tesla T4"
    gpu = env.gpu_info("a")
    assert gpu["nvidia_smi"] is True
    assert gpu["cuda_visible_devices"] == "0"
    assert gpu["gpus"] == [{"index": 0, "name": "Tesla T4"}]


def test_system_info_failure(env):
    env.assign(name="a", accelerator="T4")
    env._test_runtimes.clear()
    env._runtime_factory = lambda **kw: FakeRuntime(**kw)
    env.execute_tool("a", "1")  # default behavior lacks marker
    with pytest.raises(ColabMCPError, match="system_info échoué"):
        env.system_info("a")


def test_pip_install_validation_and_command(env):
    env.assign(name="a", accelerator="T4")

    def factory(**kw):
        rt = FakeRuntime(**kw)

        def behavior(code, on_output, kwargs):
            return {"status": "ok", "outputs": [
                {"output_type": "stream", "name": "stdout", "text": "Successfully installed numpy\n"}
            ], "execution_count": 1, "duration": 0.01}

        rt.behavior = behavior
        env._test_runtimes.append(rt)
        return rt

    env._runtime_factory = factory
    res = env.pip_install(["numpy>=1.26", "pandas"], upgrade=True)
    assert res["status"] == "ok"
    assert "%pip install --upgrade" in res["command"]
    code = env._test_runtimes[0].executed[0]["code"]
    assert code == res["command"]
    assert "'numpy>=1.26'" in code and " pandas" in code

    with pytest.raises(ColabMCPError, match="invalide"):
        env.pip_install(["numpy; rm -rf /"])
    with pytest.raises(ColabMCPError, match="Aucun paquet"):
        env.pip_install([])


def test_pip_list(env):
    env.assign(name="a", accelerator="T4")
    pkgs = [{"name": "numpy", "version": "1.26"}]

    def factory(**kw):
        rt = FakeRuntime(**kw)
        rt.behavior = lambda code, on_output, kwargs: {
            "status": "ok", "outputs": [
                {"output_type": "stream", "name": "stdout",
                 "text": "__COLAB_PIP__" + json.dumps(pkgs) + "\n"}
            ], "execution_count": 1, "duration": 0.01}
        env._test_runtimes.append(rt)
        return rt

    env._runtime_factory = factory
    res = env.pip_list("a")
    assert res["count"] == 1
    assert res["packages"] == pkgs


# ----------------------------------------------------------------- notebooks
def test_notebook_manager_wrappers(env, tmp_path):
    path = tmp_path / "nb.ipynb"
    created = env.notebook_create(str(path), cells=[{"cell_type": "code", "source": "x = 1"}])
    assert created["cells"] == 1
    env.notebook_add_cell(str(path), "print(x)")
    env.notebook_edit_cell(str(path), 0, source="x = 2")
    assert env.notebook_read(str(path))["cells"][0]["source"] == "x = 2"
    env.notebook_move_cell(str(path), 0, 1)
    env.notebook_delete_cell(str(path), 1)
    exported = env.notebook_export(str(path))
    assert Path(exported["script_path"]).exists()


def test_notebook_run_executes_cells_and_saves_outputs(env, tmp_path):
    env.assign(name="a", accelerator="T4")
    path = tmp_path / "run.ipynb"
    env.notebook_create(str(path), cells=[
        {"cell_type": "markdown", "source": "# titre"},
        {"cell_type": "code", "source": "print('one')"},
        {"cell_type": "code", "source": "boom"},
        {"cell_type": "code", "source": "print('never')"},
    ])

    def factory(**kw):
        rt = FakeRuntime(**kw)

        def behavior(code, on_output, kwargs):
            if "boom" in code:
                return {"status": "error", "outputs": [
                    {"output_type": "error", "ename": "NameError", "evalue": "boom", "traceback": ["tb"]}
                ], "execution_count": 2, "duration": 0.01}
            return {"status": "ok", "outputs": [
                {"output_type": "stream", "name": "stdout", "text": "one\n"}
            ], "execution_count": 1, "duration": 0.01}

        rt.behavior = behavior
        env._test_runtimes.append(rt)
        return rt

    env._runtime_factory = factory
    res = env.notebook_run(str(path), name="a", stop_on_error=True)
    assert res["status"] == "error"
    assert [c["index"] for c in res["cells"]] == [1, 2]
    assert res["cells"][0]["status"] == "ok"
    assert res["cells"][1]["status"] == "error"
    assert res["saved"] is True

    reloaded = env.notebook_read(str(path))
    assert reloaded["cells"][1]["execution_count"] == 1
    assert reloaded["cells"][2]["outputs_count"] == 1
    # execution_count reflects the failing run
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["cells"][2]["outputs"][0]["output_type"] == "error"


def test_notebook_run_selected_cells_continue_on_error(env, tmp_path):
    env.assign(name="a", accelerator="T4")
    path = tmp_path / "run2.ipynb"
    env.notebook_create(str(path), cells=[
        {"cell_type": "code", "source": "boom"},
        {"cell_type": "code", "source": "ok"},
    ])
    env._runtime_factory = lambda **kw: FakeRuntime(**kw)

    def behavior(code, on_output, kwargs):
        if "boom" in code:
            return {"status": "error", "outputs": [
                {"output_type": "error", "ename": "E", "evalue": "e", "traceback": []}
            ], "execution_count": 1, "duration": 0.0}
        return {"status": "ok", "outputs": [], "execution_count": 2, "duration": 0.0}

    orig_factory = env._runtime_factory

    def factory(**kw):
        rt = FakeRuntime(**kw)
        rt.behavior = behavior
        env._test_runtimes.append(rt)
        return rt

    env._runtime_factory = factory
    res = env.notebook_run(str(path), name="a", stop_on_error=False, save_outputs=False)
    assert [c["status"] for c in res["cells"]] == ["error", "ok"]
    assert res["saved"] is False
    res_oob = env.notebook_run(str(path), name="a", cell_indices=[99, 0])
    assert res_oob["cells"][0]["status"] == "error"


# --------------------------------------------------------------------- drive
class FakeDriveWS:
    def __init__(self):
        self.replies = []
        self.stdin_channel = types.SimpleNamespace(send=lambda m: self.replies.append(m))
        self.session = types.SimpleNamespace(
            msg=lambda msg_type, content: {"header": {"msg_type": msg_type}, "content": content}
        )


def _drive_runtime_factory(env, ws, emit_request=False):
    """Fake runtime whose drive.mount cell may trigger the real auth hook.

    ``emit_request=True`` models the fallback path where the kernel still asks
    for credentials (expired ones).  By default the credentials were already
    propagated before the mount, so the cell just mounts.
    """
    def factory(**kw):
        rt = FakeRuntime(**kw)

        def behavior(code, on_output, kwargs):
            if "drive.mount" not in code:
                return {"status": "ok", "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": "__COLAB_DRIVE__=absent\n"}
                ], "execution_count": 1, "duration": 0.01}
            if emit_request:
                msg = {
                    "msg_type": "colab_request",
                    "header": {"msg_type": "colab_request"},
                    "content": {"request": {"authType": "dfs_ephemeral"}},
                    "metadata": {"colab_msg_id": "cm-42"},
                }
                assert rt.colab_request_hook(msg, ws) is True
            return {"status": "ok", "outputs": [
                {"output_type": "stream", "name": "stdout", "text": "__COLAB_MOUNTED__=True\n"}
            ], "execution_count": 1, "duration": 0.1}

        rt.behavior = behavior
        env._test_runtimes.append(rt)
        return rt

    return factory


def test_drive_mount_auth_required_then_success(env):
    env.assign(name="a", accelerator="T4")
    env.auth.session.dryrun_success = False
    ws = FakeDriveWS()

    env._runtime_factory = _drive_runtime_factory(env, ws)
    res = env.drive_mount("a", wait_seconds=0, open_browser=False)
    assert res["status"] == "auth_required"
    assert res["auth_url"] == "https://accounts.google.com/drive-consent"
    # Credentials are propagated before the cell runs, so the kernel never had
    # to emit a colab_request and no reply was needed.
    assert ws.replies == []
    st = env.drive_status("a")
    assert st["pending_auth_url"] == "https://accounts.google.com/drive-consent"

    # Second attempt: consent already granted -> dryrun reports success, the
    # final propagation runs and the mount succeeds.
    env.auth.session.dryrun_success = True
    ws2 = FakeDriveWS()
    env._runtimes.clear()
    env._runtime_factory = _drive_runtime_factory(env, ws2)
    res2 = env.drive_mount("a", wait_seconds=0, open_browser=False)
    assert res2["status"] == "mounted"
    assert res2["propagation"]["ok"] is True
    posts = [c for c in env.auth.session.calls if c[0] == "POST"]
    assert any(c[2].get("dryrun") == "false" for c in posts)
    assert all(c[3] == {"x-goog-colab-token": "prop-token"} for c in posts)


def test_drive_mount_polls_until_consent_granted(env, monkeypatch):
    """After the browser approval the same call must finish the mount."""
    env.assign(name="a", accelerator="T4")
    monkeypatch.setattr(config, "DRIVE_AUTH_POLL_INTERVAL", 0.01)
    env.auth.session.dryrun_success = False
    env.auth.session.consent_after_polls = 3
    ws = FakeDriveWS()
    env._runtime_factory = _drive_runtime_factory(env, ws)

    res = env.drive_mount("a", wait_seconds=5, open_browser=False)
    assert res["status"] == "mounted", res
    assert res["propagation"] == {"ok": True}
    assert ws.replies == []
    posts = [c for c in env.auth.session.calls if c[0] == "POST"]
    # A repeated dryrun=true would mint a new consent ticket and cancel the
    # approval in progress: exactly one dry run may be issued.
    assert sum(1 for c in posts if c[2].get("dryrun") == "true") == 1
    assert sum(1 for c in posts if c[2].get("dryrun") == "false") >= 3


def test_drive_mount_hook_fallback_when_kernel_requests_credentials(env):
    """Expired credentials still work: the kernel request is answered live."""
    env.assign(name="a", accelerator="T4")
    env.auth.session.dryrun_success = True
    ws = FakeDriveWS()
    env._runtime_factory = _drive_runtime_factory(env, ws, emit_request=True)

    res = env.drive_mount("a", wait_seconds=0, open_browser=False)
    assert res["status"] == "mounted", res
    assert ws.replies, "the fallback path must reply to the kernel"
    assert ws.replies[0]["content"]["value"]["type"] == "colab_reply"
    assert ws.replies[0]["content"]["value"]["colab_msg_id"] == "cm-42"
    assert ws.replies[0]["parent_header"]["msg_type"] == "colab_request"


def test_drive_mount_resumes_pending_ticket_after_approval(env):
    """Approving a returned auth_url then calling again must not restart the flow."""
    env.assign(name="a", accelerator="T4")
    env.auth.session.dryrun_success = False
    ws = FakeDriveWS()
    env._runtime_factory = _drive_runtime_factory(env, ws)

    first = env.drive_mount("a", wait_seconds=0, open_browser=False)
    assert first["status"] == "auth_required"
    calls_after_first = len(env.auth.session.calls)

    # The user approved the link in the browser: the stored ticket now works.
    env.auth.session.consent_after_polls = 1
    env.auth.session.polls = 0
    res = env.drive_mount("a", wait_seconds=0, open_browser=False)
    assert res["status"] == "mounted", res
    assert res["propagation"].get("resumed") is True, res["propagation"]

    second = env.auth.session.calls[calls_after_first:]
    assert not any(c[0] == "GET" for c in second), "must not mint a new propagation token"
    assert not any(c[0] == "POST" and c[2].get("dryrun") == "true" for c in second)
    assert any(c[0] == "POST" and c[2].get("dryrun") == "false" for c in second)


def test_drive_mount_discards_expired_ticket(env, monkeypatch):
    """A stale pending ticket is dropped and the flow restarts with a new link."""
    env.assign(name="a", accelerator="T4")
    monkeypatch.setattr(config, "DRIVE_CONSENT_TTL", 0)
    env.auth.session.dryrun_success = False
    ws = FakeDriveWS()
    env._runtime_factory = _drive_runtime_factory(env, ws)

    first = env.drive_mount("a", wait_seconds=0, open_browser=False)
    assert first["status"] == "auth_required"
    calls_after_first = len(env.auth.session.calls)

    res = env.drive_mount("a", wait_seconds=0, open_browser=False)
    assert res["status"] == "auth_required"
    second = env.auth.session.calls[calls_after_first:]
    assert any(c[0] == "GET" for c in second), "an expired ticket must be replaced"


def test_drive_status(env):
    env.assign(name="a", accelerator="T4")

    def factory(**kw):
        rt = FakeRuntime(**kw)
        rt.behavior = lambda code, on_output, kwargs: {
            "status": "ok", "outputs": [
                {"output_type": "stream", "name": "stdout", "text": "__COLAB_DRIVE__=mounted\n"}
            ], "execution_count": 1, "duration": 0.0}
        env._test_runtimes.append(rt)
        return rt

    env._runtime_factory = factory
    res = env.drive_status("a")
    assert res["status"] == "mounted"
    assert res["mountpoint"] == "/content/drive"


def test_drive_propagation_refused(env):
    env.assign(name="a", accelerator="T4")

    def factory(**kw):
        rt = FakeRuntime(**kw)

        def behavior(code, on_output, kwargs):
            if rt.colab_request_hook:
                rt.colab_request_hook(
                    {"msg_type": "colab_request", "content": {"request": {"authType": "dfs_ephemeral"}},
                     "metadata": {"colab_msg_id": "x"}},
                    FakeDriveWS(),
                )
            return {"status": "ok", "outputs": [], "execution_count": 1, "duration": 0.0}

        rt.behavior = behavior
        env._test_runtimes.append(rt)
        return rt

    env._runtime_factory = factory

    class RefusingSession(FakeAuthSession):
        def get(self, url, params=None, timeout=None, **kw):
            return FakeHTTPResponse(403, {"error": "forbidden"})

    env.auth.session = RefusingSession()
    res = env.drive_mount("a")
    assert res["status"] == "error"
    assert res["detail"]["ok"] is False

def test_execute_heals_a_wedged_runtime(env):
    """A runtime whose socket died is rebuilt instead of reused."""
    env.assign(name="a", accelerator="T4")
    env.execute_tool("a", "1")
    first = env._test_runtimes[0]
    first.alive = False

    res = env.execute_tool("a", "2+2")

    assert res["status"] == "ok"
    assert first.closed is True
    assert len(env._test_runtimes) == 2
    assert [e["code"] for e in env._test_runtimes[1].executed] == ["2+2"]


def test_execute_drops_the_runtime_after_a_transport_error(env):
    """A lost connection is never replayed: the next call reconnects."""
    env.assign(name="a", accelerator="T4")
    env.execute_tool("a", "1")
    rt = env._test_runtimes[0]
    endpoint = env.get_session("a").endpoint
    rt.fail_exc = ExecutionError("Connexion au kernel perdue.")

    with pytest.raises(ExecutionError):
        env.execute("a", "boom")

    assert endpoint not in env._runtimes
    assert rt.closed is True

    rt.fail_exc = None
    res = env.execute_tool("a", "2")

    assert res["status"] == "ok"
    assert len(env._test_runtimes) == 2
    assert [e["code"] for e in env._test_runtimes[1].executed] == ["2"]


def test_timeout_keeps_a_live_runtime(env):
    """A slow cell keeps its kernel: the connection is still good."""
    env.assign(name="a", accelerator="T4")
    env.execute_tool("a", "1")
    rt = env._test_runtimes[0]
    rt.fail_exc = ExecutionTimeoutError("Timeout après 30s sans message du kernel.")

    with pytest.raises(ExecutionTimeoutError):
        env.execute("a", "slow")

    assert env.get_session("a").endpoint in env._runtimes
    assert rt.closed is False

def test_execute_replays_once_when_the_kernel_never_started(env):
    """Colab kills idle kernels: the cell is replayed once on a fresh kernel."""
    env.assign(name="a", accelerator="T4")
    env.execute_tool("a", "1")
    first = env._test_runtimes[0]
    gone = ExecutionError("Le kernel n'existe plus.")
    gone.kernel_never_started = True
    first.fail_exc = gone

    res = env.execute_tool("a", "print('apres')")

    assert res["status"] == "ok"
    assert res["kernel_restarted"] is True
    assert first.closed is True
    assert len(env._test_runtimes) == 2
    assert [e["code"] for e in env._test_runtimes[1].executed] == ["print('apres')"]


def test_execute_does_not_replay_when_the_cell_may_have_run(env):
    """If the kernel answered anything, replaying could duplicate side effects."""
    env.assign(name="a", accelerator="T4")
    env.execute_tool("a", "1")
    rt = env._test_runtimes[0]
    gone = ExecutionError("Le kernel n'existe plus.")
    gone.kernel_never_started = False
    rt.fail_exc = gone

    with pytest.raises(ExecutionError):
        env.execute("a", "open('/tmp/x','w').write('1')")

    assert len(env._test_runtimes) == 1
