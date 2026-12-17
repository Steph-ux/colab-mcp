"""Real integration tests against a local ``jupyter_server``.

These tests exercise the same transports used against Google Colab:
* ``ContentsClient`` -> real Jupyter contents HTTP API
* ``ColabRuntime``   -> real Jupyter kernel websocket (jupyter-kernel-client)
* ``ColabManager``   -> full stack (assign mocked at HTTP layer only)
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest
import requests

from colab_mcp.contents import ContentsClient
from colab_mcp.runtime import ColabRuntime

TOKEN = "testtoken"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _has_python3_kernel() -> bool:
    """A real jupyter_server can only launch a kernel that has a kernelspec."""
    try:
        from jupyter_client.kernelspec import KernelSpecManager
    except ImportError:  # jupyter_client ships with the runtime dependencies
        return False
    try:
        return "python3" in KernelSpecManager().find_kernel_specs()
    except Exception:  # a broken kernels directory means "no kernel"
        return False


@pytest.fixture(scope="module")
def jupyter_server(tmp_path_factory):
    if not _has_python3_kernel():
        pytest.skip(
            "no python3 kernelspec: install the dev extra "
            "(pip install -e '.[dev]', which pulls ipykernel)"
        )
    root = tmp_path_factory.mktemp("jupyter-root")
    log_dir = tmp_path_factory.mktemp("jupyter-log")
    log_path = log_dir / "server.log"
    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    port = _free_port()
    cmd = [
        sys.executable, "-m", "jupyter_server",
        "--no-browser",
        "--ServerApp.open_browser=False",
        "--ServerApp.ip=127.0.0.1",
        f"--ServerApp.port={port}",
        "--ServerApp.port_retries=0",
        f"--IdentityProvider.token={TOKEN}",
        "--ServerApp.disable_check_xsrf=True",
        f"--ServerApp.root_dir={root}",
        "--ServerApp.log_level=WARN",
    ]
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    # Never use a PIPE: kernel children inherit the handle, and once the
    # 4-64 KB pipe buffer fills every writer (server included) blocks forever.
    proc = subprocess.Popen(
        cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True, env=env,
        cwd=str(root),  # kernels inherit the server cwd, like /content on Colab
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 60
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            log_file.flush()
            out = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"jupyter_server exited early ({proc.returncode}):\n{out}")
        try:
            resp = requests.get(f"{url}/api/status", params={"token": TOKEN}, timeout=2)
            if resp.ok:
                ready = True
                break
        except requests.RequestException:
            pass
        time.sleep(0.3)
    if not ready:
        proc.terminate()
        log_file.flush()
        out = log_path.read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(f"jupyter_server not ready after 60s:\n{out}")
    try:
        yield {"url": url, "root": root, "port": port, "log": log_path}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_file.close()


def test_server_requires_token(jupyter_server):
    resp = requests.get(f"{jupyter_server['url']}/api/status", timeout=5)
    assert resp.status_code in (403, 401)


# ------------------------------------------------------------------ contents
def test_contents_full_crud_against_real_jupyter(jupyter_server, tmp_path):
    root: Path = jupyter_server["root"]
    client = ContentsClient(jupyter_server["url"], "fake-proxy-token", auth_token=TOKEN)

    # mkdir + nested file write
    client.mkdir("work")
    assert (root / "work").is_dir()
    client.mkdir("work/sub")
    assert (root / "work" / "sub").is_dir()
    written = client.write_text("work/sub/hello.txt", "héllo colab")
    assert written["type"] == "file"
    assert (root / "work" / "sub" / "hello.txt").read_text(encoding="utf-8") == "héllo colab"

    # list + stat + exists
    entries = client.list_entries("work/sub")
    assert [e["name"] for e in entries] == ["hello.txt"]
    st = client.stat("work/sub/hello.txt")
    assert st["type"] == "file" and st["size"] > 0
    assert client.exists("work/sub/hello.txt") is True
    assert client.exists("work/sub/ghost.txt") is False

    # read text
    data = client.read_bytes("work/sub/hello.txt")
    assert data["bytes"] == "héllo colab".encode("utf-8")

    # binary upload / download round trip
    src = tmp_path / "upload.bin"
    raw = bytes(range(256)) * 8
    src.write_bytes(raw)
    up = client.upload(src, "work/upload.bin")
    assert up["size"] == 2048
    assert (root / "work" / "upload.bin").read_bytes() == raw
    dst = tmp_path / "nested" / "download.bin"
    down = client.download("work/upload.bin", dst)
    assert down["size"] == 2048
    assert dst.read_bytes() == raw

    # rename
    client.rename("work/upload.bin", "work/renamed.bin")
    assert not (root / "work" / "upload.bin").exists()
    assert (root / "work" / "renamed.bin").read_bytes() == raw

    # delete + 404 mapping
    client.delete("work/renamed.bin")
    assert not (root / "work" / "renamed.bin").exists()
    with pytest.raises(FileNotFoundError):
        client.read_bytes("work/renamed.bin")
    with pytest.raises(IsADirectoryError):
        client.read_bytes("work/sub")


# ------------------------------------------------------------------- runtime
def test_runtime_execute_lifecycle_against_real_jupyter(jupyter_server):
    events = {"kernel": None, "session": None}
    rt = ColabRuntime(
        url=jupyter_server["url"],
        token=TOKEN,
        on_kernel_started=lambda kid: events.__setitem__("kernel", kid),
        on_session_started=lambda sid: events.__setitem__("session", sid),
    )
    # Hook installed before connecting: non-colab traffic must pass through.
    rt.colab_request_hook = lambda msg, ws: False
    try:
        res = rt.execute("print('hello colab'); 6 * 7", timeout=60)
        assert res["status"] == "ok", res
        assert res["execution_count"] == 1
        assert any(o.get("output_type") == "stream" and o.get("name") == "stdout"
                   and o.get("text") == "hello colab\n" for o in res["outputs"])
        assert any(o.get("output_type") == "execute_result"
                   and o.get("data", {}).get("text/plain") == "42" for o in res["outputs"])
        assert rt.kernel_id
        assert events["kernel"] == rt.kernel_id
        assert events["session"]

        # Variable persistence + streaming callback
        streamed: list[dict] = []
        res2 = rt.execute("x = 41\nprint('step')\nx + 1", timeout=60, on_output=streamed.append)
        assert res2["status"] == "ok"
        assert res2["execution_count"] == 2
        assert any(o.get("text") == "step\n" for o in streamed)
        assert any(o.get("output_type") == "execute_result"
                   and o.get("data", {}).get("text/plain") == "42" for o in res2["outputs"])

        # stderr stream
        res_err_stream = rt.execute("import sys; print('warn!', file=sys.stderr)", timeout=60)
        assert res_err_stream["status"] == "ok"
        assert any(o.get("output_type") == "stream" and o.get("name") == "stderr"
                   and "warn!" in o.get("text", "") for o in res_err_stream["outputs"])

        # Python exception -> error output with traceback
        res_err = rt.execute("1 / 0", timeout=60)
        assert res_err["status"] == "error"
        assert res_err["ename"] == "ZeroDivisionError"
        assert any(o.get("output_type") == "error" and o.get("ename") == "ZeroDivisionError"
                   for o in res_err["outputs"])

        # silent execution does not bump execution_count
        res_silent = rt.execute("y = 123", timeout=60, silent=True, store_history=False)
        assert res_silent["status"] == "ok"
        assert res_silent["execution_count"] is None or res_silent["execution_count"] < 10

        # interactive stdin via hook
        prompts: list[str] = []

        def answer(prompt: str) -> str:
            prompts.append(prompt)
            return "Alice"

        res_stdin = rt.execute(
            "name = input('Name? ')\nprint('Hi ' + name)", timeout=60,
            allow_stdin=True, stdin_hook=answer,
        )
        assert res_stdin["status"] == "ok", res_stdin
        assert prompts == ["Name? "]
        assert any("Hi Alice" in o.get("text", "") for o in res_stdin["outputs"])

        # interrupt a long running cell from another thread
        box: dict = {}

        def run_sleep():
            try:
                box["result"] = rt.execute("import time; time.sleep(30); print('done')", timeout=60)
            except Exception as exc:  # pragma: no cover - diagnostic
                box["error"] = exc

        worker = threading.Thread(target=run_sleep)
        worker.start()
        time.sleep(1.5)
        rt.interrupt()
        worker.join(timeout=30)
        assert not worker.is_alive()
        assert "result" in box, box
        assert box["result"]["status"] == "error"
        assert box["result"]["ename"] == "KeyboardInterrupt"

        # restart: kernel state is reset
        rt.restart(timeout=30)
        res_after = rt.execute("print('fresh')", timeout=60)
        assert res_after["status"] == "ok"
        assert any(o.get("text") == "fresh\n" for o in res_after["outputs"])
        res_gone = rt.execute("print(x)", timeout=60)
        assert res_gone["status"] == "error"
        assert res_gone["ename"] == "NameError"

        # kernel model helpers
        model = rt.refresh_kernel_model()
        assert model and model["id"] == rt.kernel_id
        kernels = rt.list_kernels()
        assert any(k["id"] == rt.kernel_id for k in kernels)
    finally:
        kid = rt.kernel_id
        rt.close(shutdown_kernel=True)

    # Kernel shut down on the server
    time.sleep(0.5)
    resp = requests.get(f"{jupyter_server['url']}/api/kernels", params={"token": TOKEN}, timeout=10)
    assert resp.ok
    assert all(k["id"] != kid for k in resp.json())


# ------------------------------------------------------------- full stack
class _StaticAuth:
    def __init__(self):
        self.session = requests.Session()

    def credentials(self):
        return object()

    def authorized_session(self):
        return self.session


class _StaticClient:
    """Colab control-plane fake: assigns a runtime pointing at local Jupyter."""

    def __init__(self, info):
        self.info = info
        self.unassigned: list[str] = []

    def assign(self, **kwargs):
        return self.info

    def list_assignments(self):
        return [] if self.info.endpoint in self.unassigned else [self.info]

    def unassign(self, endpoint):
        self.unassigned.append(endpoint)

    def ccu_info(self):
        return {"balance": 0}


def test_manager_full_stack_against_real_jupyter(jupyter_server, tmp_path):
    from datetime import datetime, timedelta, timezone

    from colab_mcp.client import AssignmentInfo
    from colab_mcp.manager import ColabManager
    from colab_mcp.store import SettingsStore, StateStore

    root: Path = jupyter_server["root"]
    info = AssignmentInfo(
        endpoint="ep-local",
        token=TOKEN,
        url=jupyter_server["url"],
        expires_at=datetime.now(timezone.utc) + timedelta(hours=2),
        variant="DEFAULT",
        accelerator="NONE",
        machine_shape="STANDARD",
    )
    client = _StaticClient(info)
    mgr = ColabManager(
        auth=_StaticAuth(),  # type: ignore[arg-type]
        store=StateStore(tmp_path / "sessions.json"),
        settings=SettingsStore(tmp_path / "settings.json"),
        client_factory=lambda: client,
        contents_factory=lambda url, token: ContentsClient(url, token, auth_token=TOKEN),
    )

    created = mgr.assign(name="live", accelerator="CPU")
    assert created["status"] == "created"
    try:
        # -- execution through the real kernel
        # Bounded on purpose: a first print must not eat the 300 s prod
        # default, so a wedged kernel fails the test with a clear traceback.
        res = mgr.execute_tool("live", "print('depuis kernel'); 3 * 3", timeout=60)
        assert res["status"] == "ok"
        assert res["stdout"] == "depuis kernel\n"
        assert res["result"] == "9"
        assert res["session"] == "live"

        # -- async job
        job = mgr.execute_async("live", "import time\nprint('debut')\ntime.sleep(0.2)\nprint('fin')")
        done = mgr.wait_execution(job["job_id"], timeout=30)
        assert done["status"] == "done", done
        assert done["result"]["stdout"] == "debut\nfin\n"
        assert mgr.list_executions()[0]["job_id"] == job["job_id"]

        # -- fs operations against the real Jupyter contents API
        mgr.fs_mkdir("dir/sub")
        assert (root / "dir" / "sub").is_dir()
        w = mgr.fs_write("dir/sub/x.py", "print('x')\n")
        assert w["size"] == len("print('x')\n")
        assert (root / "dir" / "sub" / "x.py").read_text(encoding="utf-8") == "print('x')\n"
        assert mgr.fs_read("dir/sub/x.py")["content"] == "print('x')\n"
        assert mgr.fs_exists("dir/sub/x.py")["exists"] is True
        ls = mgr.fs_ls("dir/sub")
        assert [e["name"] for e in ls["entries"]] == ["x.py"]

        matches = mgr.fs_glob("**/*.py")["matches"]
        assert any(m.replace("\\", "/") == "dir/sub/x.py" for m in matches), matches

        mgr.fs_move("dir/sub/x.py", "dir/moved.py")
        assert (root / "dir" / "moved.py").exists()
        assert not (root / "dir" / "sub" / "x.py").exists()

        src = tmp_path / "local.bin"
        src.write_bytes(bytes(range(256)))
        up = mgr.fs_upload(str(src), "dir/up.bin")
        assert up["size"] == 256
        dst = tmp_path / "downloaded.bin"
        mgr.fs_download("dir/up.bin", str(dst))
        assert dst.read_bytes() == bytes(range(256))

        mgr.fs_delete("dir/moved.py")
        assert not (root / "dir" / "moved.py").exists()

        # -- shell
        sh = mgr.shell("echo bonjour")
        assert sh["status"] == "ok" and sh["exit_code"] == 0
        assert sh["stdout"] == "bonjour\n"
        bad = mgr.shell("exit 3")
        assert bad["status"] == "error" and bad["exit_code"] == 3

        # -- system / pip
        sysinfo = mgr.system_info("live")
        assert sysinfo["python"].startswith("3.")
        assert isinstance(sysinfo["gpus"], list)
        gpu = mgr.gpu_info("live")
        assert gpu["nvidia_smi"] is False
        pkgs = mgr.pip_list("live")
        assert pkgs["count"] > 0
        assert any(p["name"].lower() == "pip" for p in pkgs["packages"])
        inst = mgr.pip_install(["requests"], name="live")
        assert inst["status"] == "ok", inst

        # -- notebook run on the real kernel
        nb_path = tmp_path / "real.ipynb"
        mgr.notebook_create(str(nb_path), cells=[
            {"cell_type": "markdown", "source": "# Titre"},
            {"cell_type": "code", "source": "a = 20"},
            {"cell_type": "code", "source": "print('somme', a + 22)"},
        ])
        nb_res = mgr.notebook_run(str(nb_path), name="live")
        assert nb_res["status"] == "ok", nb_res
        assert nb_res["saved"] is True
        assert "somme 42" in nb_res["cells"][1]["summary"]["stdout"]
        import json

        saved = json.loads(nb_path.read_text(encoding="utf-8"))
        out0 = saved["cells"][2]["outputs"][0]
        assert out0["output_type"] == "stream"
        text0 = "".join(out0["text"]) if isinstance(out0["text"], list) else out0["text"]
        assert "somme 42" in text0

        # -- keepalive / kernel info / status
        ka = mgr.keepalive("live")
        assert ka["status"] == "ok", ka
        info_res = mgr.kernel_info("live")
        assert info_res["kernel_id"]
        assert info_res["model"]["id"] == info_res["kernel_id"]
        assert mgr.status("live")["connected"] is True

        # -- interrupt a long async job
        long_job = mgr.execute_async("live", "import time; time.sleep(30)", timeout=60)
        time.sleep(1.5)
        mgr.interrupt("live")
        interrupted = mgr.wait_execution(long_job["job_id"], timeout=30)
        assert interrupted["status"] == "error", interrupted
        time.sleep(1.5)

        # -- restart kernel
        restart = mgr.restart_kernel("live")
        assert restart["status"] == "restarted"
        after = mgr.execute_tool("live", "print('repart')")
        assert after["status"] == "ok" or after["status"] == "aborted"
        if after["status"] == "aborted":
            after = mgr.execute_tool("live", "print('repart')")
        assert after["status"] == "ok" and after["stdout"] == "repart\n"
    finally:
        stopped = mgr.stop("live")
    assert stopped["stopped"][0]["name"] == "live"
    assert client.unassigned == ["ep-local"]
    assert mgr.store.list() == {}


def test_runtime_timeout_against_real_jupyter(jupyter_server):
    from colab_mcp.errors import ExecutionTimeoutError

    rt = ColabRuntime(url=jupyter_server["url"], token=TOKEN)
    try:
        # Warm up first: kernel spawn/handshake is outside the scope of the
        # timeout assertion (it can be slow on loaded Windows machines).
        warm = rt.execute("1 + 1", timeout=90)
        assert warm["status"] == "ok", warm

        start = time.monotonic()
        with pytest.raises(ExecutionTimeoutError) as exc_info:
            rt.execute("import time; time.sleep(5)", timeout=1.0)
        elapsed = time.monotonic() - start
        assert elapsed < 10
        assert "Timeout" in str(exc_info.value)
        # kernel still usable after the timeout
        rt.interrupt()
        res = None
        for _ in range(5):
            time.sleep(1.0)
            res = rt.execute("1 + 1", timeout=30)
            if res["status"] == "ok":
                break
        assert res["status"] == "ok", res
    finally:
        rt.close(shutdown_kernel=True)
