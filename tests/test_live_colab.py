"""Live end-to-end tests against real Google Colab runtimes.

Skipped by default.  Run with::

    $env:COLAB_MCP_LIVE = "1"
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_live_colab.py -q -s

They use the real OAuth token stored in ``~/.config/colab-mcp`` and allocate
real Colab runtimes (CPU and T4 GPU).  Session state is kept in a dedicated
directory so the production MCP state is not polluted, and every runtime is
released in teardown.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("COLAB_MCP_LIVE") != "1",
    reason="live Colab tests: set COLAB_MCP_LIVE=1 (uses real runtimes)",
)


def _state_dir() -> Path:
    base = Path(os.environ.get("COLAB_MCP_LIVE_STATE") or (Path(tempfile.gettempdir()) / "colab-mcp-live-state"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def _new_manager():
    from colab_mcp.auth import AuthManager
    from colab_mcp.manager import ColabManager
    from colab_mcp.store import SettingsStore, StateStore

    base = _state_dir()
    return ColabManager(
        auth=AuthManager(open_browser=False),
        store=StateStore(base / "sessions.json"),
        settings=SettingsStore(base / "settings.json"),
    )


def _stop_if_tracked(mgr, name: str) -> None:
    if mgr.store.get(name) is not None:
        try:
            mgr.stop(name)
        except Exception as exc:  # leftover cleanup must never mask the test
            print(f"[cleanup] stop({name}) failed: {exc}")


def _assign_or_skip(mgr, name: str, accelerator: str):
    """Allocate a runtime, or skip cleanly when the account pool is exhausted.

    A 412/503 is an account/usage condition (too many active sessions, GPU quota
    reached, temporary capacity shortage). It says nothing about the MCP server,
    so it must not be reported as a test failure.
    """
    from colab_mcp.errors import ColabMCPError

    try:
        created = mgr.assign(name=name, accelerator=accelerator, reuse_existing=False)
    except ColabMCPError as exc:
        status = getattr(exc, "status_code", None)
        if status in (412, 503) or exc.code == "too_many_assignments":
            pytest.skip(f"{accelerator} indisponible pour ce compte "
                        f"(HTTP {status or exc.code}): {exc}")
        raise
    assert created["status"] == "created", created
    return created


@pytest.fixture(scope="module")
def cpu_live():
    mgr = _new_manager()
    name = "live-cpu"
    _stop_if_tracked(mgr, name)
    created = _assign_or_skip(mgr, name, "CPU")
    print("\n[assign CPU]", json.dumps(created, indent=2, ensure_ascii=False))
    try:
        yield mgr, name
    finally:
        try:
            stopped = mgr.stop(name)
            print("\n[stop CPU]", json.dumps(stopped, ensure_ascii=False))
        except Exception as exc:
            print(f"\n[stop CPU] teardown error: {exc}")


# ------------------------------------------------------------------ execution
def test_live_cpu_assign_and_auth(cpu_live):
    mgr, name = cpu_live
    status = mgr.auth.status(probe=True)
    assert status["authenticated"] is True
    assert status["email"]
    st = mgr.status(name)
    assert st["endpoint"] and st["url"] and st["accelerator"]
    print("\n[status]", json.dumps(st, indent=2, ensure_ascii=False))
    ls = mgr.list_sessions()
    assert any(s["name"] == name for s in ls["sessions"])
    usage = mgr.usage()
    assert "ccu" in usage
    assert "notebook_url" in st and st["notebook_url"].startswith("https://colab.research.google.com/")
    # default-session routing when no name is given
    mgr.set_default_session(name)
    assert mgr.status()["name"] == name
    probe = mgr.execute_tool(None, "1 + 1", timeout=60)
    assert probe["status"] == "ok" and probe["result"] == "2"


def test_live_execute_basic_and_errors(cpu_live):
    mgr, name = cpu_live
    res = mgr.execute_tool(
        name,
        "import sys\nprint('hello colab live')\nprint('warn-line', file=sys.stderr)\n6 * 7",
        timeout=120,
    )
    print("\n[exec ok]", json.dumps(res, indent=2, ensure_ascii=False))
    assert res["status"] == "ok", res
    assert "hello colab live" in res["stdout"]
    assert "warn-line" in res["stderr"]
    assert res["result"] == "42"
    assert res["execution_count"] >= 1

    err = mgr.execute_tool(name, "1 / 0", timeout=60)
    assert err["status"] == "error"
    assert err["errors"][0]["ename"] == "ZeroDivisionError"

    # variable persistence across executions
    mgr.execute_tool(name, "persisted = 1234", timeout=60)
    res2 = mgr.execute_tool(name, "persisted + 1", timeout=60)
    assert res2["result"] == "1235"


def test_live_execute_async_and_wait(cpu_live):
    mgr, name = cpu_live
    job = mgr.execute_async(name, "import time\nprint('debut')\ntime.sleep(1.5)\nprint('fin')", timeout=120)
    mid = mgr.get_execution(job["job_id"])
    print("\n[async mid]", json.dumps(mid, ensure_ascii=False)[:300])
    assert mid["status"] in {"running", "done"}
    done = mgr.wait_execution(job["job_id"], timeout=120)
    print("\n[async job]", json.dumps(done, ensure_ascii=False)[:800])
    assert done["status"] == "done", done
    assert done["result"]["stdout"] == "debut\nfin\n"
    assert any(j["job_id"] == job["job_id"] for j in mgr.list_executions())


# ------------------------------------------------------------------ shell/system
def test_live_shell_and_system_info(cpu_live):
    mgr, name = cpu_live
    sh = mgr.shell("echo bonjour && pwd && echo err >&2", name=name, timeout=120)
    print("\n[shell]", json.dumps(sh, ensure_ascii=False))
    assert sh["status"] == "ok" and sh["exit_code"] == 0
    lines = sh["stdout"].splitlines()
    assert lines[0] == "bonjour"
    assert lines[1].startswith("/")  # kernel cwd is the runtime root
    assert "err" in sh["stderr"]
    # /content exists on every Colab VM even though the Jupyter root is /
    assert mgr.shell("test -d /content && echo yes", name=name, timeout=60)["stdout"].strip() == "yes"

    bad = mgr.shell("exit 3", name=name, timeout=60)
    assert bad["status"] == "error" and bad["exit_code"] == 3

    info = mgr.system_info(name)
    print("\n[sysinfo]", json.dumps(info, ensure_ascii=False)[:1200])
    assert info["python"].startswith("3.")
    assert isinstance(info["gpus"], list)

    pkgs = mgr.pip_list(name)
    assert pkgs["count"] > 0
    assert any(p["name"].lower() in {"pip", "torch"} for p in pkgs["packages"])


def test_live_pip_install(cpu_live):
    mgr, name = cpu_live
    inst = mgr.pip_install(["cowsay"], name=name)
    print("\n[pip_install]", inst["status"], inst["stdout_tail"][-300:])
    assert inst["status"] == "ok", inst
    res = mgr.execute_tool(name, "import cowsay\nprint(cowsay.__name__)", timeout=120)
    assert res["status"] == "ok" and "cowsay" in res["stdout"], res
    listed = mgr.pip_list(name)
    assert any(p["name"].lower() == "cowsay" for p in listed["packages"])
    with pytest.raises(Exception) as excinfo:
        mgr.pip_install(["; rm -rf /"], name=name)
    assert "invalide" in str(excinfo.value).lower()


# ------------------------------------------------------------------ files
def test_live_files_crud(cpu_live, tmp_path):
    mgr, name = cpu_live
    root = f"live_test_{uuid.uuid4().hex[:8]}"
    mgr.fs_mkdir(f"{root}/sub", name=name)

    # fs_write auto-creates parents
    w = mgr.fs_write(f"{root}/sub/hello.txt", "héllo colab live\n", name=name)
    assert w["size"] == len("héllo colab live\n".encode("utf-8"))
    r = mgr.fs_read(f"{root}/sub/hello.txt", name=name)
    assert r["content"] == "héllo colab live\n"
    assert r["encoding"] == "utf-8"

    ex = mgr.fs_exists(f"{root}/sub/hello.txt", name=name)
    assert ex["exists"] is True
    assert mgr.fs_exists(f"{root}/ghost.txt", name=name)["exists"] is False

    ls = mgr.fs_ls(f"{root}/sub", name=name)
    assert [e["name"] for e in ls["entries"]] == ["hello.txt"], ls

    # glob through kernel (workspace cwd == /content)
    matches = mgr.fs_glob(f"{root}/**/*.txt", name=name)["matches"]
    assert any(m.replace("\\", "/") == f"{root}/sub/hello.txt" for m in matches), matches

    # local -> remote -> local round trip with binary payload
    src = tmp_path / "payload.bin"
    raw = bytes(range(256)) * 256  # 64 KiB
    src.write_bytes(raw)
    up = mgr.fs_upload(str(src), f"{root}/sub/payload.bin", name=name)
    assert up["size"] == len(raw)
    dst = tmp_path / "out" / "payload.bin"
    down = mgr.fs_download(f"{root}/sub/payload.bin", str(dst), name=name)
    assert down["size"] == len(raw)
    assert dst.read_bytes() == raw

    # shell sees the same filesystem
    sh = mgr.shell(f"wc -c < {root}/sub/payload.bin", name=name, timeout=60)
    assert sh["stdout"].strip() == str(len(raw))

    # move / delete
    moved = mgr.fs_move(f"{root}/sub/hello.txt", f"{root}/hello_moved.txt", name=name)
    assert moved["action"] == "moved"
    assert mgr.fs_exists(f"{root}/hello_moved.txt", name=name)["exists"] is True
    assert mgr.fs_exists(f"{root}/sub/hello.txt", name=name)["exists"] is False

    mgr.fs_delete(f"{root}/hello_moved.txt", name=name)
    assert mgr.fs_exists(f"{root}/hello_moved.txt", name=name)["exists"] is False

    with pytest.raises(FileNotFoundError):
        mgr.fs_read(f"{root}/nope.txt", name=name)


# ------------------------------------------------------------------ notebooks
def test_live_notebook_run(cpu_live, tmp_path):
    mgr, name = cpu_live
    nb_path = tmp_path / "live.ipynb"
    mgr.notebook_create(str(nb_path), cells=[
        {"cell_type": "markdown", "source": "# Live notebook"},
        {"cell_type": "code", "source": "a = 20"},
        {"cell_type": "code", "source": "print('somme', a + 22)\na + 22"},
    ])
    res = mgr.notebook_run(str(nb_path), name=name, timeout=120)
    print("\n[notebook run]", json.dumps(res, ensure_ascii=False)[:800])
    assert res["status"] == "ok", res
    assert res["saved"] is True
    assert "somme 42" in res["cells"][1]["summary"]["stdout"]

    saved = json.loads(nb_path.read_text(encoding="utf-8"))
    assert saved["cells"][2]["outputs"], saved["cells"][2]
    kinds = {o["output_type"] for o in saved["cells"][2]["outputs"]}
    assert "stream" in kinds and "execute_result" in kinds
    assert saved["cells"][1]["execution_count"] >= 1

    # editing helpers work on the notebook
    added = mgr.notebook_add_cell(str(nb_path), "b = 7", cell_type="code")
    assert added["cell_count"] == 4
    read = mgr.notebook_read(str(nb_path))
    assert read["cell_count"] == 4
    assert read["cells"][3]["source"] == "b = 7"

    mgr.notebook_edit_cell(str(nb_path), 3, source="b = 99")
    assert mgr.notebook_read(str(nb_path))["cells"][3]["source"] == "b = 99"

    mgr.notebook_move_cell(str(nb_path), 3, 1)
    assert mgr.notebook_read(str(nb_path))["cells"][1]["source"] == "b = 99"

    deleted = mgr.notebook_delete_cell(str(nb_path), 1)
    assert deleted["cell_count"] == 3
    assert mgr.notebook_read(str(nb_path))["cells"][1]["source"] == "a = 20"

    exported = mgr.notebook_export(str(nb_path))
    script = Path(exported["script_path"]).read_text(encoding="utf-8")
    assert "print('somme', a + 22)" in script
    print("\n[notebook export]", exported)


# ------------------------------------------------------------------ drive
@pytest.mark.skipif(
    os.environ.get("COLAB_MCP_LIVE_DRIVE") != "1",
    reason="Drive mount opens a Google consent screen: set COLAB_MCP_LIVE_DRIVE=1 to run",
)
def test_live_drive_mount(cpu_live):
    mgr, name = cpu_live
    before = mgr.drive_status(name)
    print("\n[drive_status before]", before)
    assert before["status"] in {"absent", "dir"}
    wait = float(os.environ.get("COLAB_MCP_DRIVE_WAIT", "240"))
    res = mgr.drive_mount(name, wait_seconds=wait)
    print("\n[drive_mount]", json.dumps(res, ensure_ascii=False)[:2500])
    if res["status"] == "auth_required":
        pytest.skip("Drive consent not granted in time: " + str(res.get("auth_url")))
    assert res["status"] == "mounted", res
    after = mgr.drive_status(name)
    assert after["status"] == "mounted", after
    ls = mgr.shell("ls -la /content/drive/MyDrive 2>&1 | head -8", name=name, timeout=60)
    print("\n[drive ls]", ls["stdout"][:500])
    assert ls["exit_code"] == 0, ls


# ------------------------------------------------------------------ tpu
@pytest.mark.skipif(
    os.environ.get("COLAB_MCP_LIVE_TPU") != "1",
    reason="TPU allocation is slow/quota-bound: set COLAB_MCP_LIVE_TPU=1 to run",
)
def test_live_tpu_assignment():
    """A TPU v5e-1 runtime allocates and runs a real computation on the TPU."""
    mgr = _new_manager()
    name = "live-tpu"
    _stop_if_tracked(mgr, name)
    try:
        created = _assign_or_skip(mgr, name, "V5E1")
        session = created["session"]
        print("\n[assign TPU]", json.dumps(session, ensure_ascii=False)[:700])
        assert session["variant"] == "TPU", session
        assert session["accelerator"].upper().startswith("V5"), session

        probe = mgr.execute_tool(
            name,
            "import json, os, torch\n"
            "info = {'accel': os.environ.get('TPU_ACCELERATOR_TYPE', '-'),\n"
            "        'torch': torch.__version__}\n"
            "try:\n"
            "    dev = torch.device('tpu')\n"
            "    a = torch.ones((8, 8), device=dev)\n"
            "    b = torch.ones((8, 8), device=dev)\n"
            "    info['device'] = str(a.device)\n"
            "    info['sum'] = float(a.sum())\n"
            "    info['matmul'] = float((a @ b).sum())\n"
            "except Exception as e:\n"
            "    info['error'] = type(e).__name__ + ': ' + str(e)[:200]\n"
            "print('__TPU__' + json.dumps(info))\n",
            timeout=300,
        )
        print("\n[tpu probe]", json.dumps(probe, ensure_ascii=False)[:800])
        assert probe["status"] == "ok", probe

        line = next(
            (l for l in (probe.get("stdout") or "").splitlines() if l.startswith("__TPU__")),
            "",
        )
        assert line, probe
        info = json.loads(line[len("__TPU__"):])
        assert info.get("accel") == "v5e-1", info
        # torch-tpu is the supported stack on this image (torch_xla is absent
        # and installing it breaks the runtime with an _XLAC ABI error).
        if info.get("error"):
            pytest.skip("torch-tpu unavailable on this VM: " + info["error"])
        assert info["device"] == "tpu:0", info
        assert info["sum"] == 64.0, info
        assert info["matmul"] == 512.0, info
    finally:
        _stop_if_tracked(mgr, name)


# ------------------------------------------------------------------ lifecycle
def test_live_kernel_lifecycle(cpu_live):
    mgr, name = cpu_live
    ka = mgr.keepalive(name)
    print("\n[keepalive]", ka)
    assert ka["status"] == "ok", ka
    assert ka["kernel_id"]

    info = mgr.kernel_info(name)
    print("\n[kernel_info]", json.dumps(info, ensure_ascii=False)[:600])
    assert info["kernel_id"]
    assert info["model"]["id"] == info["kernel_id"]

    # interrupt a long-running async execution
    job = mgr.execute_async(name, "import time\ntime.sleep(60)\nprint('jamais')", timeout=120)
    time.sleep(2.0)
    intr = mgr.interrupt(name)
    assert intr is not None
    done = mgr.wait_execution(job["job_id"], timeout=60)
    print("\n[interrupted]", json.dumps(done, ensure_ascii=False)[:400])
    assert done["status"] == "error", done
    assert any(e.get("ename") == "KeyboardInterrupt" for e in done["result"]["errors"])

    # kernel usable after interrupt
    ok = None
    for _ in range(5):
        time.sleep(1.0)
        ok = mgr.execute_tool(name, "print('apres interrupt')", timeout=60)
        if ok["status"] == "ok":
            break
    assert ok["status"] == "ok", ok

    # restart wipes namespace and keeps the connection usable
    mgr.execute_tool(name, "marker = 'before-restart'", timeout=60)
    restart = mgr.restart_kernel(name)
    print("\n[restart]", restart)
    assert restart["status"] == "restarted"
    after = None
    for _ in range(6):
        time.sleep(1.0)
        after = mgr.execute_tool(name, "print('fresh')", timeout=60)
        if after["status"] == "ok":
            break
    assert after["status"] == "ok", after
    assert "fresh" in after["stdout"]
    gone = mgr.execute_tool(name, "marker", timeout=60)
    assert gone["status"] == "error" and gone["errors"][0]["ename"] == "NameError"


# ------------------------------------------------------------------ GPU
@pytest.fixture(scope="module")
def gpu_live():
    mgr = _new_manager()
    name = "live-gpu"
    _stop_if_tracked(mgr, name)
    created = _assign_or_skip(mgr, name, "T4")
    print("\n[assign T4]", json.dumps(created, indent=2, ensure_ascii=False))
    try:
        yield mgr, name
    finally:
        try:
            stopped = mgr.stop(name)
            print("\n[stop GPU]", json.dumps(stopped, ensure_ascii=False))
        except Exception as exc:
            print(f"\n[stop GPU] teardown error: {exc}")


def test_live_gpu_t4(gpu_live):
    mgr, name = gpu_live
    gpu = mgr.gpu_info(name)
    print("\n[gpu_info]", json.dumps(gpu, indent=2, ensure_ascii=False)[:1200])
    assert gpu["nvidia_smi"] is True, gpu
    assert gpu["gpus"], gpu
    assert any("T4" in str(g.get("name", "")) for g in gpu["gpus"]), gpu

    res = mgr.execute_tool(name, "import torch\nprint(torch.__version__)\nprint(torch.cuda.is_available())\nprint(torch.cuda.get_device_name(0))", timeout=180)
    print("\n[torch]", json.dumps(res, ensure_ascii=False)[:600])
    assert res["status"] == "ok", res
    assert "True" in res["stdout"]
    assert "T4" in res["stdout"]

    compute = mgr.execute_tool(
        name,
        "import torch\nx = torch.randn(1024, 1024, device='cuda')\ny = x @ x.T\nprint(float(y.mean()))",
        timeout=180,
    )
    assert compute["status"] == "ok", compute


# ------------------------------------------------------------------ MCP stdio
def test_live_mcp_stdio_end_to_end():
    """Launch the real MCP server over stdio (as opencode does) and drive it."""
    import sys

    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    project = Path(__file__).resolve().parents[1]
    session_name = "mcp-e2e"
    drive_result: dict = {}
    assign_state: dict = {}

    async def run() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "colab_mcp"],
            cwd=str(project),
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )

        async def call(client, tool_name: str, **arguments):
            res = await client.call_tool(tool_name, arguments, read_timeout_seconds=420)
            assert not res.is_error, res
            text = res.content[0].text if res.content else ""
            data = json.loads(text)
            print(f"\n[mcp:{tool_name}] ok={data.get('ok')} keys={sorted(data)[:10]}")
            return data

        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = {t.name for t in tools.tools}
                assert len(names) == 48, sorted(names)

                st = await call(session, "colab_auth_status", probe=True)
                assert st["ok"] is True and st["authenticated"] is True

                acc = await call(session, "colab_accelerators")
                assert acc["ok"] is True
                assert isinstance(acc.get("accelerators"), list) and acc["accelerators"], acc

                try:
                    await call(session, "colab_runtime_stop", session=session_name)
                except Exception:
                    pass
                created = await call(
                    session, "colab_runtime_assign",
                    name=session_name, accelerator="CPU", reuse_existing=False,
                )
                assign_state["result"] = created
                if created.get("ok") is not True:
                    return  # asserted after the run so a quota refusal can skip

                ex = await call(
                    session, "colab_execute",
                    session=session_name,
                    code="print('via mcp stdio')\n6 * 7",
                    timeout=120,
                )
                assert ex["ok"] is True and ex["status"] == "ok", ex
                assert "via mcp stdio" in ex["stdout"]
                assert ex["result"] == "42"

                # error reporting is normalized
                err = await call(session, "colab_execute", session=session_name, code="1/0")
                assert err["ok"] is True and err["status"] == "error"
                assert err["errors"][0]["ename"] == "ZeroDivisionError"

                # unknown session is a clean domain error
                nf = await call(session, "colab_runtime_status", session="pas-de-session")
                assert nf["ok"] is False and nf.get("code") == "session_not_found", nf

                kinfo = await call(session, "colab_kernel_info", session=session_name)
                assert kinfo["ok"] is True and kinfo["kernel_id"]
                nurl = await call(session, "colab_runtime_notebook_url", session=session_name)
                assert nurl["ok"] is True and "colab.research.google.com" in nurl["url"]
                sysi = await call(session, "colab_system_info", session=session_name)
                assert sysi["ok"] is True and sysi["python"].startswith("3.")

                dst = await call(session, "colab_drive_status", session=session_name)
                assert dst["ok"] is True and dst["status"] in {"absent", "dir", "mounted"}
                # Mounting Drive opens a Google consent screen for the account.
                # It is opt-in so a normal live run never spams the operator.
                if os.environ.get("COLAB_MCP_LIVE_DRIVE") == "1":
                    dm = await call(
                        session, "colab_drive_mount",
                        session=session_name,
                        wait_seconds=float(os.environ.get("COLAB_MCP_DRIVE_WAIT", "240")),
                    )
                    drive_result["mount"] = dm
                    if dm.get("status") != "auth_required":
                        assert dm["status"] == "mounted", dm
                        dst2 = await call(session, "colab_drive_status", session=session_name)
                        assert dst2["ok"] is True and dst2["status"] == "mounted", dst2
                        drv_ls = await call(
                            session, "colab_shell",
                            session=session_name, command="ls /content/drive/MyDrive | head -3",
                        )
                        assert drv_ls["ok"] is True and drv_ls["exit_code"] == 0, drv_ls

                usage = await call(session, "colab_runtime_usage")
                assert usage["ok"] is True and "ccu" in usage
                rl = await call(session, "colab_runtime_list", sync=False)
                assert any(s["name"] == session_name for s in rl["sessions"])

                wrote = await call(
                    session, "colab_fs_write",
                    session=session_name, path="mcp_e2e/hello.txt", content="depuis mcp",
                )
                assert wrote["ok"] is True
                read = await call(
                    session, "colab_fs_read", session=session_name, path="mcp_e2e/hello.txt"
                )
                assert read["ok"] is True and read["content"] == "depuis mcp"

                job = await call(
                    session, "colab_execute_async", session=session_name,
                    code="import time\nprint('async via mcp')\ntime.sleep(0.3)\nprint('done')",
                )
                assert job["ok"] is True and job["job_id"]
                done = await call(session, "colab_execution_wait", job_id=job["job_id"], timeout=120)
                assert done["ok"] is True and done["status"] == "done"
                assert "async via mcp" in done["result"]["stdout"]
                st_job = await call(session, "colab_execution_status", job_id=job["job_id"])
                assert st_job["ok"] is True and st_job["status"] == "done"
                jobs = await call(session, "colab_executions_list")
                assert jobs["ok"] is True and jobs["count"] >= 1

                sh = await call(session, "colab_shell", session=session_name, command="echo shell-mcp")
                assert sh["ok"] is True and sh["stdout"] == "shell-mcp\n"

                stopped = await call(session, "colab_runtime_stop", session=session_name)
                assert stopped["ok"] is True and stopped["stopped"]

    anyio.run(run)

    assigned = assign_state.get("result") or {}
    if assigned.get("ok") is not True:
        status = assigned.get("status_code")
        if status in (412, 503) or assigned.get("code") in {
            "too_many_assignments", "TooManyAssignmentsError"
        }:
            pytest.skip(f"CPU indisponible pour ce compte: {assigned.get('error')}")
        pytest.fail(f"colab_runtime_assign a échoué: {assigned}")

    mount = drive_result.get("mount")
    if mount is None:
        pytest.skip("Drive mount not exercised (set COLAB_MCP_LIVE_DRIVE=1 to enable)")
    if mount.get("status") == "auth_required":
        pytest.skip("Drive consent not granted in time: " + str(mount.get("auth_url")))
    assert mount["status"] == "mounted", mount
