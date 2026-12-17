"""Tests for the MCP server layer: tool registration and invocation."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from colab_mcp.auth import AuthManager, TokenStore
from colab_mcp.client import AssignmentInfo
from colab_mcp.manager import ColabManager
from colab_mcp.server import build_server
from colab_mcp.store import SettingsStore, StateStore

from test_manager import FakeAuth, FakeClient, FakeContents, FakeRuntime, make_info

EXPECTED_TOOLS = {
    "colab_accelerators",
    "colab_auth_status", "colab_auth_login", "colab_auth_poll", "colab_auth_complete",
    "colab_auth_wait", "colab_auth_logout",
    "colab_runtime_assign", "colab_runtime_list", "colab_runtime_status",
    "colab_runtime_set_default", "colab_runtime_stop", "colab_runtime_keepalive",
    "colab_runtime_usage", "colab_runtime_notebook_url",
    "colab_execute", "colab_execute_async", "colab_execution_status",
    "colab_execution_wait", "colab_executions_list",
    "colab_interrupt", "colab_restart_kernel", "colab_kernel_info",
    "colab_fs_ls", "colab_fs_read", "colab_fs_write", "colab_fs_upload", "colab_fs_download",
    "colab_fs_delete", "colab_fs_mkdir", "colab_fs_move", "colab_fs_exists", "colab_fs_glob",
    "colab_shell", "colab_system_info", "colab_gpu_info", "colab_pip_install", "colab_pip_list",
    "colab_notebook_create", "colab_notebook_read", "colab_notebook_add_cell",
    "colab_notebook_edit_cell", "colab_notebook_delete_cell", "colab_notebook_move_cell",
    "colab_notebook_export", "colab_notebook_run",
    "colab_drive_mount", "colab_drive_status",
}


def tool_json(result) -> dict:
    if getattr(result, "structured_content", None) is not None:
        return result.structured_content
    return json.loads(result.content[0].text)


@pytest.fixture
def mcp_env(tmp_path):
    auth = FakeAuth()
    client = FakeClient()
    contents = FakeContents()
    runtimes: list[FakeRuntime] = []

    def runtime_factory(**kw):
        rt = FakeRuntime(**kw)
        runtimes.append(rt)
        return rt

    mgr = ColabManager(
        auth=auth,  # type: ignore[arg-type]
        store=StateStore(tmp_path / "sessions.json"),
        settings=SettingsStore(tmp_path / "settings.json"),
        client_factory=lambda: client,
        runtime_factory=runtime_factory,
        contents_factory=lambda url, token: contents,
    )
    server = build_server(mgr)
    return server, mgr, client, contents, runtimes


def call(server, tool: str, /, **arguments) -> dict:
    return tool_json(asyncio.run(server.call_tool(tool, arguments)))


def test_tool_registration_complete(mcp_env):
    server, *_ = mcp_env
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == EXPECTED_TOOLS
    assert len(tools) == 48
    for t in tools:
        assert t.description and len(t.description) > 20
        assert t.input_schema["type"] == "object"


def test_accelerators_tool_exposes_named_list(mcp_env):
    """The catalogue must be reachable under a named key, not a bare `result`."""
    server, *_ = mcp_env
    res = call(server, "colab_accelerators")
    assert res["ok"] is True
    assert "result" not in res
    names = {a["accelerator"] for a in res["accelerators"]}
    assert {"NONE", "T4", "V5E1"} <= names, names
    for entry in res["accelerators"]:
        assert entry["variant"] and entry["label"]


def test_assign_execute_status_stop_through_tools(mcp_env, tmp_path):
    server, mgr, client, contents, runtimes = mcp_env
    res = call(server, "colab_runtime_assign", name="gpu", accelerator="T4")
    assert res["ok"] is True
    assert res["status"] == "created"
    assert res["session"]["name"] == "gpu"

    listing = call(server, "colab_runtime_list")
    assert listing["ok"] is True
    assert listing["sessions"][0]["name"] == "gpu"

    status = call(server, "colab_runtime_status", session="gpu")
    assert status["ok"] is True and status["connected"] is False

    executed = call(server, "colab_execute", session="gpu", code="print('hi')")
    assert executed["ok"] is True
    assert executed["stdout"] == "out\n"
    assert executed["result"] == "result-value"

    url = call(server, "colab_runtime_notebook_url", session="gpu")
    assert "/tun/m/ep-1" in url["url"]

    async_start = call(server, "colab_execute_async", session="gpu", code="print('bg')")
    waited = call(server, "colab_execution_wait", job_id=async_start["job_id"], timeout=5)
    assert waited["ok"] is True
    assert waited["status"] == "done"
    listed_jobs = call(server, "colab_executions_list")
    assert listed_jobs["count"] == 1

    assert call(server, "colab_interrupt", session="gpu")["status"] == "interrupt_sent"
    assert call(server, "colab_restart_kernel", session="gpu")["status"] == "restarted"
    info = call(server, "colab_kernel_info", session="gpu")
    assert info["kernel_id"] == "kernel-1"
    assert call(server, "colab_runtime_usage")["ccu"]["balance"] == 42.0

    stopped = call(server, "colab_runtime_stop", session="gpu")
    assert stopped["ok"] is True
    assert stopped["stopped"][0]["name"] == "gpu"


def test_fs_tools(mcp_env, tmp_path):
    server, mgr, client, contents, runtimes = mcp_env
    call(server, "colab_runtime_assign", name="cpu", accelerator="CPU")

    written = call(server, "colab_fs_write", path="a.txt", content="hello")
    assert written["ok"] is True and written["size"] == 5

    read = call(server, "colab_fs_read", path="a.txt")
    assert read["content"] == "hello"

    ls = call(server, "colab_fs_ls", path="")
    assert ls["count"] == 1

    exists = call(server, "colab_fs_exists", path="a.txt")
    assert exists["exists"] is True

    local_src = tmp_path / "src.bin"
    local_src.write_bytes(b"\x01\x02")
    up = call(server, "colab_fs_upload", local_path=str(local_src), remote_path="src.bin")
    assert up["size"] == 2

    local_dst = tmp_path / "dst.bin"
    down = call(server, "colab_fs_download", remote_path="src.bin", local_path=str(local_dst))
    assert down["size"] == 2 and local_dst.read_bytes() == b"\x01\x02"

    assert call(server, "colab_fs_mkdir", path="d")["action"] == "mkdir"
    assert call(server, "colab_fs_move", old_path="a.txt", new_path="b.txt")["action"] == "moved"
    assert call(server, "colab_fs_delete", path="b.txt")["action"] == "deleted"


def test_tool_error_envelope(mcp_env):
    server, *_ = mcp_env
    # No active session -> structured domain error, not a crash
    res = call(server, "colab_execute", code="1")
    assert res["ok"] is False
    assert res["code"] == "no_active_session"
    # Domain ValueError (unknown accelerator)
    res2 = call(server, "colab_runtime_assign", name="x", accelerator="RTX")
    assert res2["ok"] is False
    assert res2["code"] == "ValueError"
    assert "Accélérateur inconnu" in res2["error"]
    # Missing argument -> MCP validation error
    with pytest.raises(Exception):
        call(server, "colab_fs_read")


def test_shell_system_pip_tools(mcp_env):
    server, mgr, client, contents, runtimes = mcp_env
    call(server, "colab_runtime_assign", name="gpu", accelerator="T4")

    # Configure the fake runtime behavior dynamically through the runtimes list
    def factory_patch(rt, behavior):
        rt.behavior = behavior

    def behavior(code, on_output, kwargs):
        if "__COLAB_EXIT_CODE__" in code:
            return {"status": "ok", "outputs": [
                {"output_type": "stream", "name": "stdout", "text": "ok\n__COLAB_EXIT_CODE__=0\n"},
                {"output_type": "stream", "name": "stderr", "text": ""},
            ], "execution_count": 1, "duration": 0.0}
        if "__COLAB_SYSINFO__" in code:
            return {"status": "ok", "outputs": [
                {"output_type": "stream", "name": "stdout",
                 "text": '__COLAB_SYSINFO__{"python": "3.11", "gpus": [], "nvidia_smi": false}\n'}
            ], "execution_count": 1, "duration": 0.0}
        if "__COLAB_PIP__" in code:
            return {"status": "ok", "outputs": [
                {"output_type": "stream", "name": "stdout", "text": '__COLAB_PIP__[{"name": "pip", "version": "25"}]\n'}
            ], "execution_count": 1, "duration": 0.0}
        if "%pip install" in code:
            return {"status": "ok", "outputs": [
                {"output_type": "stream", "name": "stdout", "text": "Installed\n"}
            ], "execution_count": 1, "duration": 0.0}
        return {"status": "ok", "outputs": [], "execution_count": 1, "duration": 0.0}

    import colab_mcp.manager as mgr_mod

    orig = mgr._runtime_factory

    def patched(**kw):
        rt = orig(**kw)
        rt.behavior = behavior
        return rt

    mgr._runtime_factory = patched
    sh = call(server, "colab_shell", command="echo ok")
    assert sh["exit_code"] == 0 and sh["status"] == "ok"
    assert call(server, "colab_system_info")["python"] == "3.11"
    assert call(server, "colab_gpu_info")["nvidia_smi"] is False
    assert call(server, "colab_pip_install", packages=["numpy"])["status"] == "ok"
    bad = call(server, "colab_pip_install", packages=["numpy; whoami"])
    assert bad["ok"] is False and "invalide" in bad["error"]
    assert call(server, "colab_pip_list")["count"] == 1


def test_notebook_tools_and_drive_status(mcp_env, tmp_path):
    server, mgr, client, contents, runtimes = mcp_env
    nb = tmp_path / "tools.ipynb"
    assert call(server, "colab_notebook_create", path=str(nb), cells=[{"cell_type": "code", "source": "print(1)"}])["cells"] == 1
    assert call(server, "colab_notebook_add_cell", path=str(nb), source="# note", cell_type="markdown")["cell_count"] == 2
    assert call(server, "colab_notebook_edit_cell", path=str(nb), index=0, source="print(2)")["index"] == 0
    assert call(server, "colab_notebook_move_cell", path=str(nb), from_index=0, to_index=1)["to"] == 1
    assert call(server, "colab_notebook_delete_cell", path=str(nb), index=1)["cell_count"] == 1
    read = call(server, "colab_notebook_read", path=str(nb))
    assert read["cell_count"] == 1
    exported = call(server, "colab_notebook_export", path=str(nb))
    assert exported["lines"] > 0


def test_server_uses_real_auth_manager_for_auth_tools(tmp_path):
    auth = AuthManager(mode="oauth2", token_store=TokenStore(tmp_path / "token.json"), open_browser=False)
    mgr = ColabManager(
        auth=auth,
        store=StateStore(tmp_path / "sessions.json"),
        settings=SettingsStore(tmp_path / "settings.json"),
    )
    server = build_server(mgr)
    res = call(server, "colab_auth_status", probe=False)
    assert res["ok"] is True
    assert res["authenticated"] is False
    assert res["code"] == "login_required"
    out = call(server, "colab_auth_logout")
    assert out["ok"] is True and out["status"] == "logged_out"


def test_referenced_tool_names_exist():
    """Every `colab_*` name mentioned in code or docs must be a real tool."""
    import re
    from pathlib import Path

    import colab_mcp

    package = Path(colab_mcp.__file__).parent
    root = package.parents[1]
    files = sorted(package.glob("*.py")) + [root / "README.md"]
    known = set(EXPECTED_TOOLS)
    # Backticked names that look like tools but are not: the upstream package
    # and the Colab kernel extension used by the runtime transport.
    not_tools = {"colab_cli", "colab_request"}
    unknown: dict[str, set[str]] = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        for name in re.findall(r"`(colab_[a-z0-9_]+)", text):
            if name not in known and name not in not_tools:
                unknown.setdefault(name, set()).add(path.name)
    assert not unknown, f"docstrings/README reference unknown tools: {unknown}"
