"""Unit tests for ColabRuntime (fake kernel client, no network)."""

from __future__ import annotations

import queue
import threading
import time
import types

import pytest

from colab_mcp.errors import ExecutionError, ExecutionTimeoutError
from colab_mcp.runtime import ColabRuntime


def iopub_stream(text, name="stdout"):
    return {"header": {"msg_type": "stream"}, "content": {"name": name, "text": text}}


def iopub_result(text, count=1):
    return {
        "header": {"msg_type": "execute_result"},
        "content": {"execution_count": count, "data": {"text/plain": text}, "metadata": {}},
    }


def iopub_idle():
    return {"header": {"msg_type": "status"}, "content": {"execution_state": "idle"}}


def iopub_status(state):
    return {"header": {"msg_type": "status"}, "content": {"execution_state": state}}


def shell_reply(status="ok", count=1, **extra):
    content = {"status": status, "execution_count": count, **extra}
    return {"header": {"msg_type": "execute_reply"}, "content": content}


class FakeWS:
    """Mimics jupyter_kernel_client.wsclient.KernelWebSocketClient."""

    def __init__(self):
        self.iopub: queue.Queue = queue.Queue()
        self.shell: queue.Queue = queue.Queue()
        self.connection_ready = threading.Event()
        self.connection_ready.set()
        self.kernel_socket = types.SimpleNamespace(close=lambda: None, on_message=None)
        self.session = types.SimpleNamespace(session="session-1")
        self.stdin_channel = types.SimpleNamespace(ready=lambda: False)
        self.inputs: list[str] = []
        self._subprotocol = None
        self.executed: list[dict] = []
        self.script = None

    def input(self, string: str) -> None:
        self.inputs.append(string)

    def execute(self, code, allow_stdin=False, silent=False, store_history=True):
        msg_id = f"m{len(self.executed) + 1}"
        self.executed.append({"code": code, "silent": silent, "store_history": store_history,
                              "allow_stdin": allow_stdin, "msg_id": msg_id})
        if self.script:
            iopub_msgs, reply = self.script(code)
            for msg in iopub_msgs:
                msg = dict(msg)
                msg.setdefault("parent_header", {"msg_id": msg_id})
                self.iopub.put(msg)
            if reply is not None:
                reply = dict(reply)
                reply.setdefault("parent_header", {"msg_id": msg_id})
                self.shell.put(reply)
        return msg_id

    def get_iopub_msg(self, timeout=None):
        return self.iopub.get(timeout=timeout)

    def get_shell_msg(self, timeout=None):
        return self.shell.get(timeout=timeout)


class FakeKernelClient:
    """Mimics jupyter_kernel_client.KernelClient (0.9.0)."""

    def __init__(self):
        self.ws = FakeWS()
        self._manager = types.SimpleNamespace(
            client=self.ws,
            refresh_model=lambda: {"id": "kernel-1", "execution_state": "idle"},
        )
        self.reply = None
        self.stdin_calls = []

    def execute(self, code, allow_stdin=False, stdin_hook=None, timeout=None, **kwargs):
        self.stdin_calls.append({"code": code, "allow_stdin": allow_stdin, "timeout": timeout})
        if allow_stdin and stdin_hook:
            stdin_hook({
                "header": {"msg_type": "input_request"},
                "content": {"prompt": "Entrez votre nom: ", "password": False},
            })
        return self.reply


def make_runtime(script=None):
    rt = ColabRuntime(url="http://fake.local", token="tok")
    kc = FakeKernelClient()
    kc.ws.script = script
    rt._kernel_client = kc
    return rt, kc


def test_execute_collects_streams_and_result():
    def script(code):
        return (
            [iopub_status("busy"), iopub_stream("hello "), iopub_stream("world\n"),
             iopub_result("42", 3), iopub_status("idle")],
            shell_reply("ok", 3),
        )

    rt, kc = make_runtime(script)
    res = rt.execute("print('hello world'); 42", timeout=5)
    assert res["status"] == "ok"
    assert res["execution_count"] == 3
    assert res["duration"] >= 0
    assert any(o["output_type"] == "stream" and o["text"] == "hello " for o in res["outputs"])
    assert any(o["output_type"] == "stream" and o["text"] == "world\n" for o in res["outputs"])
    assert any(o["output_type"] == "execute_result" and o["data"]["text/plain"] == "42"
               for o in res["outputs"])
    assert kc.ws.executed[0]["code"] == "print('hello world'); 42"
    assert kc.ws.executed[0]["silent"] is False


def test_execute_silent_and_store_history_flags():
    rt, kc = make_runtime(lambda code: ([iopub_idle()], shell_reply("ok", 1)))
    rt.execute("pass", timeout=5, silent=True, store_history=False)
    assert kc.ws.executed[0]["silent"] is True
    assert kc.ws.executed[0]["store_history"] is False


def test_execute_error_reply_synthesizes_error_output():
    reply = shell_reply("error", 2, ename="ZeroDivisionError", evalue="division by zero",
                        traceback=["Traceback...", "ZeroDivisionError: division by zero"])
    rt, _ = make_runtime(lambda code: ([iopub_idle()], reply))
    res = rt.execute("1/0", timeout=5)
    assert res["status"] == "error"
    assert res["ename"] == "ZeroDivisionError"
    assert res["evalue"] == "division by zero"
    errors = [o for o in res["outputs"] if o["output_type"] == "error"]
    assert len(errors) == 1
    assert errors[0]["ename"] == "ZeroDivisionError"
    assert errors[0]["traceback"][-1].endswith("division by zero")


def test_execute_error_with_iopub_error_output_not_duplicated():
    def script(code):
        err = {
            "header": {"msg_type": "error"},
            "content": {"ename": "ValueError", "evalue": "bad", "traceback": ["tb"]},
        }
        reply = shell_reply("error", 1, ename="ValueError", evalue="bad", traceback=["tb"])
        return [err, iopub_idle()], reply

    rt, _ = make_runtime(script)
    res = rt.execute("raise ValueError('bad')", timeout=5)
    assert res["status"] == "error"
    assert sum(1 for o in res["outputs"] if o["output_type"] == "error") == 1


def test_execute_on_output_callback():
    def script(code):
        return (
            [iopub_stream("a"), iopub_stream("b", "stderr"), iopub_result("ok"), iopub_idle()],
            shell_reply("ok", 1),
        )

    rt, _ = make_runtime(script)
    seen = []
    rt.execute("x", timeout=5, on_output=lambda msg: seen.append(msg))
    assert [m["output_type"] for m in seen] == ["stream", "stream", "execute_result"]
    assert seen[0]["text"] == "a"
    assert seen[1]["name"] == "stderr"


def test_execute_timeout_raises():
    def script(code):
        return ([iopub_status("busy")], None)

    rt, _ = make_runtime(script)
    start = time.monotonic()
    with pytest.raises(ExecutionTimeoutError, match="Timeout"):
        rt.execute("while True: pass", timeout=0.3)
    assert time.monotonic() - start < 3


def test_execute_timeout_zero_waits_forever(monkeypatch):
    # With timeout <= 0 there is no deadline; messages arriving after 0.6s still succeed.
    def script(code):
        msg = iopub_idle()
        msg["parent_header"] = {"msg_id": "m1"}
        reply = shell_reply("ok", 1)
        reply["parent_header"] = {"msg_id": "m1"}

        def delayed():
            time.sleep(0.6)
            rt._kernel_client.ws.iopub.put(msg)
            rt._kernel_client.ws.shell.put(reply)

        threading.Thread(target=delayed, daemon=True).start()
        return ([], None)

    rt, _ = make_runtime(script)
    res = rt.execute("slow", timeout=0)
    assert res["status"] == "ok"


def test_execute_dead_kernel_raises():
    def script(code):
        return ([iopub_status("dead")], None)

    rt, _ = make_runtime(script)
    with pytest.raises(ExecutionError, match="dead"):
        rt.execute("x", timeout=5)


def test_execute_connection_lost_raises():
    def script(code):
        rt._kernel_client.ws.connection_ready.clear()
        return ([], None)

    rt, _ = make_runtime(script)
    with pytest.raises(ExecutionError, match="Connexion au kernel perdue"):
        rt.execute("x", timeout=5)


def test_execute_allow_stdin_uses_hook():
    rt, kc = make_runtime()
    kc.reply = {
        "status": "ok",
        "outputs": [{"output_type": "stream", "name": "stdout", "text": "Bonjour Alice\n"}],
        "execution_count": 5,
    }
    prompts = []

    def hook(prompt):
        prompts.append(prompt)
        return "Alice"

    res = rt.execute("name = input()", allow_stdin=True, stdin_hook=hook, timeout=10)
    assert res["status"] == "ok"
    assert res["execution_count"] == 5
    assert kc.stdin_calls[0]["allow_stdin"] is True
    assert prompts == ["Entrez votre nom: "]
    # The hook receives the full input_request message and must reply on stdin.
    assert kc.ws.inputs == ["Alice"]
    assert [o["output_type"] for o in res["outputs"]] == ["stream"]


def test_execute_allow_stdin_eof_sends_eof_char():
    rt, kc = make_runtime()
    kc.reply = {"status": "error", "outputs": [], "execution_count": 6}

    def eof_hook(prompt):
        raise EOFError

    res = rt.execute("input()", allow_stdin=True, stdin_hook=eof_hook, timeout=10)
    assert res["status"] == "error"
    assert kc.ws.inputs == ["\x04"]


def test_apply_ws_hook_intercepts_colab_request():
    from jupyter_kernel_client.utils import serialize_msg_to_ws_default
    from jupyter_kernel_client.wsclient import JupyterSubprotocol

    dispatched = []
    ws = types.SimpleNamespace(
        _subprotocol=JupyterSubprotocol.DEFAULT,
        session=types.SimpleNamespace(deserialize=lambda m: m),
        kernel_socket=types.SimpleNamespace(),
    )
    ws.kernel_socket.on_message = lambda s, m: dispatched.append(("original", m))
    rt = ColabRuntime(url="http://fake.local", token="tok")
    rt._kernel_client = types.SimpleNamespace(_manager=types.SimpleNamespace(client=ws))

    intercepted = []

    def hook(msg, wsclient):
        intercepted.append(msg)
        return True

    rt.colab_request_hook = hook
    rt._apply_ws_hook()

    colab_msg = {
        "msg_type": "colab_request",
        "header": {"msg_type": "colab_request", "msg_id": "cm1", "date": "2026-01-01T00:00:00Z"},
        "content": {"request": {"authType": "dfs_ephemeral"}},
        "metadata": {"colab_msg_id": "cm-1"},
        "buffers": [b""],
    }
    framed = serialize_msg_to_ws_default(colab_msg)
    ws.kernel_socket.on_message(None, framed)
    assert len(intercepted) == 1
    assert intercepted[0]["content"]["request"]["authType"] == "dfs_ephemeral"
    assert intercepted[0]["metadata"]["colab_msg_id"] == "cm-1"
    assert dispatched == []  # swallowed by the hook

    # Non-colab messages still reach the original dispatcher.
    other = {"msg_type": "stream",
             "header": {"msg_type": "stream", "date": "2026-01-01T00:00:00Z"},
             "content": {"name": "stdout", "text": "x"}, "buffers": [b""]}
    ws.kernel_socket.on_message(None, serialize_msg_to_ws_default(other))
    assert len(dispatched) == 1

    # Hook returning False lets the message through.
    rt.colab_request_hook = lambda msg, wsclient: False
    ws.kernel_socket.on_message(None, framed)
    assert len(dispatched) == 2


def test_hook_exception_is_swallowed_and_message_still_processed():
    from jupyter_kernel_client.utils import serialize_msg_to_ws_default
    from jupyter_kernel_client.wsclient import JupyterSubprotocol

    dispatched = []
    ws = types.SimpleNamespace(
        _subprotocol=JupyterSubprotocol.DEFAULT,
        session=types.SimpleNamespace(deserialize=lambda m: m),
        kernel_socket=types.SimpleNamespace(),
    )
    ws.kernel_socket.on_message = lambda s, m: dispatched.append(m)
    rt = ColabRuntime(url="http://fake.local", token="tok")
    rt._kernel_client = types.SimpleNamespace(_manager=types.SimpleNamespace(client=ws))

    def boom(msg, wsclient):
        raise RuntimeError("hook exploded")

    rt.colab_request_hook = boom
    rt._apply_ws_hook()
    colab_msg = {"msg_type": "colab_request",
                 "header": {"msg_type": "colab_request", "date": "2026-01-01T00:00:00Z"},
                 "content": {}, "buffers": [b""]}
    ws.kernel_socket.on_message(None, serialize_msg_to_ws_default(colab_msg))
    assert len(dispatched) == 1


def test_lifecycle_helpers():
    calls = {"interrupt": 0, "restart": 0, "stop": 0, "refresh": 0, "list": 0}

    class KC:
        class _M:
            def __init__(self):
                self.client = types.SimpleNamespace(
                    stop_channels=lambda: calls.__setitem__("stop", calls["stop"] + 1),
                    kernel_socket=types.SimpleNamespace(close=lambda: None),
                )

            def interrupt_kernel(self):
                calls["interrupt"] += 1

            def restart_kernel(self, timeout=None):
                calls["restart"] += 1

            def refresh_model(self):
                calls["refresh"] += 1
                return {"id": "k1", "execution_state": "idle"}

            def list_kernels(self):
                calls["list"] += 1
                return [{"id": "k1"}]

        def __init__(self):
            self._manager = self._M()

        def restart(self, timeout=None):
            calls["restart"] += 1

    rt = ColabRuntime(url="http://fake.local", token="tok")
    rt._kernel_client = KC()
    rt.interrupt()
    rt.restart(timeout=5)
    assert rt.refresh_kernel_model()["id"] == "k1"
    assert rt.list_kernels() == [{"id": "k1"}]
    rt.close()
    assert rt._kernel_client is None
    rt.close()  # idempotent
    assert calls == {"interrupt": 1, "restart": 1, "stop": 1, "refresh": 1, "list": 1}

def test_is_alive_true_when_not_connected():
    rt = ColabRuntime(url="http://fake.local", token="tok")
    assert rt.is_alive() is True


def test_is_alive_false_when_socket_closed():
    rt, kc = make_runtime(lambda code: ([], shell_reply("ok", 1)))
    assert rt.is_alive() is True
    kc.ws.connection_ready.clear()
    assert rt.is_alive() is False


def test_is_alive_false_when_listener_thread_died():
    rt, kc = make_runtime(lambda code: ([], shell_reply("ok", 1)))
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    kc.ws.connection_thread = dead
    assert rt.is_alive() is False


def test_execute_fails_fast_when_listener_thread_died():
    """A dead listener must fail in seconds, not after the whole idle timeout."""
    rt, kc = make_runtime(lambda code: ([], shell_reply("ok", 1)))
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    kc.ws.connection_thread = dead

    started = time.monotonic()
    with pytest.raises(ExecutionError):
        rt.execute("1 + 1", timeout=300)
    assert time.monotonic() - started < 5

def test_execute_detects_a_kernel_killed_while_waiting():
    """Colab leaves the socket open: the server must be asked, not assumed."""
    rt, kc = make_runtime(lambda code: ([], shell_reply("ok", 1)))
    kc.ws.script = lambda code: ([], shell_reply("ok", 1))
    kc._manager.refresh_model = lambda: None  # 404: kernel gone

    started = time.monotonic()
    with pytest.raises(ExecutionError) as err:
        rt.execute("1 + 1", timeout=300)

    assert time.monotonic() - started < 20
    assert getattr(err.value, "kernel_never_started", False) is True
    assert "n'existe plus" in str(err.value)


def test_execute_keeps_waiting_when_the_kernel_still_exists():
    """A long cell with no output must not be killed by the liveness probe."""
    rt, kc = make_runtime(lambda code: ([], shell_reply("ok", 1)))
    kc._manager.refresh_model = lambda: {"id": "kernel-1", "execution_state": "busy"}

    with pytest.raises(ExecutionTimeoutError):
        rt.execute("1 + 1", timeout=3)


def test_is_alive_false_when_the_manager_dropped_its_client():
    rt, kc = make_runtime(lambda code: ([], shell_reply("ok", 1)))
    kc._manager.client = None
    kc._manager.refresh_model = lambda: None
    assert rt.is_alive() is False
