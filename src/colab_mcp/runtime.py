"""Kernel runtime connection (Jupyter websocket through the Colab proxy).

Adapted from ``google-colab-cli`` (Copyright 2026 Google LLC, Apache-2.0) —
``colab_cli/runtime.py``.  Adds auto-heal of dead kernels and output hooks.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Callable, Optional

import jupyter_kernel_client
import requests
from jupyter_kernel_client import wsclient as _jkc_wsclient

from .errors import ExecutionError, ExecutionTimeoutError

logger = logging.getLogger(__name__)

_SECONDS_BETWEEN_SLICES = 1.0
# While a cell produces no message, poll the server for kernel existence this
# often (cheap HTTP GET, only on silence) so a killed kernel is reported in
# seconds instead of after the whole idle timeout.
_LIVENESS_INTERVAL = 10.0
_KERNEL_GONE = frozenset({"dead", "restarting"})

# jupyter-kernel-client spawns its websocket listener as a non-daemon thread:
# any process that exits without close() would hang forever in
# threading._shutdown.  Patch its Thread factory once at import time so every
# listener is a daemon (also avoids races between concurrent runtimes).
if not getattr(_jkc_wsclient, "_colab_mcp_daemon_threads", False):
    _RealThread = getattr(_jkc_wsclient, "Thread", threading.Thread)

    class _DaemonThread(_RealThread):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("daemon", True)
            super().__init__(*args, **kwargs)

    _jkc_wsclient.Thread = _DaemonThread
    _jkc_wsclient._colab_mcp_daemon_threads = True


class ColabRuntime:
    """A live connection to a Colab kernel (one per runtime proxy)."""

    def __init__(
        self,
        url: str,
        token: str,
        kernel_id: Optional[str] = None,
        session_id: Optional[str] = None,
        on_kernel_started: Optional[Callable[[str], None]] = None,
        on_session_started: Optional[Callable[[str], None]] = None,
    ):
        self.url = url.rstrip("/")
        self.token = token
        self.kernel_id = kernel_id
        self.session_id = session_id
        self.on_kernel_started = on_kernel_started
        self.on_session_started = on_session_started
        self._kernel_client: Any = None
        self.colab_request_hook: Optional[Callable[[dict[str, Any], Any], bool]] = None

    # ------------------------------------------------------------- connection
    def _apply_ws_hook(self, kernel_client: Any = None) -> None:
        """Intercept Colab-specific ``colab_request`` messages (Drive auth)."""
        wsclient = (kernel_client or self._kernel_client)._manager.client
        original_on_message = wsclient.kernel_socket.on_message

        def hooked_on_message(s_ws, message):
            if not self.colab_request_hook:
                return original_on_message(s_ws, message)
            try:
                from jupyter_kernel_client.wsclient import (
                    JupyterSubprotocol,
                    deserialize_msg_from_ws_default,
                    deserialize_msg_from_ws_v1,
                )

                if wsclient._subprotocol == JupyterSubprotocol.DEFAULT:
                    deserialize_msg = deserialize_msg_from_ws_default(message)
                elif wsclient._subprotocol == JupyterSubprotocol.V1:
                    _, msg_list = deserialize_msg_from_ws_v1(message)
                    deserialize_msg = wsclient.session.deserialize(msg_list)
                else:
                    deserialize_msg = None
                msg_type = (
                    (deserialize_msg or {}).get("msg_type")
                    or (deserialize_msg or {}).get("header", {}).get("msg_type")
                )
                if deserialize_msg and msg_type == "colab_request":
                    if self.colab_request_hook(deserialize_msg, wsclient):
                        return
            except Exception as exc:  # never break the socket loop
                logger.debug("Erreur dans le hook colab_request: %s", exc)
            return original_on_message(s_ws, message)

        wsclient.kernel_socket.on_message = hooked_on_message

    def _build_kernel_client(self) -> Any:
        retries = 3
        backoff = 2
        last_err: Exception | None = None
        for i in range(retries):
            try:
                client_kwargs: dict[str, Any] = {
                    "subprotocol": jupyter_kernel_client.JupyterSubprotocol.DEFAULT,
                    "extra_params": {"colab-runtime-proxy-token": self.token},
                }
                if self.session_id:
                    client_kwargs["session"] = self.session_id

                if hasattr(jupyter_kernel_client, "ColabKernelClient"):
                    cls = jupyter_kernel_client.ColabKernelClient
                    token_kw = "proxy_token"
                elif hasattr(jupyter_kernel_client, "KernelClient"):
                    cls = jupyter_kernel_client.KernelClient
                    token_kw = "token"
                else:
                    cls = jupyter_kernel_client.JupyterKernelClient
                    token_kw = "token"

                client = cls(
                    server_url=self.url,
                    **{token_kw: self.token},
                    kernel_id=self.kernel_id,
                    client_kwargs=client_kwargs,
                    headers={
                        "X-Colab-Client-Agent": "colab-cli",
                        "X-Colab-Runtime-Proxy-Token": self.token,
                    },
                )
                # We manage kernel lifecycle explicitly through the backend.
                client._own_kernel = False
                client.start()

                actual_id = getattr(client, "id", None)
                if actual_id and actual_id != self.kernel_id:
                    self.kernel_id = actual_id
                    if self.on_kernel_started:
                        self.on_kernel_started(actual_id)

                ws_session = getattr(client._manager.client.session, "session", None)
                if ws_session and self.on_session_started:
                    self.session_id = ws_session
                    self.on_session_started(ws_session)

                self._apply_ws_hook(client)
                return client
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectTimeout) as exc:
                last_err = exc
                if i < retries - 1:
                    sleep_time = backoff ** (i + 1)
                    logger.debug("Timeout connexion kernel, retry dans %ss", sleep_time)
                    time.sleep(sleep_time)
                else:
                    raise
        assert last_err is not None
        raise last_err

    @property
    def kernel_client(self) -> Any:
        if self._kernel_client is None:
            self._kernel_client = self._build_kernel_client()
        return self._kernel_client

    def is_alive(self) -> bool:
        """Is the existing connection still usable?

        ``True`` when nothing is connected yet (there is no stale socket to
        heal), ``False`` once the websocket closed or its listener thread
        stopped while the channels still believe they are ready.  Without this
        check a wedged runtime makes every later ``execute`` wait for the full
        idle timeout and then raise, instead of reconnecting.
        """
        if self._kernel_client is None:
            return True
        try:
            client = self._kernel_client._manager.client
        except (AttributeError, RuntimeError):
            # ``KernelHttpManager.client`` raises once refresh_model() saw a
            # 404 and dropped the kernel; AttributeError covers test doubles.
            return False
        if client is None:
            return False
        connection_ready = getattr(client, "connection_ready", None)
        if connection_ready is not None and not connection_ready.is_set():
            return False
        thread = getattr(client, "connection_thread", None)
        return thread is None or thread.is_alive()

    # -------------------------------------------------------------- execution
    def execute(
        self,
        code: str,
        *,
        timeout: Optional[float] = None,
        on_output: Optional[Callable[[dict[str, Any]], None]] = None,
        allow_stdin: bool = False,
        stdin_hook: Optional[Callable[[str], str]] = None,
        silent: bool = False,
        store_history: bool = True,
    ) -> dict[str, Any]:
        """Run ``code`` and return ``{status, outputs, execution_count, duration}``.

        ``timeout`` (no-stdin path) is a max-silence limit between kernel
        messages, in seconds; ``None`` or ``<= 0`` waits forever.
        """
        started = time.monotonic()
        if allow_stdin:
            ws_client = self.kernel_client._manager.client

            def wrapped_stdin_hook(req: dict[str, Any]) -> None:
                # jupyter-kernel-client passes the full ``input_request`` message;
                # the hook is responsible for replying on the stdin channel.
                content = req.get("content", {}) or {}
                prompt = content.get("prompt", "")
                try:
                    value = stdin_hook(prompt) if stdin_hook else input(prompt)
                except EOFError:
                    value = "\x04"
                ws_client.input(value)

            reply = self.kernel_client.execute(
                code, allow_stdin=True, stdin_hook=wrapped_stdin_hook, timeout=timeout
            )
            if not reply:
                return {"status": "error", "outputs": [], "execution_count": None,
                        "duration": time.monotonic() - started}
            outputs = list(reply.get("outputs", []))
            reply_content = reply
        else:
            outputs: list[dict[str, Any]] = []

            def wrapped_output_hook(msg: dict[str, Any]) -> None:
                from jupyter_kernel_client.client import output_hook as default_output_hook

                new_indexes = default_output_hook(outputs, msg)
                if on_output and new_indexes:
                    for idx in sorted(new_indexes):
                        if idx < len(outputs):
                            on_output(outputs[idx])

            reply = self._execute_streaming(code, wrapped_output_hook, timeout,
                                            silent=silent, store_history=store_history)
            reply_content = reply["content"] if reply else {"status": "error"}

        status = reply_content.get("status", "ok")
        if status == "error":
            has_error_output = any(o.get("output_type") == "error" for o in outputs)
            if not has_error_output:
                outputs.append({
                    "output_type": "error",
                    "ename": reply_content.get("ename", "Error"),
                    "evalue": reply_content.get("evalue", "Unknown error"),
                    "traceback": reply_content.get("traceback", []),
                })
        return {
            "status": status,
            "outputs": outputs,
            "execution_count": reply_content.get("execution_count"),
            "duration": round(time.monotonic() - started, 3),
            "ename": reply_content.get("ename"),
            "evalue": reply_content.get("evalue"),
            "traceback": reply_content.get("traceback"),
        }

    def _execute_streaming(
        self,
        code: str,
        output_hook: Callable[[dict[str, Any]], None],
        timeout: Optional[float],
        *,
        silent: bool = False,
        store_history: bool = True,
    ) -> dict[str, Any]:
        if timeout is not None and timeout <= 0:
            timeout = None
        client = self.kernel_client._manager.client
        msg_id = client.execute(
            code, allow_stdin=False, silent=silent, store_history=store_history
        )
        # Set as soon as the kernel answers anything for *this* request: from
        # that point the cell may have run, so it must never be replayed.
        started = False

        def next_message(get_msg, waiting_for):
            nonlocal started
            deadline = (time.monotonic() + timeout) if timeout is not None else None
            probe_at = time.monotonic() + _LIVENESS_INTERVAL
            while True:
                if not client.connection_ready.is_set():
                    raise ExecutionError("Connexion au kernel perdue.")
                # ``connection_ready`` is only cleared by the close callback:
                # if the listener thread died first (websocket-client error),
                # nothing will ever fill the queues again, so fail now instead
                # of consuming the whole idle timeout in silence.
                thread = getattr(client, "connection_thread", None)
                if thread is not None and not thread.is_alive():
                    raise ExecutionError(
                        "Connexion au kernel perdue (thread d'écoute terminé)."
                    )
                wait = _SECONDS_BETWEEN_SLICES
                if deadline is not None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise ExecutionTimeoutError(
                            f"Timeout après {timeout:g}s sans message du kernel "
                            f"(attente de {waiting_for})."
                        )
                    wait = min(wait, left)
                try:
                    msg = get_msg(timeout=wait)
                except queue.Empty:
                    # Colab kills idle kernels without closing the websocket, so
                    # silence alone is not a signal: ask the server whether the
                    # kernel still exists instead of waiting out the full idle
                    # timeout on a runtime that will never answer.
                    if time.monotonic() >= probe_at:
                        probe_at = time.monotonic() + _LIVENESS_INTERVAL
                        if self.kernel_exists() is False:
                            exc = ExecutionError(
                                "Le kernel n'existe plus (arrêté côté serveur "
                                f"pendant l'attente de {waiting_for})."
                            )
                            exc.kernel_never_started = not started  # type: ignore[attr-defined]
                            raise exc
                    continue
                state = msg.get("content", {}).get("execution_state")
                if msg["header"]["msg_type"] == "status" and state in _KERNEL_GONE:
                    raise ExecutionError(f"Le kernel est devenu '{state}' avant la fin du code.")
                if msg.get("parent_header", {}).get("msg_id") == msg_id:
                    started = True
                    return msg

        while True:
            msg = next_message(client.get_iopub_msg, "sortie")
            output_hook(msg)
            if (
                msg["header"]["msg_type"] == "status"
                and msg["content"].get("execution_state") == "idle"
            ):
                return next_message(client.get_shell_msg, "réponse d'exécution")

    # ------------------------------------------------------------ lifecycle
    def interrupt(self) -> None:
        self.kernel_client._manager.interrupt_kernel()

    def restart(self, timeout: Optional[float] = None) -> None:
        self.kernel_client.restart(timeout=timeout)

    def refresh_kernel_model(self) -> dict[str, Any] | None:
        return self.kernel_client._manager.refresh_model()

    def kernel_exists(self) -> bool | None:
        """Does the server still know this kernel?

        ``None`` means "unknown": a probe must never fail a cell that is
        legitimately running for minutes without output.
        """
        if self._kernel_client is None:
            return None
        try:
            model = self.refresh_kernel_model()
        except Exception:
            return None
        return model is not None

    def list_kernels(self) -> list[dict[str, Any]]:
        return self.kernel_client._manager.list_kernels()

    def close(self, shutdown_kernel: bool = False) -> None:
        if self._kernel_client is None:
            return
        try:
            client = self._kernel_client._manager.client
            client.stop_channels()
            if client.kernel_socket:
                client.kernel_socket.close()
            if shutdown_kernel:
                self._kernel_client._manager.shutdown_kernel(now=True)
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            logger.debug("Erreur fermeture runtime: %s", exc)
        finally:
            self._kernel_client = None
