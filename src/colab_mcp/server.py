"""MCP server exposing the full Google Colab control surface.

Every tool returns a JSON object with ``ok`` set to true/false.  Blocking
operations run in worker threads so async jobs and polling stay responsive on
the stdio transport.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from typing import Any, Callable

from mcp.server.mcpserver import MCPServer

from . import __version__, config
from .auth import AuthManager
from .errors import ColabMCPError
from .manager import ColabManager

logger = logging.getLogger(__name__)

_DOMAIN_ERRORS = (
    ValueError,
    FileNotFoundError,
    FileExistsError,
    IsADirectoryError,
    IndexError,
    KeyError,
)


async def _call(fn: Callable[..., Any], /, **kwargs: Any) -> dict[str, Any]:
    """Run a blocking manager/auth call in a thread and normalize errors."""
    try:
        result = await asyncio.to_thread(fn, **kwargs)
    except ColabMCPError as exc:
        payload: dict[str, Any] = {"ok": False, "error": str(exc), "code": exc.code}
        status = getattr(exc, "status_code", None)
        if status is not None:
            payload["status_code"] = status
        body = getattr(exc, "body", "")
        if body:
            payload["body"] = body
        return payload
    except _DOMAIN_ERRORS as exc:
        return {"ok": False, "error": str(exc), "code": type(exc).__name__}
    if isinstance(result, dict):
        return {"ok": True, **result}
    return {"ok": True, "result": result}


def build_server(manager: ColabManager | None = None, name: str = "colab-mcp") -> MCPServer:
    mgr = manager or ColabManager()
    auth: AuthManager = mgr.auth
    server = MCPServer(name)

    # ------------------------------------------------------------------ auth
    @server.tool(description="Statut de l'authentification Google Colab (compte, scopes, token, login en attente).")
    async def colab_auth_status(probe: bool = True) -> dict[str, Any]:
        return await _call(auth.status, probe=probe)

    @server.tool(description=(
        "Démarre le consentement OAuth Google (scope Colab). "
        "method='loopback' ouvre un serveur local et capture le code automatiquement ; "
        "method='remote' renvoie une URL puis un code à coller dans colab_auth_complete."
    ))
    async def colab_auth_login(
        method: str = "loopback",
        open_browser: bool = True,
        port: int = 0,
        login_hint: str | None = None,
    ) -> dict[str, Any]:
        return await _call(
            auth.start_login,
            open_browser=open_browser,
            port=port,
            login_hint=login_hint,
            method=method,
        )

    @server.tool(description=(
        "Vérifie si le callback OAuth loopback est arrivé et termine la connexion. "
        "À appeler après avoir approuvé l'accès dans le navigateur."
    ))
    async def colab_auth_poll() -> dict[str, Any]:
        return await _call(auth.poll_login)

    @server.tool(description="Termine un login OAuth (mode remote) avec le code d'autorisation fourni par Google.")
    async def colab_auth_complete(code: str) -> dict[str, Any]:
        return await _call(auth.complete_login, code=code)

    @server.tool(description=(
        "Attend le callback OAuth loopback jusqu'à `timeout` secondes (bloque le thread, "
        "pas le serveur) puis termine la connexion."
    ))
    async def colab_auth_wait(timeout: float = 120.0) -> dict[str, Any]:
        return await _call(auth.wait_login, timeout=timeout)

    @server.tool(description="Supprime le token OAuth stocké et ferme tout login en attente.")
    async def colab_auth_logout() -> dict[str, Any]:
        return await _call(auth.logout)

    # -------------------------------------------------------- runtime control
    @server.tool(description="Liste les accélérateurs Colab supportés (CPU, T4, L4, G4, A100, H100, V5E1, V6E1) et leurs notes.")
    async def colab_accelerators() -> dict[str, Any]:
        return {"ok": True, "accelerators": await asyncio.to_thread(mgr.accelerators)}

    @server.tool(description=(
        "Alloue (ou réutilise) une VM Colab et l'enregistre comme session nommée. "
        "accelerator: 'CPU' (NONE), 'T4', 'L4', 'G4', 'A100', 'H100', 'V5E1', 'V6E1'. "
        "high_mem=True demande la variante High-RAM."
    ))
    async def colab_runtime_assign(
        name: str | None = None,
        accelerator: str = "T4",
        high_mem: bool = False,
        reuse_existing: bool = True,
        set_default: bool = True,
    ) -> dict[str, Any]:
        return await _call(
            mgr.assign,
            name=name,
            accelerator=accelerator,
            high_mem=high_mem,
            reuse_existing=reuse_existing,
            set_default=set_default,
        )

    @server.tool(description=(
        "Liste les sessions locales et les assignations côté serveur Colab. "
        "sync=True rafraîchit les tokens et retire les sessions expirées."
    ))
    async def colab_runtime_list(sync: bool = True) -> dict[str, Any]:
        return await _call(mgr.list_sessions, sync=sync)

    @server.tool(description="Détail d'une session (état de connexion kernel, token, URL notebook).")
    async def colab_runtime_status(session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.status, name=session)

    @server.tool(description="Définit la session Colab par défaut utilisée quand `session` est omis.")
    async def colab_runtime_set_default(name: str) -> dict[str, Any]:
        return await _call(mgr.set_default_session, name=name)

    @server.tool(description=(
        "Arrête une session Colab (all_sessions=True pour toutes libérer côté serveur). "
        "Si `session` est un endpoint orphelin présent sur le serveur, il est aussi libéré."
    ))
    async def colab_runtime_stop(
        session: str | None = None, all_sessions: bool = False
    ) -> dict[str, Any]:
        return await _call(mgr.stop, name=session, all_sessions=all_sessions)

    @server.tool(description="Keep-alive : rafraîchit le token du runtime et exécute `pass` dans le kernel pour prolonger la VM.")
    async def colab_runtime_keepalive(session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.keepalive, name=session)

    @server.tool(description="Informations de consommation de crédits compute (CCU) du compte.")
    async def colab_runtime_usage() -> dict[str, Any]:
        return await _call(mgr.usage)

    @server.tool(description="URL navigateur pour ouvrir la VM Colab d'une session dans l'interface web.")
    async def colab_runtime_notebook_url(session: str | None = None) -> dict[str, Any]:
        state = await asyncio.to_thread(mgr.get_session, session)
        from .client import ColabClient

        return {
            "ok": True,
            "session": state.name,
            "endpoint": state.endpoint,
            "url": ColabClient.notebook_url(state.endpoint),
        }

    # ---------------------------------------------------------------- execute
    @server.tool(description=(
        "Exécute du code Python dans le kernel Colab (synchrone). "
        "timeout = silence max entre messages kernel (secondes). "
        "Retourne stdout/stderr/result, erreurs, images (base64 si include_images)."
    ))
    async def colab_execute(
        code: str,
        session: str | None = None,
        timeout: float | None = None,
        include_images: bool = False,
    ) -> dict[str, Any]:
        return await _call(
            mgr.execute_tool,
            name=session,
            code=code,
            timeout=timeout,
            include_images=include_images,
        )

    @server.tool(description="Lance une exécution en arrière-plan et retourne un job_id à suivre via colab_execution_status/wait.")
    async def colab_execute_async(
        code: str, session: str | None = None, timeout: float | None = None
    ) -> dict[str, Any]:
        return await _call(mgr.execute_async, name=session, code=code, timeout=timeout)

    @server.tool(description=(
        "État d'un job d'exécution asynchrone. `cursor` renvoie seulement les sorties "
        "arrivées depuis l'index fourni (flux incrémental)."
    ))
    async def colab_execution_status(
        job_id: str, cursor: int = 0, include_images: bool = False
    ) -> dict[str, Any]:
        return await _call(
            mgr.get_execution, job_id=job_id, cursor=cursor, include_images=include_images
        )

    @server.tool(description="Attend la fin d'un job asynchrone (timeout secondes) et retourne son résultat.")
    async def colab_execution_wait(job_id: str, timeout: float = 60.0) -> dict[str, Any]:
        return await _call(mgr.wait_execution, job_id=job_id, timeout=timeout)

    @server.tool(description="Liste les jobs d'exécution asynchrones conservés en mémoire.")
    async def colab_executions_list() -> dict[str, Any]:
        jobs = await asyncio.to_thread(mgr.list_executions)
        return {"ok": True, "count": len(jobs), "jobs": jobs}

    @server.tool(description="Interrompt le code en cours d'exécution dans le kernel (SIGINT Jupyter).")
    async def colab_interrupt(session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.interrupt, name=session)

    @server.tool(description="Redémarre le kernel Python de la session (perte des variables en mémoire).")
    async def colab_restart_kernel(session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.restart_kernel, name=session)

    @server.tool(description="Informations kernel : modèle Jupyter courant et liste des kernels du runtime.")
    async def colab_kernel_info(session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.kernel_info, name=session)

    # ------------------------------------------------------------------ files
    @server.tool(description="Liste le contenu d'un dossier du runtime Colab (Jupyter contents API).")
    async def colab_fs_ls(path: str = "", session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.fs_ls, path=path, name=session)

    @server.tool(description="Lit un fichier distant (texte utf-8 ou base64 si binaire), tronqué à max_bytes.")
    async def colab_fs_read(
        path: str, session: str | None = None, max_bytes: int = 2_000_000
    ) -> dict[str, Any]:
        return await _call(mgr.fs_read, path=path, name=session, max_bytes=max_bytes)

    @server.tool(description="Écrit un fichier distant depuis `content` (encoding='utf-8' ou 'base64'). Crée les dossiers intermédiaires.")
    async def colab_fs_write(
        path: str,
        content: str,
        session: str | None = None,
        encoding: str = "utf-8",
    ) -> dict[str, Any]:
        return await _call(mgr.fs_write, path=path, content=content, name=session, encoding=encoding)

    @server.tool(description="Téléverse un fichier local vers le runtime Colab.")
    async def colab_fs_upload(
        local_path: str, remote_path: str, session: str | None = None
    ) -> dict[str, Any]:
        return await _call(mgr.fs_upload, local_path=local_path, remote_path=remote_path, name=session)

    @server.tool(description="Télécharge un fichier du runtime Colab vers le disque local.")
    async def colab_fs_download(
        remote_path: str, local_path: str, session: str | None = None
    ) -> dict[str, Any]:
        return await _call(mgr.fs_download, remote_path=remote_path, local_path=local_path, name=session)

    @server.tool(description="Supprime un fichier ou dossier distant.")
    async def colab_fs_delete(path: str, session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.fs_delete, path=path, name=session)

    @server.tool(description="Crée un dossier distant.")
    async def colab_fs_mkdir(path: str, session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.fs_mkdir, path=path, name=session)

    @server.tool(description="Déplace/renomme un fichier ou dossier distant.")
    async def colab_fs_move(
        old_path: str, new_path: str, session: str | None = None
    ) -> dict[str, Any]:
        return await _call(mgr.fs_move, old_path=old_path, new_path=new_path, name=session)

    @server.tool(description="Indique si un chemin existe dans le runtime.")
    async def colab_fs_exists(path: str, session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.fs_exists, path=path, name=session)

    @server.tool(description="Recherche des fichiers distants par motif glob (supporte ** récursif).")
    async def colab_fs_glob(pattern: str, session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.fs_glob, pattern=pattern, name=session)

    # ------------------------------------------------------------ shell/system
    @server.tool(description="Exécute une commande shell dans le runtime Colab et retourne stdout/stderr/exit_code.")
    async def colab_shell(
        command: str, session: str | None = None, timeout: float = 300.0
    ) -> dict[str, Any]:
        return await _call(mgr.shell, command=command, name=session, timeout=timeout)

    @server.tool(description="Informations système du runtime : Python, CPU, RAM, disque, GPU, hostname.")
    async def colab_system_info(session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.system_info, name=session)

    @server.tool(description="Détail des GPU disponibles via nvidia-smi (mémoire, utilisation, température, driver).")
    async def colab_gpu_info(session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.gpu_info, name=session)

    @server.tool(description="Installe des paquets Python avec %pip dans le kernel (noms validés).")
    async def colab_pip_install(
        packages: list[str], session: str | None = None, upgrade: bool = False
    ) -> dict[str, Any]:
        return await _call(mgr.pip_install, packages=packages, name=session, upgrade=upgrade)

    @server.tool(description="Liste les paquets Python installés dans le runtime.")
    async def colab_pip_list(session: str | None = None) -> dict[str, Any]:
        return await _call(mgr.pip_list, name=session)

    # -------------------------------------------------------------- notebooks
    @server.tool(description="Crée un notebook .ipynb local avec cellules optionnelles.")
    async def colab_notebook_create(
        path: str, cells: list[dict[str, Any]] | None = None, overwrite: bool = False
    ) -> dict[str, Any]:
        return await _call(mgr.notebook_create, path=path, cells=cells, overwrite=overwrite)

    @server.tool(description="Résume le contenu d'un notebook local (cellules, sources, nbformat).")
    async def colab_notebook_read(path: str) -> dict[str, Any]:
        return await _call(mgr.notebook_read, path=path)

    @server.tool(description="Ajoute une cellule code ou markdown à un notebook local.")
    async def colab_notebook_add_cell(
        path: str,
        source: str,
        cell_type: str = "code",
        index: int | None = None,
    ) -> dict[str, Any]:
        return await _call(
            mgr.notebook_add_cell, path=path, source=source, cell_type=cell_type, index=index
        )

    @server.tool(description="Modifie la source ou le type d'une cellule existante.")
    async def colab_notebook_edit_cell(
        path: str, index: int, source: str | None = None, cell_type: str | None = None
    ) -> dict[str, Any]:
        return await _call(
            mgr.notebook_edit_cell, path=path, index=index, source=source, cell_type=cell_type
        )

    @server.tool(description="Supprime une cellule d'un notebook local.")
    async def colab_notebook_delete_cell(path: str, index: int) -> dict[str, Any]:
        return await _call(mgr.notebook_delete_cell, path=path, index=index)

    @server.tool(description="Déplace une cellule dans un notebook local.")
    async def colab_notebook_move_cell(path: str, from_index: int, to_index: int) -> dict[str, Any]:
        return await _call(
            mgr.notebook_move_cell, path=path, from_index=from_index, to_index=to_index
        )

    @server.tool(description="Exporte un notebook .ipynb en script Python.")
    async def colab_notebook_export(path: str, output_path: str | None = None) -> dict[str, Any]:
        return await _call(mgr.notebook_export, path=path, output_path=output_path)

    @server.tool(description=(
        "Exécute des cellules d'un notebook local sur la session Colab, capture les sorties "
        "(stdout, images, erreurs) et les enregistre dans le .ipynb."
    ))
    async def colab_notebook_run(
        path: str,
        session: str | None = None,
        cell_indices: list[int] | None = None,
        timeout: float | None = None,
        stop_on_error: bool = True,
        save_outputs: bool = True,
    ) -> dict[str, Any]:
        return await _call(
            mgr.notebook_run,
            path=path,
            name=session,
            cell_indices=cell_indices,
            timeout=timeout,
            stop_on_error=stop_on_error,
            save_outputs=save_outputs,
        )

    # ------------------------------------------------------------------ drive
    @server.tool(description=(
        "Monte Google Drive sur le runtime Colab (/content/drive) en propageant les "
        "credentials OAuth du compte AVANT le montage. Une fois l'accès Drive accordé "
        "pour le compte, les VM suivantes se montent sans interaction. Sinon, ouvre le "
        "navigateur et attend l'autorisation (wait_seconds, heartbeat du kernel pendant "
        "l'attente) ; retourne auth_required + auth_url si le délai expire."
    ))
    async def colab_drive_mount(
        session: str | None = None,
        mountpoint: str = "/content/drive",
        wait_seconds: float | None = None,
        open_browser: bool | None = None,
    ) -> dict[str, Any]:
        return await _call(
            mgr.drive_mount,
            name=session,
            mountpoint=mountpoint,
            wait_seconds=wait_seconds,
            open_browser=open_browser,
        )

    @server.tool(description="Vérifie si Google Drive est monté sur le runtime.")
    async def colab_drive_status(
        session: str | None = None, mountpoint: str = "/content/drive"
    ) -> dict[str, Any]:
        return await _call(mgr.drive_status, name=session, mountpoint=mountpoint)

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="colab-mcp",
        description="MCP server for Google Colab compute runtimes (CPU/GPU/TPU).",
    )
    parser.add_argument("--transport", default="stdio", choices=["stdio"])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--list-tools", action="store_true", help="Print tool names and exit.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.setLevel(getattr(logging, str(args.log_level).upper(), logging.INFO))

    server = build_server()
    if args.list_tools:
        names = sorted(t.name for t in server._tool_manager.list_tools())
        print(json.dumps({"count": len(names), "tools": names}, indent=2))
        return
    server.run(transport=args.transport)


if __name__ == "__main__":
    main()
