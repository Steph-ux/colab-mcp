"""Local Jupyter notebook (.ipynb) helpers used by the notebook tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output


def _path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def load_notebook(path: str | Path):
    p = _path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Notebook introuvable: {p}")
    with p.open("r", encoding="utf-8") as fh:
        return nbformat.read(fh, as_version=4)


def save_notebook(path: str | Path, nb) -> Path:
    p = _path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        nbformat.write(nb, fh)
    return p


def cell_source(cell) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def create_notebook(
    path: str | Path,
    cells: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    p = _path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"Le notebook existe déjà: {p} (overwrite=True pour remplacer)")
    nb = new_notebook(cells=[], metadata=metadata or {})
    nb.metadata.setdefault("kernelspec", {"name": "python3", "display_name": "Python 3"})
    nb.metadata.setdefault("language_info", {"name": "python"})
    nb.metadata.setdefault("colab", {"provenance": []})
    for spec in cells or []:
        ctype = spec.get("cell_type", "code")
        src = spec.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        if ctype == "markdown":
            nb.cells.append(new_markdown_cell(src))
        else:
            nb.cells.append(new_code_cell(src))
    save_notebook(p, nb)
    return {"path": str(p), "cells": len(nb.cells), "nbformat": nb.nbformat}


def summarize(path: str | Path) -> dict[str, Any]:
    p = _path(path)
    nb = load_notebook(p)
    cells = []
    for i, cell in enumerate(nb.cells):
        item: dict[str, Any] = {
            "index": i,
            "cell_type": cell.cell_type,
            "source": cell_source(cell),
            "execution_count": cell.get("execution_count"),
            "outputs_count": len(cell.get("outputs", [])),
        }
        cells.append(item)
    return {
        "path": str(p),
        "nbformat": nb.nbformat,
        "nbformat_minor": nb.nbformat_minor,
        "cell_count": len(nb.cells),
        "cells": cells,
    }


def add_cell(path: str | Path, source: str, cell_type: str = "code",
             index: int | None = None) -> dict[str, Any]:
    p = _path(path)
    nb = load_notebook(p)
    cell = new_markdown_cell(source) if cell_type == "markdown" else new_code_cell(source)
    if index is None or index >= len(nb.cells):
        nb.cells.append(cell)
        index = len(nb.cells) - 1
    elif index < 0:
        index = max(0, len(nb.cells) + index)
        nb.cells.insert(index, cell)
    else:
        nb.cells.insert(index, cell)
    save_notebook(p, nb)
    return {"path": str(p), "index": index, "cell_count": len(nb.cells)}


def edit_cell(path: str | Path, index: int, source: str | None = None,
              cell_type: str | None = None) -> dict[str, Any]:
    p = _path(path)
    nb = load_notebook(p)
    if index < 0 or index >= len(nb.cells):
        raise IndexError(f"Index de cellule hors limites: {index} ({len(nb.cells)} cellules)")
    cell = nb.cells[index]
    if source is not None:
        cell.source = source
    if cell_type is not None and cell_type != cell.cell_type:
        new_cell = new_markdown_cell(cell_source(cell)) if cell_type == "markdown" \
            else new_code_cell(cell_source(cell))
        nb.cells[index] = new_cell
    save_notebook(p, nb)
    return {"path": str(p), "index": index, "cell_count": len(nb.cells)}


def delete_cell(path: str | Path, index: int) -> dict[str, Any]:
    p = _path(path)
    nb = load_notebook(p)
    if index < 0 or index >= len(nb.cells):
        raise IndexError(f"Index de cellule hors limites: {index} ({len(nb.cells)} cellules)")
    nb.cells.pop(index)
    save_notebook(p, nb)
    return {"path": str(p), "deleted_index": index, "cell_count": len(nb.cells)}


def move_cell(path: str | Path, from_index: int, to_index: int) -> dict[str, Any]:
    p = _path(path)
    nb = load_notebook(p)
    n = len(nb.cells)
    if not (0 <= from_index < n) or not (0 <= to_index < n):
        raise IndexError(f"Index hors limites (0..{n - 1})")
    cell = nb.cells.pop(from_index)
    nb.cells.insert(to_index, cell)
    save_notebook(p, nb)
    return {"path": str(p), "from": from_index, "to": to_index}


def runtime_outputs_to_nb(outputs: list[dict[str, Any]]) -> list[Any]:
    """Convert kernel output dicts (from ColabRuntime) to nbformat outputs."""
    converted: list[Any] = []
    for out in outputs:
        otype = out.get("output_type")
        try:
            if otype == "stream":
                converted.append(new_output("stream", name=out.get("name", "stdout"),
                                            text=out.get("text", "")))
            elif otype == "execute_result":
                converted.append(new_output(
                    "execute_result", data=out.get("data") or {},
                    metadata=out.get("metadata") or {},
                    execution_count=out.get("execution_count"),
                ))
            elif otype == "display_data":
                converted.append(new_output(
                    "display_data", data=out.get("data") or {},
                    metadata=out.get("metadata") or {},
                ))
            elif otype == "error":
                converted.append(new_output(
                    "error", ename=out.get("ename", "Error"),
                    evalue=out.get("evalue", ""),
                    traceback=out.get("traceback") or [],
                ))
        except Exception:
            continue
    return converted


def record_execution(nb, index: int, result: dict[str, Any]) -> None:
    cell = nb.cells[index]
    if cell.cell_type != "code":
        return
    cell.outputs = runtime_outputs_to_nb(result.get("outputs", []))
    cell.execution_count = result.get("execution_count")


def export_script(path: str | Path, output_path: str | Path | None = None) -> dict[str, Any]:
    p = _path(path)
    nb = load_notebook(p)
    lines: list[str] = ["#!/usr/bin/env python3", f"# Généré depuis {p.name} par colab-mcp", ""]
    for i, cell in enumerate(nb.cells):
        src = cell_source(cell)
        if cell.cell_type == "markdown":
            lines.append(f"# --- Cellule markdown {i} ---")
            lines.extend(f"# {line}" for line in src.splitlines())
            lines.append("")
        else:
            lines.append(f"# --- Cellule code {i} ---")
            lines.append(src)
            lines.append("")
    text = "\n".join(lines).rstrip() + "\n"
    target = _path(output_path) if output_path else p.with_suffix(".py")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return {"source_notebook": str(p), "script_path": str(target), "lines": len(text.splitlines())}
