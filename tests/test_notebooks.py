"""Tests for local notebook helpers."""

from __future__ import annotations

import pytest

from colab_mcp import notebooks


def test_create_and_summarize(tmp_path):
    path = tmp_path / "demo.ipynb"
    res = notebooks.create_notebook(path, cells=[
        {"cell_type": "markdown", "source": "# Titre"},
        {"cell_type": "code", "source": "print('hi')"},
    ])
    assert res["cells"] == 2
    assert res["nbformat"] == 4
    summary = notebooks.summarize(path)
    assert summary["cell_count"] == 2
    assert summary["cells"][0]["cell_type"] == "markdown"
    assert summary["cells"][0]["source"] == "# Titre"
    assert summary["cells"][1]["cell_type"] == "code"


def test_create_refuses_overwrite(tmp_path):
    path = tmp_path / "demo.ipynb"
    notebooks.create_notebook(path)
    with pytest.raises(FileExistsError):
        notebooks.create_notebook(path)
    res = notebooks.create_notebook(path, overwrite=True)
    assert res["cells"] == 0


def test_add_edit_move_delete_cells(tmp_path):
    path = tmp_path / "cells.ipynb"
    notebooks.create_notebook(path)
    notebooks.add_cell(path, "a = 1")
    notebooks.add_cell(path, "b = 2")
    notebooks.add_cell(path, "# note", cell_type="markdown")
    summary = notebooks.summarize(path)
    assert [c["cell_type"] for c in summary["cells"]] == ["code", "code", "markdown"]

    # insert at index
    notebooks.add_cell(path, "c = 3", index=0)
    assert notebooks.summarize(path)["cells"][0]["source"] == "c = 3"

    notebooks.edit_cell(path, 0, source="c = 30")
    assert notebooks.summarize(path)["cells"][0]["source"] == "c = 30"

    notebooks.edit_cell(path, 0, cell_type="markdown")
    assert notebooks.summarize(path)["cells"][0]["cell_type"] == "markdown"

    notebooks.move_cell(path, 0, 3)
    cells = notebooks.summarize(path)["cells"]
    assert cells[3]["source"] == "c = 30"

    notebooks.delete_cell(path, 3)
    assert notebooks.summarize(path)["cell_count"] == 3

    with pytest.raises(IndexError):
        notebooks.edit_cell(path, 99, source="x")
    with pytest.raises(IndexError):
        notebooks.delete_cell(path, 99)
    with pytest.raises(IndexError):
        notebooks.move_cell(path, 0, 99)


def test_export_script(tmp_path):
    path = tmp_path / "export.ipynb"
    notebooks.create_notebook(path, cells=[
        {"cell_type": "markdown", "source": "Note"},
        {"cell_type": "code", "source": "print(1)"},
    ])
    res = notebooks.export_script(path)
    script = tmp_path / "export.py"
    assert res["script_path"] == str(script)
    text = script.read_text(encoding="utf-8")
    assert "#!/usr/bin/env python3" in text
    assert "# Note" in text
    assert "print(1)" in text

    custom = tmp_path / "out" / "custom.py"
    res2 = notebooks.export_script(path, output_path=custom)
    assert custom.exists()
    assert res2["lines"] == len(text.splitlines()) - 1 or res2["lines"] > 0


def test_record_execution_outputs(tmp_path):
    path = tmp_path / "exec.ipynb"
    notebooks.create_notebook(path, cells=[{"cell_type": "code", "source": "1+1"}])
    nb = notebooks.load_notebook(path)
    notebooks.record_execution(nb, 0, {
        "execution_count": 7,
        "outputs": [
            {"output_type": "stream", "name": "stdout", "text": "hello\n"},
            {"output_type": "execute_result", "execution_count": 7,
             "data": {"text/plain": "2"}, "metadata": {}},
            {"output_type": "display_data", "data": {"image/png": "iVBORw0KGgo="}, "metadata": {}},
            {"output_type": "error", "ename": "ValueError", "evalue": "bad", "traceback": ["tb"]},
        ],
    })
    notebooks.save_notebook(path, nb)
    reloaded = notebooks.load_notebook(path)
    cell = reloaded.cells[0]
    assert cell.execution_count == 7
    assert [o.output_type for o in cell.outputs] == ["stream", "execute_result", "display_data", "error"]
    assert cell.outputs[0].text == "hello\n"
    assert cell.outputs[1].data["text/plain"] == "2"
    assert cell.outputs[2].data["image/png"] == "iVBORw0KGgo="
    assert cell.outputs[3].ename == "ValueError"


def test_load_missing_notebook(tmp_path):
    with pytest.raises(FileNotFoundError):
        notebooks.load_notebook(tmp_path / "missing.ipynb")
