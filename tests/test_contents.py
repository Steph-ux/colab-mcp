"""Tests for the Jupyter contents client against an in-memory fake FS."""

from __future__ import annotations

import base64

import pytest

from colab_mcp.contents import ContentsClient
from colab_mcp.errors import APIError, FileOperationError


class FakeFS:
    """In-memory emulation of the Jupyter contents API."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.dirs: set[str] = {""}
        self.requests = []

    def _ensure_parents(self, path: str):
        parts = path.split("/")[:-1]
        cur = ""
        for p in parts:
            cur = f"{cur}/{p}" if cur else p
            self.dirs.add(cur)

    def handler(self, req):
        from urllib.parse import unquote

        self.requests.append(req)
        assert req.q("authuser") == "0"
        clean = unquote(req.path.removeprefix("/api/contents/")).strip("/")
        if req.method == "GET":
            if req.q("content") == "0":
                if clean in self.files or clean in self.dirs:
                    return 200, {
                        "name": clean.rsplit("/", 1)[-1], "path": clean,
                        "type": "directory" if clean in self.dirs else "file",
                        "size": len(self.files.get(clean, b"")),
                    }
                return 404, {"error": "not found"}
            if clean in self.dirs:
                content = []
                # direct children only
                for name in sorted(set(self.dirs) | set(self.files)):
                    if name == clean or not name:
                        continue
                    parent = name.rsplit("/", 1)[0] if "/" in name else ""
                    if parent == clean:
                        is_dir = name in self.dirs
                        content.append({
                            "name": name.rsplit("/", 1)[-1], "path": name,
                            "type": "directory" if is_dir else "file",
                            "mimetype": None if is_dir else "text/plain",
                            "size": None if is_dir else len(self.files[name]),
                            "writable": True,
                        })
                return 200, {"name": clean.rsplit("/", 1)[-1], "path": clean,
                             "type": "directory", "content": content}
            if clean in self.files:
                raw = self.files[clean]
                try:
                    text = raw.decode("utf-8")
                    return 200, {"name": clean.rsplit("/", 1)[-1], "path": clean, "type": "file",
                                 "mimetype": "text/plain", "format": "text", "content": text}
                except UnicodeDecodeError:
                    return 200, {"name": clean.rsplit("/", 1)[-1], "path": clean, "type": "file",
                                 "mimetype": "application/octet-stream", "format": "base64",
                                 "content": base64.b64encode(raw).decode("ascii")}
            return 404, {"error": "not found"}
        if req.method == "PUT":
            body = req.json()
            if body.get("type") == "directory":
                self.dirs.add(clean)
                self._ensure_parents(clean)
                return 201, {"name": clean.rsplit("/", 1)[-1], "path": clean, "type": "directory"}
            data = base64.b64decode(body.get("content") or "") if body.get("format") == "base64" \
                else (body.get("content") or "").encode("utf-8")
            self.files[clean] = data
            self._ensure_parents(clean)
            return 201, {"name": body.get("name"), "path": clean, "type": "file",
                         "size": len(data), "format": "base64", "mimetype": "text/plain"}
        if req.method == "DELETE":
            if clean in self.files:
                del self.files[clean]
                return 204, b""
            if clean in self.dirs:
                self.dirs.discard(clean)
                return 204, b""
            return 404, {"error": "not found"}
        if req.method == "POST":
            body = req.json()
            new = body["path"].strip("/")
            if clean in self.files:
                self.files[new] = self.files.pop(clean)
                return 200, {"path": new}
            if clean in self.dirs:
                self.dirs.discard(clean)
                self.dirs.add(new)
                return 200, {"path": new}
            return 404, {"error": "not found"}
        return 405, {"error": "method"}


@pytest.fixture
def fs_backend(backend):
    fs = FakeFS()
    backend.on(fs.handler)
    return backend, fs


def test_list_dir_root(fs_backend):
    backend, fs = fs_backend
    fs.files["hello.txt"] = b"hi"
    fs.dirs.add("sub")
    client = ContentsClient(backend.url, "proxy-token")
    entries = client.list_entries("")
    assert {e["name"] for e in entries} == {"hello.txt", "sub"}
    assert backend.requests[0].q("colab-runtime-proxy-token") == "proxy-token"
    assert backend.requests[0].q("authuser") == "0"


def test_read_text_and_binary(fs_backend):
    backend, fs = fs_backend
    fs.files["notes.txt"] = "héllo".encode("utf-8")
    fs.files["bin.dat"] = bytes([0, 1, 2, 255, 254])
    client = ContentsClient(backend.url, "t")
    text = client.read_bytes("notes.txt")
    assert text["bytes"] == "héllo".encode("utf-8")
    assert text["size"] == len("héllo".encode("utf-8"))
    assert text["format"] == "text"
    binary = client.read_bytes("bin.dat")
    assert binary["bytes"] == bytes([0, 1, 2, 255, 254])
    assert binary["format"] == "base64"


def test_read_directory_raises(fs_backend):
    backend, fs = fs_backend
    fs.dirs.add("folder")
    client = ContentsClient(backend.url, "t")
    with pytest.raises(IsADirectoryError):
        client.read_bytes("folder")


def test_read_missing_raises_file_not_found(fs_backend):
    backend, _ = fs_backend
    client = ContentsClient(backend.url, "t")
    with pytest.raises(FileNotFoundError):
        client.read_bytes("nope.txt")


def test_write_upload_download_roundtrip(fs_backend, tmp_path):
    backend, fs = fs_backend
    client = ContentsClient(backend.url, "t")
    res = client.write_text("dir/sub/out.txt", "contenu")
    assert res["type"] == "file"
    assert "dir/sub" in fs.dirs
    assert fs.files["dir/sub/out.txt"] == "contenu".encode("utf-8")

    local_src = tmp_path / "upload.bin"
    local_src.write_bytes(bytes(range(256)))
    up = client.upload(local_src, "data/upload.bin")
    assert up["size"] == 256
    assert fs.files["data/upload.bin"] == bytes(range(256))

    local_dst = tmp_path / "nested" / "downloaded.bin"
    down = client.download("data/upload.bin", local_dst)
    assert down["size"] == 256
    assert local_dst.read_bytes() == bytes(range(256))


def test_write_empty_path_rejected(fs_backend):
    backend, _ = fs_backend
    client = ContentsClient(backend.url, "t")
    with pytest.raises(FileOperationError):
        client.write_bytes("", b"x")


def test_upload_missing_local_raises(fs_backend, tmp_path):
    backend, _ = fs_backend
    client = ContentsClient(backend.url, "t")
    with pytest.raises(FileOperationError):
        client.upload(tmp_path / "missing.bin", "x.bin")


def test_mkdir_delete_rename_exists_stat(fs_backend):
    backend, fs = fs_backend
    client = ContentsClient(backend.url, "t")
    client.mkdir("newdir")
    assert "newdir" in fs.dirs
    assert client.exists("newdir") is True
    assert client.exists("ghost") is False
    client.write_text("a.txt", "abc")
    st = client.stat("a.txt")
    assert st["type"] == "file" and st["size"] == 3
    client.rename("a.txt", "b.txt")
    assert "b.txt" in fs.files and "a.txt" not in fs.files
    client.delete("b.txt")
    assert "b.txt" not in fs.files
    with pytest.raises(FileNotFoundError):
        client.list_entries("b.txt")


def test_http_error_raises_api_error(fs_backend):
    backend, _ = fs_backend
    backend.on(lambda req: (500, {"error": "internal"}))
    client = ContentsClient(backend.url, "t")
    with pytest.raises(APIError) as exc_info:
        client.list_dir("")
    assert exc_info.value.status_code == 500


def test_path_is_quoted(fs_backend):
    backend, fs = fs_backend
    fs.files["my file #1.txt"] = b"x"
    client = ContentsClient(backend.url, "t")
    data = client.read_bytes("my file #1.txt")
    assert data["bytes"] == b"x"
    assert "%20" in backend.requests[-1].path
