"""Tests for the Colab backend HTTP client (protocol against fake backend)."""

from __future__ import annotations

import uuid

import pytest
import requests

from colab_mcp.client import (
    Accelerator,
    AssignmentInfo,
    ColabClient,
    Shape,
    Variant,
    resolve_runtime_options,
    uuid_to_web_safe_base64,
)
from colab_mcp.errors import APIError, TooManyAssignmentsError


def make_client(backend, **kw) -> ColabClient:
    return ColabClient(
        lambda: requests.Session(),
        domain=backend.url,
        assign_retries=kw.pop("assign_retries", 0),
        assign_backoff=kw.pop("assign_backoff", 0.0),
        **kw,
    )


def test_uuid_to_web_safe_base64_matches_official_format():
    u = uuid.UUID("12345678-1234-5678-1234-567812345678")
    encoded = uuid_to_web_safe_base64(u)
    assert len(encoded) == 44
    assert "-" not in encoded
    assert encoded.startswith("12345678_1234_5678_1234_567812345678")
    assert encoded.endswith("." * 8)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("CPU", ("DEFAULT", "NONE", "STANDARD")),
        ("NONE", ("DEFAULT", "NONE", "STANDARD")),
        ("", ("DEFAULT", "NONE", "STANDARD")),
        ("T4", ("GPU", "T4", "STANDARD")),
        ("t4", ("GPU", "T4", "STANDARD")),
        ("L4", ("GPU", "L4", "STANDARD")),
        ("G4", ("GPU", "G4", "STANDARD")),
        ("A100", ("GPU", "A100", "STANDARD")),
        ("H100", ("GPU", "H100", "STANDARD")),
        ("V5E1", ("TPU", "V5E1", "STANDARD")),
        ("V6E1", ("TPU", "V6E1", "STANDARD")),
    ],
)
def test_resolve_runtime_options(name, expected):
    variant, acc, shape = resolve_runtime_options(name)
    assert (variant.value, acc.value, shape.name) == expected


def test_resolve_runtime_options_high_mem():
    variant, acc, shape = resolve_runtime_options("T4", high_mem=True)
    assert shape is Shape.HIGH_RAM
    # L4 is single-shape: high_mem is ignored
    _, _, shape = resolve_runtime_options("L4", high_mem=True)
    assert shape is Shape.STANDARD


def test_resolve_runtime_options_unknown():
    with pytest.raises(ValueError, match="Accélérateur inconnu"):
        resolve_runtime_options("B200")


def test_assign_flow_full(backend):
    calls = {"post": 0}

    def handler(req):
        if req.method == "GET" and req.path == "/tun/m/assign":
            return 200, {"token": "xsrf-123"}
        if req.method == "POST" and req.path == "/tun/m/assign":
            calls["post"] += 1
            assert req.headers.get("x-goog-colab-token") == "xsrf-123"
            return 200, {
                "endpoint": "ep-abc",
                "accelerator": "T4",
                "runtimeProxyInfo": {
                    "token": "proxy-tok",
                    "tokenExpiresInSeconds": 3600,
                    "url": "https://runtime.example/api",
                },
            }
        return 404, {"error": "unexpected"}

    backend.on(handler)
    client = make_client(backend)
    nbh = uuid.UUID("12345678-1234-5678-1234-567812345678")
    info = client.assign(notebook_hash=nbh, variant=Variant.GPU,
                         accelerator=Accelerator.T4, shape=Shape.HIGH_RAM)

    assert isinstance(info, AssignmentInfo)
    assert info.endpoint == "ep-abc"
    assert info.token == "proxy-tok"
    assert info.url == "https://runtime.example/api"
    assert info.variant == "GPU"
    assert info.accelerator == "T4"
    assert info.machine_shape == "HIGH_RAM"
    assert info.expires_at is not None

    get_req = backend.requests[0]
    assert get_req.q("variant") == "GPU"
    assert get_req.q("accelerator") == "T4"
    assert get_req.q("shape") == "hm"
    assert get_req.q("authuser") == "0"
    assert get_req.q("nbh") == uuid_to_web_safe_base64(nbh)
    assert get_req.headers.get("x-colab-client-agent") == "colab-cli"
    assert get_req.headers.get("accept") == "application/json"

    post_req = backend.requests[1]
    assert post_req.q("variant") == "GPU"
    assert post_req.body == b"{}"
    assert calls["post"] == 1


def test_assign_already_assigned_skips_post(backend):
    def handler(req):
        if req.method == "GET":
            return 200, {
                "endpoint": "ep-existing",
                "accelerator": "T4",
                "runtimeProxyInfo": {
                    "token": "tok",
                    "tokenExpiresInSeconds": 1200,
                    "url": "https://rt",
                },
            }
        return 500, {"error": "should not post"}

    backend.on(handler)
    client = make_client(backend)
    info = client.assign(variant=Variant.GPU, accelerator=Accelerator.T4)
    assert info.endpoint == "ep-existing"
    assert [r.method for r in backend.requests] == ["GET"]


def test_assign_412_raises_too_many_assignments(backend):
    def handler(req):
        if req.method == "GET":
            return 200, {"token": "xsrf"}
        return 412, {"error": "quota"}

    backend.on(handler)
    client = make_client(backend)
    with pytest.raises(TooManyAssignmentsError):
        client.assign(variant=Variant.GPU, accelerator=Accelerator.T4)


def test_assign_retries_on_503_then_succeeds(backend):
    state = {"posts": 0}

    def handler(req):
        if req.method == "GET":
            return 200, {"token": "xsrf"}
        state["posts"] += 1
        if state["posts"] == 1:
            return 503, {"error": "unavailable"}
        return 200, {
            "endpoint": "ep-ok",
            "accelerator": "T4",
            "runtimeProxyInfo": {"token": "t", "tokenExpiresInSeconds": 60, "url": "https://rt"},
        }

    backend.on(handler)
    client = make_client(backend, assign_retries=2)
    info = client.assign(variant=Variant.GPU, accelerator=Accelerator.T4)
    assert info.endpoint == "ep-ok"
    assert state["posts"] == 2


def test_assign_missing_xsrf_token(backend):
    backend.on(lambda req: (200, {"something": "else"}))
    client = make_client(backend)
    with pytest.raises(APIError, match="XSRF"):
        client.assign()


def test_list_assignments_tunnel_with_xssi_prefix(backend):
    payload = {
        "assignments": [
            {
                "accelerator": "T4",
                "endpoint": "ep-1",
                "variant": 1,
                "machineShape": 1,
                "runtimeProxyInfo": {"token": "tok1", "tokenExpiresInSeconds": 3000, "url": "https://r1"},
            },
            {
                "accelerator": "NONE",
                "endpoint": "ep-2",
                "variant": 0,
                "machineShape": 0,
                "runtimeProxyInfo": {"token": "tok2", "tokenExpiresInSeconds": 30, "url": "https://r2"},
            },
        ]
    }
    import json

    body = ")]}'\n" + json.dumps(payload)
    backend.on(lambda req: (200, body))
    client = make_client(backend)
    items = client.list_assignments()
    assert [i.endpoint for i in items] == ["ep-1", "ep-2"]
    assert items[0].variant == "GPU"
    assert items[0].machine_shape == "HIGH_RAM"
    assert items[0].accelerator == "T4"
    assert items[1].variant == "DEFAULT"
    assert items[1].machine_shape == "STANDARD"
    assert backend.requests[0].path == "/tun/m/assignments"


def test_list_assignments_falls_back_to_public_api(backend):
    def handler(req):
        if req.path == "/tun/m/assignments":
            return 403, {"error": "forbidden"}
        if req.path == "/v1beta/runtimes":
            return 200, {
                "runtimes": [
                    {
                        "name": "runtimes/rt-9",
                        "runtimeSpec": {"accelerator": "L4", "variant": "VARIANT_GPU", "shape": "SHAPE_HIGHMEM"},
                        "connectionInfo": {
                            "endpoint": "rt-9",
                            "token": "pub-tok",
                            "url": "https://pub-rt",
                            "expireTime": "2099-01-01T00:00:00Z",
                        },
                    }
                ]
            }
        return 404, {}

    backend.on(handler)
    client = make_client(backend, public_api=backend.url)
    items = client.list_assignments()
    assert len(items) == 1
    assert items[0].endpoint == "rt-9"
    assert items[0].token == "pub-tok"
    assert items[0].variant == "GPU"
    assert items[0].accelerator == "L4"
    assert items[0].machine_shape == "HIGH_RAM"
    assert client._api_mode == "public"
    # Subsequent list calls go straight to the public API
    client.list_assignments()
    assert backend.requests[-1].path == "/v1beta/runtimes"


def test_list_assignments_propagates_unexpected_error(backend):
    backend.on(lambda req: (500, {"error": "boom"}))
    client = make_client(backend)
    with pytest.raises(APIError) as exc_info:
        client.list_assignments()
    assert exc_info.value.status_code == 500
    assert "boom" in exc_info.value.body


def test_unassign_flow(backend):
    def handler(req):
        if req.path == "/tun/m/unassign/ep-abc":
            if req.method == "GET":
                return 200, {"token": "u-xsrf"}
            assert req.headers.get("x-goog-colab-token") == "u-xsrf"
            return 200, {}
        return 404, {}

    backend.on(handler)
    client = make_client(backend)
    client.unassign("ep-abc")
    assert [(r.method, r.path) for r in backend.requests] == [
        ("GET", "/tun/m/unassign/ep-abc"),
        ("POST", "/tun/m/unassign/ep-abc"),
    ]


def test_unassign_missing_token(backend):
    backend.on(lambda req: (200, {}))
    client = make_client(backend)
    with pytest.raises(APIError, match="unassign"):
        client.unassign("ep")


def test_ccu_info_and_auth_error_hint(backend):
    def handler(req):
        if req.path == "/tun/m/ccu-info":
            return 200, {"balance": 12.5}
        if req.path == "/tun/m/assignments":
            return 403, {"error": "ACCESS_TOKEN_SCOPE_INSUFFICIENT"}
        return 404, {}

    backend.on(handler)
    client = make_client(backend)
    assert client.ccu_info() == {"balance": 12.5}
    with pytest.raises(APIError) as exc_info:
        client._request("GET", f"{backend.url}/tun/m/assignments")
    assert exc_info.value.status_code == 403
    assert "colaboratory" in str(exc_info.value)


def test_non_json_response_raises_api_error(backend):
    backend.on(lambda req: (200, "<html>login page</html>"))
    client = make_client(backend)
    with pytest.raises(APIError, match="non-JSON"):
        client._request("GET", f"{backend.url}/tun/m/assignments")


def test_notebook_url_encodes_backend():
    url = ColabClient.notebook_url("ep-123", host="https://colab.research.google.com")
    assert "dbu=%2Ftun%2Fm%2Fep-123" in url
    assert "#datalabBackendUrl=https://colab.research.google.com/tun/m/ep-123" in url
