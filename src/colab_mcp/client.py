"""Colab backend client (runtime assignments, keep-alive, usage).

Protocol adapted from ``google-colab-cli`` (Copyright 2026 Google LLC,
Apache-2.0) — ``colab_cli/client.py``.  Endpoints and wire formats match the
official client so the MCP server can provision and manage real Colab VMs.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum, IntEnum
from typing import Any, Callable, Optional, Union

import requests
from pydantic import BaseModel, Field

from . import config
from .errors import APIError, TooManyAssignmentsError

logger = logging.getLogger(__name__)

XSSI_PREFIX = ")]}'\n"
TUN_ENDPOINT = "/tun/m"


# --------------------------------------------------------------------------- enums
class Accelerator(str, Enum):
    NONE = "NONE"
    G4 = "G4"
    T4 = "T4"
    L4 = "L4"
    A100 = "A100"
    H100 = "H100"
    V5E1 = "V5E1"
    V6E1 = "V6E1"


class Variant(str, Enum):
    DEFAULT = "DEFAULT"
    GPU = "GPU"
    TPU = "TPU"


class AssignmentVariant(IntEnum):
    DEFAULT = 0
    GPU = 1
    TPU = 2


class Shape(IntEnum):
    STANDARD = 0
    HIGH_RAM = 1


GPU_ACCELERATORS = {a.value.lower(): a for a in (
    Accelerator.T4, Accelerator.L4, Accelerator.G4, Accelerator.A100, Accelerator.H100
)}
TPU_ACCELERATORS = {a.value.lower(): a for a in (Accelerator.V5E1, Accelerator.V6E1)}
HIGH_MEM_ONLY_ACCELERATORS = frozenset({Accelerator.L4, Accelerator.V5E1, Accelerator.V6E1})

ACCELERATOR_CATALOG = [
    {"accelerator": "NONE", "label": "CPU", "variant": "DEFAULT", "high_mem": True,
     "notes": "Free tier available. High-RAM requires a paid plan."},
    {"accelerator": "T4", "label": "GPU T4 (16 GB)", "variant": "GPU", "high_mem": True,
     "notes": "Most widely available GPU."},
    {"accelerator": "L4", "label": "GPU L4 (24 GB)", "variant": "GPU", "high_mem": False,
     "notes": "Single-shape accelerator."},
    {"accelerator": "G4", "label": "GPU G4", "variant": "GPU", "high_mem": False,
     "notes": "Requires a paid plan."},
    {"accelerator": "A100", "label": "GPU A100 (40/80 GB)", "variant": "GPU", "high_mem": True,
     "notes": "Pro+ / pay-as-you-go."},
    {"accelerator": "H100", "label": "GPU H100", "variant": "GPU", "high_mem": False,
     "notes": "Highest tier."},
    {"accelerator": "V5E1", "label": "TPU v5e-1", "variant": "TPU", "high_mem": False,
     "notes": "Single-shape TPU."},
    {"accelerator": "V6E1", "label": "TPU v6e-1", "variant": "TPU", "high_mem": False,
     "notes": "Single-shape TPU."},
]


def uuid_to_web_safe_base64(uuid_val: uuid.UUID) -> str:
    uuid_str = str(uuid_val)
    transformed = uuid_str.replace("-", "_")
    padding = "." * (44 - len(uuid_str))
    return transformed + padding


def resolve_runtime_options(
    accelerator: Optional[str] = None, high_mem: bool = False
) -> tuple[Variant, Accelerator, Shape]:
    """Map a user-facing accelerator name (T4, L4, CPU, ...) to backend enums."""
    key = (accelerator or "NONE").strip().upper()
    if key in {"CPU", "NONE", ""}:
        acc = Accelerator.NONE
        variant = Variant.DEFAULT
    elif key.lower() in GPU_ACCELERATORS:
        acc = GPU_ACCELERATORS[key.lower()]
        variant = Variant.GPU
    elif key.lower() in TPU_ACCELERATORS:
        acc = TPU_ACCELERATORS[key.lower()]
        variant = Variant.TPU
    else:
        supported = "CPU, T4, L4, G4, A100, H100, V5E1, V6E1"
        raise ValueError(f"Accélérateur inconnu: {accelerator!r}. Supportés: {supported}.")
    if high_mem and acc not in HIGH_MEM_ONLY_ACCELERATORS:
        shape = Shape.HIGH_RAM
    else:
        shape = Shape.STANDARD
    return variant, acc, shape


# --------------------------------------------------------------------------- models
class RuntimeProxyInfo(BaseModel):
    token: str
    token_expires_in_seconds: int = Field(..., alias="tokenExpiresInSeconds")
    url: str

    def expires_at(self) -> datetime:
        return datetime.now(timezone.utc) + timedelta(seconds=self.token_expires_in_seconds)


class ListedAssignment(BaseModel):
    accelerator: Accelerator
    endpoint: str
    variant: AssignmentVariant
    machine_shape: Shape = Field(..., alias="machineShape")
    runtime_proxy_info: RuntimeProxyInfo = Field(..., alias="runtimeProxyInfo")


class ListedAssignments(BaseModel):
    assignments: list[ListedAssignment]


@dataclass
class AssignmentInfo:
    endpoint: str
    token: str
    url: str
    expires_at: datetime | None
    variant: str
    accelerator: str
    machine_shape: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "url": self.url,
            "token_expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "variant": self.variant,
            "accelerator": self.accelerator,
            "machine_shape": self.machine_shape,
        }


# --------------------------------------------------------------------------- client
class ColabClient:
    """HTTP client for the Colab assignment backend (tunnel or public API)."""

    def __init__(
        self,
        session_provider: Callable[[], requests.Session],
        domain: str | None = None,
        public_api: str | None = None,
        use_public_api: bool | None = None,
        request_timeout: float | None = None,
        assign_timeout: float | None = None,
        assign_retries: int | None = None,
        assign_backoff: float | None = None,
    ):
        self._session_provider = session_provider
        self.domain = (domain or config.COLAB_DOMAIN).rstrip("/")
        self.public_api = (public_api or config.COLAB_PUBLIC_API).rstrip("/")
        self.use_public_api = config.USE_PUBLIC_API if use_public_api is None else use_public_api
        self.request_timeout = request_timeout or config.DEFAULT_REQUEST_TIMEOUT
        self.assign_timeout = assign_timeout or config.ASSIGN_TIMEOUT
        self.assign_retries = config.ASSIGN_RETRIES if assign_retries is None else assign_retries
        self.assign_backoff = config.ASSIGN_BACKOFF if assign_backoff is None else assign_backoff
        self._session: requests.Session | None = None
        self._api_mode: str | None = None  # "tunnel" | "public"

    # ------------------------------------------------------------- transport
    @property
    def session(self) -> requests.Session:
        if self._session is None:
            self._session = self._session_provider()
        return self._session

    def _strip_xssi(self, text: str) -> str:
        return text[len(XSSI_PREFIX):] if text.startswith(XSSI_PREFIX) else text

    def _request(
        self,
        method: str,
        endpoint: str,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        json_body: Any = None,
        timeout: float | None = None,
        raw: bool = False,
    ) -> Any:
        if endpoint.startswith(self.domain):
            params = dict(params or {})
            params.setdefault("authuser", "0")
        req_headers = {
            "Accept": "application/json",
            "X-Colab-Client-Agent": config.CLIENT_AGENT,
        }
        if headers:
            req_headers.update(headers)
        kwargs: dict[str, Any] = {
            "headers": req_headers,
            "params": params,
            "timeout": timeout or self.request_timeout,
        }
        if json_body is not None:
            kwargs["json"] = json_body
        elif method.upper() == "POST":
            # Google frontends reject body-less POSTs with 411 Length Required.
            kwargs["data"] = b"{}"
        logger.debug("%s %s params=%s", method, endpoint, params)
        try:
            resp = self.session.request(method, endpoint, **kwargs)
        except requests.RequestException as exc:
            raise APIError(f"{method} {endpoint} — erreur réseau: {exc}") from exc
        if not resp.ok:
            body = resp.text[:2000]
            hint = ""
            if resp.status_code in (401, 403):
                hint = (
                    " — authentification/permission refusée. Vérifiez `colab_auth_status` "
                    "(le scope `colaboratory` est requis) ou reconnectez-vous via `colab_auth_login`."
                )
            elif resp.status_code in (502, 503, 504):
                hint = (
                    " — capacité Colab temporairement indisponible ou limite d'usage ; "
                    "attendez avant de réessayer ou essayez un autre accélérateur."
                )
            raise APIError(
                f"{method} {endpoint} → HTTP {resp.status_code} {resp.reason}{hint}",
                status_code=resp.status_code,
                body=body,
            )
        if raw:
            return resp
        text = self._strip_xssi(resp.text or "")
        if not text.strip():
            return None
        try:
            return json.loads(text)
        except ValueError as exc:
            raise APIError(
                f"{method} {endpoint} → réponse non-JSON (HTTP {resp.status_code})",
                status_code=resp.status_code,
                body=text[:2000],
            ) from exc

    # ------------------------------------------------------------ assignments
    def _list_assignments_tunnel(self) -> list[AssignmentInfo]:
        data = self._request("GET", f"{self.domain}{TUN_ENDPOINT}/assignments")
        parsed = ListedAssignments.model_validate(data or {})
        out: list[AssignmentInfo] = []
        for a in parsed.assignments:
            out.append(
                AssignmentInfo(
                    endpoint=a.endpoint,
                    token=a.runtime_proxy_info.token,
                    url=a.runtime_proxy_info.url,
                    expires_at=a.runtime_proxy_info.expires_at(),
                    variant=a.variant.name,
                    accelerator=a.accelerator.value,
                    machine_shape=a.machine_shape.name,
                )
            )
        return out

    def _list_assignments_public(self) -> list[AssignmentInfo]:
        data = self._request("GET", f"{self.public_api}/v1beta/runtimes") or {}
        out: list[AssignmentInfo] = []
        for r in data.get("runtimes") or []:
            spec = r.get("runtimeSpec") or {}
            info = r.get("connectionInfo") or {}
            expires_at = None
            expires_in = 3600
            try:
                dt = datetime.fromisoformat(
                    str(info.get("expireTime", "")).replace("Z", "+00:00")
                )
                expires_at = dt
                expires_in = max(0, int((dt - datetime.now(timezone.utc)).total_seconds()))
            except Exception:
                expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)
            endpoint = info.get("endpoint") or str(r.get("name", "")).removeprefix("runtimes/")
            acc = spec.get("accelerator", "NONE")
            if acc not in {a.value for a in Accelerator}:
                acc = "NONE"
            variant = {
                "VARIANT_GPU": "GPU", "VARIANT_TPU": "TPU",
            }.get(spec.get("variant", ""), "DEFAULT")
            shape = "HIGH_RAM" if spec.get("shape") == "SHAPE_HIGHMEM" else "STANDARD"
            out.append(
                AssignmentInfo(
                    endpoint=endpoint,
                    token=info.get("token", ""),
                    url=info.get("url", ""),
                    expires_at=expires_at,
                    variant=variant,
                    accelerator=acc,
                    machine_shape=shape,
                )
            )
        return out

    def list_assignments(self) -> list[AssignmentInfo]:
        if self.use_public_api or self._api_mode == "public":
            return self._list_assignments_public()
        try:
            items = self._list_assignments_tunnel()
            self._api_mode = "tunnel"
            return items
        except APIError as exc:
            if exc.status_code not in (400, 401, 403, 404):
                raise
            logger.info("Tunnel API indisponible (%s), bascule sur l'API publique", exc.status_code)
            items = self._list_assignments_public()
            self._api_mode = "public"
            return items

    # ---------------------------------------------------------------- assign
    def _assign_url(self, notebook_hash: uuid.UUID, variant: Variant,
                    accelerator: Accelerator, shape: Shape) -> str:
        params = {"nbh": uuid_to_web_safe_base64(notebook_hash)}
        if variant != Variant.DEFAULT:
            params["variant"] = variant.value
        if accelerator != Accelerator.NONE:
            params["accelerator"] = accelerator.value
        if shape == Shape.HIGH_RAM:
            params["shape"] = "hm"
        req = requests.Request("GET", f"{self.domain}{TUN_ENDPOINT}/assign", params=params)
        return req.prepare().url

    def _get_assignment(self, url: str) -> tuple[bool, Any]:
        """GET the assign URL. Returns (already_assigned, payload)."""
        data = self._request("GET", url, timeout=self.assign_timeout)
        if isinstance(data, dict) and "runtimeProxyInfo" in data and "token" not in data:
            return True, data
        return False, data

    def _post_assignment(self, url: str, xsrf_token: str) -> Any:
        return self._request(
            "POST", url,
            headers={"X-Goog-Colab-Token": xsrf_token},
            timeout=self.assign_timeout,
        )

    def assign(
        self,
        notebook_hash: uuid.UUID | None = None,
        variant: Variant | None = None,
        accelerator: Accelerator | None = None,
        shape: Shape | None = None,
    ) -> AssignmentInfo:
        notebook_hash = notebook_hash or uuid.uuid4()
        variant = variant or Variant.DEFAULT
        accelerator = accelerator or Accelerator.NONE
        shape = shape if shape is not None else Shape.STANDARD
        url = self._assign_url(notebook_hash, variant, accelerator, shape)

        already, payload = self._get_assignment(url)
        if already:
            return self._parse_post_response(payload, variant, accelerator, shape)

        xsrf_token = (payload or {}).get("token")
        if not xsrf_token:
            raise APIError("Réponse d'assignation sans token XSRF.", body=str(payload)[:500])

        last_exc: Exception | None = None
        for attempt in range(max(0, self.assign_retries) + 1):
            try:
                post = self._post_assignment(url, xsrf_token)
                return self._parse_post_response(post, variant, accelerator, shape)
            except APIError as exc:
                if exc.status_code == 412:
                    raise TooManyAssignmentsError(
                        "Allocation refusée (HTTP 412): trop de sessions actives, limite "
                        "d'usage temporaire ou capacité insuffisante pour cet accélérateur. "
                        "Libérez une session (`colab_runtime_stop`) ou essayez un autre accélérateur."
                    ) from exc
                retryable = exc.status_code in (502, 503, 504)
                last_exc = exc
                if not retryable or attempt >= self.assign_retries:
                    raise
            except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
                if attempt >= self.assign_retries:
                    break
            delay = self.assign_backoff * (2 ** attempt)
            logger.warning("Assignation: nouvelle tentative dans %.1fs (%s)", delay, last_exc)
            time.sleep(delay)
            # Reconcile an uncertain POST before re-submitting the same request.
            already, payload = self._get_assignment(url)
            if already:
                return self._parse_post_response(payload, variant, accelerator, shape)
        raise APIError(f"Allocation échouée après plusieurs tentatives: {last_exc}")

    def _parse_post_response(self, data: dict[str, Any], variant: Variant,
                             accelerator: Accelerator, shape: Shape) -> AssignmentInfo:
        proxy = data.get("runtimeProxyInfo") or {}
        return AssignmentInfo(
            endpoint=data.get("endpoint", ""),
            token=proxy.get("token", ""),
            url=proxy.get("url", ""),
            expires_at=(
                datetime.now(timezone.utc)
                + timedelta(seconds=int(proxy.get("tokenExpiresInSeconds", 3600)))
            ),
            variant=variant.value,
            accelerator=data.get("accelerator", accelerator.value),
            machine_shape=shape.name,
        )

    def unassign(self, endpoint: str) -> None:
        url = f"{self.domain}{TUN_ENDPOINT}/unassign/{endpoint}"
        data = self._request("GET", url)
        token = (data or {}).get("token")
        if not token:
            raise APIError(f"Réponse d'unassign sans token XSRF pour {endpoint}.")
        self._request("POST", url, headers={"X-Goog-Colab-Token": token})

    def ccu_info(self) -> dict[str, Any]:
        """Account-level compute-unit balance/usage from the session backend."""
        return self._request("GET", f"{self.domain}{TUN_ENDPOINT}/ccu-info") or {}

    @staticmethod
    def notebook_url(endpoint: str, host: str | None = None) -> str:
        """Browser URL that attaches the Colab frontend to an existing VM."""
        from urllib.parse import quote

        host_clean = (host or config.COLAB_DOMAIN).rstrip("/")
        backend_path = f"/tun/m/{endpoint}"
        dbu_value = quote(backend_path, safe="")
        return (
            f"{host_clean}/notebooks/empty.ipynb?dbu={dbu_value}"
            f"#datalabBackendUrl={host_clean}{backend_path}"
        )
