"""Runtime configuration for colab-mcp.

All values can be overridden through environment variables so the MCP server
can be configured from the client's ``mcpServers`` block without editing code.
"""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "colab-mcp"

CONFIG_DIR = Path(
    os.environ.get("COLAB_MCP_CONFIG_DIR") or (Path.home() / ".config" / APP_NAME)
)
TOKEN_PATH = CONFIG_DIR / "oauth_token.json"
SESSIONS_PATH = CONFIG_DIR / "sessions.json"
SETTINGS_PATH = CONFIG_DIR / "settings.json"
# Pending OAuth login (PKCE verifier + redirect URI) kept next to the token so a
# restarted MCP server can still complete a login started in a previous process.
PENDING_LOGIN_FILENAME = "pending_login.json"

# Colab endpoints (same production endpoints used by the official Colab CLI).
COLAB_DOMAIN = os.environ.get("COLAB_MCP_DOMAIN", "https://colab.research.google.com")
COLAB_API = "https://colab.pa.googleapis.com"
COLAB_PUBLIC_API = "https://colaboratory.googleapis.com"

# Scopes required by the Colab backend (from google-colab-cli auth.py).
SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/userinfo.profile",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/colaboratory",
    "https://www.googleapis.com/auth/drive.file",
]

# Redirect used by the "remote copy-paste" flow (same as gcloud ADC login).
# This exact URI is pre-registered for the bundled OAuth client.
REMOTE_REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"

CLIENT_AGENT = os.environ.get("COLAB_MCP_CLIENT_AGENT", "colab-cli")

DEFAULT_REQUEST_TIMEOUT = float(os.environ.get("COLAB_MCP_REQUEST_TIMEOUT", "120"))
ASSIGN_TIMEOUT = float(os.environ.get("COLAB_MCP_ASSIGN_TIMEOUT", "240"))
ASSIGN_RETRIES = int(os.environ.get("COLAB_MCP_ASSIGN_RETRIES", "3"))
ASSIGN_BACKOFF = float(os.environ.get("COLAB_MCP_ASSIGN_BACKOFF", "5"))
KERNEL_IDLE_TIMEOUT = float(os.environ.get("COLAB_MCP_KERNEL_TIMEOUT", "300"))
TOKEN_REFRESH_MARGIN_SECONDS = 600

# Google Drive mount: the Drive consent link must be approved while the runtime
# stays connected (Colab reclaims unconnected VMs quickly).  `colab_drive_mount`
# therefore opens the browser and polls the propagation endpoint for up to
# DRIVE_AUTH_WAIT seconds before giving up and returning `auth_required`.
DRIVE_AUTH_WAIT = float(os.environ.get("COLAB_MCP_DRIVE_WAIT", "240"))
DRIVE_AUTH_POLL_INTERVAL = float(os.environ.get("COLAB_MCP_DRIVE_POLL", "3"))
# While the user approves the consent page, the runtime must not go silent for
# too long or Colab reclaims it; ping the kernel every N seconds.
DRIVE_AUTH_KEEPALIVE = float(os.environ.get("COLAB_MCP_DRIVE_KEEPALIVE", "45"))
# How long a consent ticket obtained by a timed-out `colab_drive_mount` stays
# reusable, so "approve the link then call the tool again" propagates the
# credentials instead of restarting the flow (and discarding the approval).
DRIVE_CONSENT_TTL = float(os.environ.get("COLAB_MCP_DRIVE_CONSENT_TTL", "900"))
DRIVE_OPEN_BROWSER = os.environ.get("COLAB_MCP_DRIVE_NO_BROWSER", "").strip().lower() not in {
    "1",
    "true",
    "yes",
}

# Authentication provider: "oauth2" (default, browser consent) or "adc".
AUTH_MODE = os.environ.get("COLAB_MCP_AUTH", "oauth2").strip().lower()

# How long a pending OAuth login stays completable.  The PKCE verifier is on
# disk, so this window also covers a server restart between `colab_auth_login`
# and `colab_auth_complete`.
PENDING_LOGIN_TTL = float(os.environ.get("COLAB_MCP_PENDING_LOGIN_TTL", "600"))

# Set COLAB_MCP_PUBLIC_API=1 to force the public Colab API
# (colaboratory.googleapis.com) instead of the tunnel API.
USE_PUBLIC_API = os.environ.get("COLAB_MCP_PUBLIC_API", "").strip().lower() in {
    "1",
    "true",
    "yes",
}

# Execution jobs retained in memory for polling.
MAX_RETAINED_JOBS = int(os.environ.get("COLAB_MCP_MAX_JOBS", "200"))
# Maximum bytes of text output returned per execution (tail-truncated).
MAX_OUTPUT_CHARS = int(os.environ.get("COLAB_MCP_MAX_OUTPUT_CHARS", "200000"))
