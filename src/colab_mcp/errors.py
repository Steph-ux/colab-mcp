"""Typed errors surfaced to MCP clients."""

from __future__ import annotations


class ColabMCPError(Exception):
    """Base class for all colab-mcp errors."""

    code = "colab_error"


class AuthError(ColabMCPError):
    code = "auth_error"


class LoginRequiredError(AuthError):
    code = "login_required"


class APIError(ColabMCPError):
    code = "api_error"

    def __init__(self, message: str, status_code: int | None = None, body: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class TooManyAssignmentsError(ColabMCPError):
    code = "too_many_assignments"


class SessionNotFoundError(ColabMCPError):
    code = "session_not_found"


class NoActiveSessionError(ColabMCPError):
    code = "no_active_session"


class ExecutionTimeoutError(ColabMCPError):
    code = "execution_timeout"


class ExecutionError(ColabMCPError):
    code = "execution_error"


class FileOperationError(ColabMCPError):
    code = "file_error"
