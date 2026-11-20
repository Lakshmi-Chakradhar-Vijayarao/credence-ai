"""Shared resolution of the registry path and session id for the Claude Code hooks.

The observer (UserPromptSubmit) writes constraints and the gate (PreToolUse) reads
them, so both must agree on the same database file and the same session id.

Session id, in order:
  1. CREDENCE_SESSION_ID, if set (explicit override);
  2. the ``session_id`` Claude Code sends in every hook payload;
  3. a stable id derived from the working directory (callers outside Claude Code).

Database path, in the same order as the MCP server:
  CREDENCE_DB_PATH -> CREDENCE_DB -> CREDENCE_REGISTRY_PATH -> epistemic_registry.db.
A relative path is resolved against the payload's ``cwd`` (falling back to the
process working directory), so the two hooks always open the same file.
"""

from __future__ import annotations

import hashlib
import os

DEFAULT_DB = "epistemic_registry.db"


def derive_session_id(cwd: str | None = None) -> str:
    """Stable session id from a directory, matching the CLAUDE.md derivation."""
    return hashlib.md5((cwd or os.getcwd()).encode()).hexdigest()[:8] + "_auto"


def resolve_session_id(payload: dict | None = None) -> str:
    payload = payload or {}
    env_sid = os.environ.get("CREDENCE_SESSION_ID")
    if env_sid:
        return env_sid
    sid = payload.get("session_id")
    if isinstance(sid, str) and sid.strip():
        return sid.strip()
    cwd = payload.get("cwd")
    return derive_session_id(cwd if isinstance(cwd, str) and cwd else None)


def resolve_db_path(payload: dict | None = None) -> str:
    payload = payload or {}
    path = (
        os.environ.get("CREDENCE_DB_PATH")
        or os.environ.get("CREDENCE_DB")
        or os.environ.get("CREDENCE_REGISTRY_PATH")
        or DEFAULT_DB
    )
    if not os.path.isabs(path):
        cwd = payload.get("cwd")
        base = cwd if isinstance(cwd, str) and cwd else os.getcwd()
        path = os.path.join(base, path)
    return path
