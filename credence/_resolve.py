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
from pathlib import Path

DEFAULT_DB = "epistemic_registry.db"


def credence_home() -> Path:
    """Per-user Credence state directory: CREDENCE_HOME, else ~/.credence."""
    env = os.environ.get("CREDENCE_HOME")
    return Path(env) if env else Path.home() / ".credence"


def derive_session_id(cwd: str | None = None) -> str:
    """Stable fallback session id from a directory, for callers outside Claude Code.

    This is a label only. Claims are retrieved by repository scope
    (``resolve_scope_id``) as well as by session id, so an agent-supplied session
    id that differs from Claude Code's hook payload id still sees the same claims.
    """
    return hashlib.md5((cwd or os.getcwd()).encode()).hexdigest()[:8] + "_auto"


def assert_test_isolation(db_path: str) -> None:
    """Refuse to open a database outside the test sandbox while tests run.

    The test harness sets CREDENCE_TEST_ROOT. While it is set, any on-disk
    database must live under that root or the system temporary directory, so a
    test can never write to a developer's live registry, whatever path it passes.
    """
    root = os.environ.get("CREDENCE_TEST_ROOT")
    if not root or db_path == ":memory:" or db_path.startswith("file::memory:"):
        return
    import tempfile
    real = os.path.realpath(os.path.abspath(db_path))
    allowed = [os.path.realpath(root), os.path.realpath(tempfile.gettempdir())]
    if not any(real == a or real.startswith(a.rstrip(os.sep) + os.sep) for a in allowed):
        raise RuntimeError(
            f"Credence test isolation: refusing to open {real} "
            f"(outside CREDENCE_TEST_ROOT={root})")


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


def project_root(path: str | None = None) -> str:
    """Nearest ancestor containing ``.git`` (directory or worktree file), else the path itself."""
    p = Path(path or os.getcwd()).resolve()
    for d in (p, *p.parents):
        if (d / ".git").exists():
            return str(d)
    return str(p)


def resolve_scope_id(path: str | None = None) -> str:
    """Project scope for registry rows. Same hash as integrity.get_project_id(project_root),
    inlined so the hooks avoid importing the integrity module."""
    return hashlib.sha256(project_root(path).encode()).hexdigest()[:12]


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
