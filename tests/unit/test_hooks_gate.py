"""
test_hooks_gate.py — the Claude Code hook pair (observer -> gate) end to end.

Regression tests for the November 2026 known issue: the PreToolUse gate only
enforced when CREDENCE_SESSION_ID was set, because the observer filed constraints
under a cwd-derived id the gate never read. Both hooks now resolve the session id
and database path through credence._resolve.

Every test runs the hooks as subprocesses against a temporary database with all
CREDENCE_* variables removed, so the developer's live registry is never touched.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from credence._resolve import derive_session_id, resolve_db_path, resolve_session_id  # noqa: E402
from credence.hooks import _matches, _numbers  # noqa: E402
from credence.registry import CredenceRegistry  # noqa: E402


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CREDENCE_")}
    env["CREDENCE_NO_LOG"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    env.update(extra)
    return env


def _run(module, payload, cwd, **env):
    return subprocess.run(
        [sys.executable, "-m", module],
        input=json.dumps(payload), capture_output=True, text=True,
        cwd=cwd, env=_clean_env(**env), timeout=60,
    )


@pytest.fixture
def project(tmp_path):
    """A project directory with an (empty) registry at the default path."""
    CredenceRegistry(str(tmp_path / "epistemic_registry.db"))
    return tmp_path


def _write(cwd, sid, content, tool="Write"):
    return {"session_id": sid, "cwd": str(cwd), "hook_event_name": "PreToolUse",
            "tool_name": tool, "tool_input": {"file_path": "config.py", "content": content}}


def _prompt(cwd, sid, text):
    return {"session_id": sid, "cwd": str(cwd), "hook_event_name": "UserPromptSubmit",
            "prompt": text}


# ── The original bug: observer -> gate without CREDENCE_SESSION_ID ───────────

def test_observer_then_gate_blocks_without_env(project):
    obs = _run("credence.observer", _prompt(project, "sess-A", "I think the rate limit is 50 req/min"), project)
    assert obs.returncode == 0
    gate = _run("credence.hooks", _write(project, "sess-A", "RATE_LIMIT = 50"), project)
    assert gate.returncode == 2, gate.stderr
    assert "blocked" in gate.stderr


def test_gate_ignores_other_sessions(project):
    _run("credence.observer", _prompt(project, "sess-A", "I think the rate limit is 50 req/min"), project)
    gate = _run("credence.hooks", _write(project, "sess-B", "RATE_LIMIT = 50"), project)
    assert gate.returncode == 0


def test_env_session_overrides_payload(project):
    reg = CredenceRegistry(str(project / "epistemic_registry.db"))
    reg.register(content="the timeout is roughly 500ms", session_id="pinned")
    gate = _run("credence.hooks", _write(project, "sess-X", "TIMEOUT_MS = 500"), project,
                CREDENCE_SESSION_ID="pinned")
    assert gate.returncode == 2, gate.stderr


def test_credence_db_path_alias_is_read(tmp_path):
    db = tmp_path / "elsewhere.db"
    CredenceRegistry(str(db)).register(content="max retries is 5 I believe", session_id="s1")
    gate = _run("credence.hooks", _write(tmp_path, "s1", "MAX_RETRIES = 5"), tmp_path,
                CREDENCE_DB_PATH=str(db))
    assert gate.returncode == 2, gate.stderr


# ── Value-level matching (no more over-blocking on shared words) ─────────────

def test_different_value_is_allowed(project):
    CredenceRegistry(str(project / "epistemic_registry.db")).register(
        content="the rate limit is 50 req/min", session_id="s1")
    gate = _run("credence.hooks", _write(project, "s1", "RATE_LIMIT = 100"), project)
    assert gate.returncode == 0


def test_unrelated_write_is_allowed(project):
    CredenceRegistry(str(project / "epistemic_registry.db")).register(
        content="the rate limit is 50 req/min", session_id="s1")
    gate = _run("credence.hooks", _write(project, "s1", "print('hello world')"), project)
    assert gate.returncode == 0


def test_small_number_alone_does_not_block():
    ok, _ = _matches("retry 3 times on failure", "values = [1, 2, 3]")
    assert not ok


def test_number_plus_shared_word_blocks():
    ok, ev = _matches("retry 3 times on failure", "MAX_RETRY = 3")
    assert ok and "3" in ev


def test_numberless_constraint_needs_two_words():
    assert _matches("probably a race condition in the scheduler", "fix scheduler race")[0]
    assert not _matches("probably a race condition in the scheduler", "fix scheduler")[0]


def test_no_registry_passes_through(tmp_path):
    gate = _run("credence.hooks", _write(tmp_path, "s1", "RATE_LIMIT = 50"), tmp_path)
    assert gate.returncode == 0


# ── Helpers ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("limit is 50 req/min", {"50"}),
    ("expires in 3600s", {"3600"}),
    ("about 500ms", {"500"}),
    ("1,000 users", {"1000"}),
    ("threshold 0.5", {"0.5"}),
    ("RATE_LIMIT=50", {"50"}),
    ("model v2 and gpt4", set()),
])
def test_numbers(text, expected):
    assert _numbers(text) == expected


def test_resolve_order(monkeypatch, tmp_path):
    for k in ("CREDENCE_SESSION_ID", "CREDENCE_DB_PATH", "CREDENCE_DB", "CREDENCE_REGISTRY_PATH"):
        monkeypatch.delenv(k, raising=False)
    assert resolve_session_id({"session_id": "abc"}) == "abc"
    assert resolve_session_id({"cwd": str(tmp_path)}) == derive_session_id(str(tmp_path))
    monkeypatch.setenv("CREDENCE_SESSION_ID", "env")
    assert resolve_session_id({"session_id": "abc"}) == "env"
    assert resolve_db_path({"cwd": str(tmp_path)}) == str(tmp_path / "epistemic_registry.db")
    monkeypatch.setenv("CREDENCE_DB", "x.db")
    monkeypatch.setenv("CREDENCE_DB_PATH", "/abs/y.db")
    assert resolve_db_path({"cwd": str(tmp_path)}) == "/abs/y.db"


# ── Observer false positive found 18 Nov 2026: a pasted review blocked every write ─

def test_pasted_content_is_never_registered(project):
    pasted = ('<pasted_content id="ab12">\nReview: remove "(build 1/2/3)". I think the rate limit '
              'is probably 50 req/min.\n</pasted_content id="ab12">')
    _run("credence.observer", _prompt(project, "sess-P", pasted), project)
    reg = CredenceRegistry(str(project / "epistemic_registry.db"))
    assert reg.list_uncertain("sess-P") == []
    gate = _run("credence.hooks", _write(project, "sess-P", "RATE_LIMIT = 50\nstep 1 of 2"), project)
    assert gate.returncode == 0


def test_long_message_registers_sentences_not_the_blob(project):
    filler = "We discussed many unrelated things about the plan and the layout. " * 10
    msg = filler + "I think the timeout is roughly 500ms for the payments API. " + filler
    _run("credence.observer", _prompt(project, "sess-L", msg), project)
    items = CredenceRegistry(str(project / "epistemic_registry.db")).list_uncertain("sess-L")
    assert len(items) == 1 and "500ms" in items[0]["content"] and len(items[0]["content"]) < 120
    assert _run("credence.hooks", _write(project, "sess-L", "TIMEOUT_MS = 500"), project).returncode == 2
    assert _run("credence.hooks", _write(project, "sess-L", "layout step 1 of the plan"), project).returncode == 0
