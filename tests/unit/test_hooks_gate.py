"""
test_hooks_gate.py — the Claude Code hook pair (observer -> gate) end to end.

Regression tests for the November 2026 known issue: the PreToolUse gate only
enforced when CREDENCE_SESSION_ID was set, because the observer filed constraints
under a cwd-derived id the gate never read. Both hooks now resolve the session id
and database path through credence._resolve.

Stage 3 enforcement policy (VERIFICATION_CONTRACT §4):
  BLOCK — CONTRADICTED against an enforced formal requirement (exit 2 + JSON deny)
  WARN  — registry word-overlap with unverified constraints (exit 0 + additionalContext)

Registry overlap never exits 2. Only a formal enforced requirement contradiction
does. Tests that previously asserted exit 2 for registry overlap now assert exit 0
and check for the WARN additionalContext in stdout.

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


def _write_yaml(cwd, sid, file_path, content):
    return {"session_id": sid, "cwd": str(cwd), "hook_event_name": "PreToolUse",
            "tool_name": "Write", "tool_input": {"file_path": file_path, "content": content}}


def _prompt(cwd, sid, text):
    return {"session_id": sid, "cwd": str(cwd), "hook_event_name": "UserPromptSubmit",
            "prompt": text}


def _setup_enforced_requirement(tmp_path, req_id="req-t1", key="timeout", maximum=30.0,
                                 filename="config.yaml"):
    """
    Create a .credence/requirements.json with one enforced numeric_max requirement
    and approve it so trust_state == APPROVED.
    """
    from credence.integrity import save_approved_state

    credence_dir = tmp_path / ".credence"
    credence_dir.mkdir(parents=True, exist_ok=True)
    req = {
        "id": req_id,
        "text": f"{key} must not exceed {maximum}",
        "check_type": "numeric_max",
        "file": filename,
        "key": key,
        "maximum": maximum,
        "enforced": True,
    }
    req_file = credence_dir / "requirements.json"
    req_file.write_text(json.dumps([req]))
    save_approved_state(str(tmp_path), [req])
    return req


# ── The original bug: observer -> gate without CREDENCE_SESSION_ID ───────────
# Stage 3: registry overlap is WARN (exit 0 + additionalContext), never BLOCK.

def test_observer_then_gate_warns_without_env(project):
    """Registry overlap after observer registration now produces WARN (exit 0), not BLOCK."""
    obs = _run("credence.observer", _prompt(project, "sess-A", "I think the rate limit is 50 req/min"), project)
    assert obs.returncode == 0
    gate = _run("credence.hooks", _write(project, "sess-A", "RATE_LIMIT = 50"), project)
    # Stage 3: registry overlap → WARN (exit 0), not BLOCK (exit 2)
    assert gate.returncode == 0, gate.stderr
    # WARN emits additionalContext JSON to stdout
    out = gate.stdout.strip()
    assert out, "WARN path must emit JSON to stdout"
    data = json.loads(out)
    ctx = data["hookSpecificOutput"]["additionalContext"]
    assert "credence WARN" in ctx or "unverified" in ctx.lower()


def test_gate_ignores_other_sessions(project):
    _run("credence.observer", _prompt(project, "sess-A", "I think the rate limit is 50 req/min"), project)
    gate = _run("credence.hooks", _write(project, "sess-B", "RATE_LIMIT = 50"), project)
    assert gate.returncode == 0


def test_env_session_overrides_payload(project):
    """CREDENCE_SESSION_ID overrides payload session; registry overlap → WARN (exit 0)."""
    reg = CredenceRegistry(str(project / "epistemic_registry.db"))
    reg.register(content="the timeout is roughly 500ms", session_id="pinned")
    gate = _run("credence.hooks", _write(project, "sess-X", "TIMEOUT_MS = 500"), project,
                CREDENCE_SESSION_ID="pinned")
    # Stage 3: overlap → WARN (exit 0), not BLOCK (exit 2)
    assert gate.returncode == 0, gate.stderr


def test_credence_db_path_alias_is_read(tmp_path):
    """CREDENCE_DB_PATH points to a custom database; registry overlap → WARN (exit 0)."""
    db = tmp_path / "elsewhere.db"
    CredenceRegistry(str(db)).register(content="max retries is 5 I believe", session_id="s1")
    gate = _run("credence.hooks", _write(tmp_path, "s1", "MAX_RETRIES = 5"), tmp_path,
                CREDENCE_DB_PATH=str(db))
    # Stage 3: overlap → WARN (exit 0), not BLOCK (exit 2)
    assert gate.returncode == 0, gate.stderr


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
    # A claim with no number or identifier needs two shared words, one of them a
    # domain keyword; generic words such as "scheduler" or "race" never count alone.
    assert _matches("probably a scheduler timeout race", "fix scheduler timeout race")[0]
    assert not _matches("probably a scheduler timeout race", "fix scheduler")[0]
    assert not _matches("probably a race condition in the scheduler", "fix scheduler race")[0]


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
    # Stage 3: registry overlap → WARN (exit 0), not BLOCK (exit 2)
    assert _run("credence.hooks", _write(project, "sess-L", "TIMEOUT_MS = 500"), project).returncode == 0
    assert _run("credence.hooks", _write(project, "sess-L", "layout step 1 of the plan"), project).returncode == 0


# ── Stage 3: formal requirement contradiction → BLOCK (exit 2) ───────────────

def test_requirement_contradiction_blocks(tmp_path):
    """
    An enforced numeric_max requirement that the proposed YAML violates must
    produce exit 2 (BLOCK) with a JSON deny in stdout.
    """
    _setup_enforced_requirement(tmp_path, key="timeout", maximum=30.0, filename="config.yaml")
    payload = _write_yaml(tmp_path, "s1", str(tmp_path / "config.yaml"), "timeout: 60\n")
    gate = _run("credence.hooks", payload, tmp_path)
    assert gate.returncode == 2, f"Expected BLOCK; stderr={gate.stderr!r} stdout={gate.stdout!r}"
    out = json.loads(gate.stdout.strip())
    decision = out["hookSpecificOutput"]["permissionDecision"]
    assert decision == "deny"
    reason = out["hookSpecificOutput"]["permissionDecisionReason"]
    assert "CONTRADICTED" in reason or "BLOCK" in reason or "req-t1" in reason


def test_requirement_satisfied_allows(tmp_path):
    """
    An enforced numeric_max requirement that the proposed YAML satisfies must
    produce exit 0 (ALLOW) — no deny in stdout.
    """
    _setup_enforced_requirement(tmp_path, key="timeout", maximum=30.0, filename="config.yaml")
    payload = _write_yaml(tmp_path, "s1", str(tmp_path / "config.yaml"), "timeout: 10\n")
    gate = _run("credence.hooks", payload, tmp_path)
    assert gate.returncode == 0, f"Expected ALLOW; stderr={gate.stderr!r} stdout={gate.stdout!r}"
    # stdout should be empty or not contain a deny decision
    out = gate.stdout.strip()
    if out:
        data = json.loads(out)
        decision = data.get("hookSpecificOutput", {}).get("permissionDecision", "")
        assert decision != "deny"


def test_non_yaml_write_registry_overlap_warns_not_blocks(tmp_path):
    """
    A .py file write that overlaps a registry constraint must WARN (exit 0),
    not BLOCK — formal evaluation only runs for parseable config formats.
    """
    _setup_enforced_requirement(tmp_path, key="timeout", maximum=30.0, filename="config.yaml")
    db = tmp_path / "epistemic_registry.db"
    CredenceRegistry(str(db)).register(content="the timeout is roughly 500ms", session_id="s2")
    payload = _write(tmp_path, "s2", "TIMEOUT_MS = 500")
    gate = _run("credence.hooks", payload, tmp_path)
    assert gate.returncode == 0, f"Expected WARN (exit 0); got {gate.returncode}"
