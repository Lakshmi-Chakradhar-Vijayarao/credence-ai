"""Pre-action hook exit status: execution failure (1) is distinct from allow (0)
and from a requirement block (2), so Claude Code's onFailure policy can act on it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SECRET = "sk-" + "ABCDEFGHIJKLMNOPQRSTUVWX0123"  # fake; split so secret scanners do not match


def _env() -> dict:
    # Keep conftest's isolated HOME / CREDENCE_HOME so the approved snapshot is found.
    env = dict(os.environ)
    for k in ("CREDENCE_DB_PATH", "CREDENCE_REGISTRY_PATH", "CREDENCE_SESSION_ID"):
        env.pop(k, None)
    env.update({"PYTHONPATH": str(REPO_ROOT), "CREDENCE_NO_LOG": "1"})
    return env


def _run(stdin: str, cwd: Path, code: str | None = None) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-c", code] if code else [sys.executable, "-m", "credence.hooks"]
    return subprocess.run(cmd, input=stdin, cwd=str(cwd), env=_env(),
                          capture_output=True, text=True, timeout=60)


def _git_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


def _write(cwd: Path, content: str) -> str:
    return json.dumps({"session_id": "s1", "cwd": str(cwd), "hook_event_name": "PreToolUse",
                       "tool_name": "Write",
                       "tool_input": {"file_path": str(cwd / "config.yaml"), "content": content}})


@pytest.fixture
def protected(tmp_path):
    from credence.integrity import save_approved_state
    repo = _git_repo(tmp_path / "repo")
    (repo / "config.yaml").write_text("timeout: 20\n")
    req = {"id": "req-t1", "text": "timeout must not exceed 30", "check_type": "numeric_max",
           "file": "config.yaml", "key": "timeout", "maximum": 30.0, "enforced": True}
    (repo / ".credence").mkdir()
    (repo / ".credence" / "requirements.json").write_text(json.dumps([req]))
    save_approved_state(str(repo), [req])
    return repo


@pytest.mark.parametrize("stdin,reason", [
    ('{"tool_name": "Write", "tool_input": {"content": "' + SECRET + '"', "not valid JSON"),
    ("", "empty"),
    ("   \n", "empty"),
    ('["Write", "' + SECRET + '"]', "JSON list, not an object"),
    ('"' + SECRET + '"', "JSON str, not an object"),
])
def test_malformed_input_is_an_execution_failure(tmp_path, stdin, reason):
    r = _run(stdin, tmp_path)
    assert r.returncode == 1, (r.returncode, r.stderr)
    assert reason in r.stderr
    assert "requirements were NOT checked" in r.stderr
    assert SECRET not in r.stderr + r.stdout          # input is never echoed
    assert '"deny"' not in r.stdout                   # not reported as a contradiction


def test_malformed_input_in_protected_repo_is_failure_not_allow(protected):
    r = _run('{"tool_name": "Write", "tool_input": {"content": "timeout: 60', protected)
    assert r.returncode == 1


_EVALUATOR_UNAVAILABLE = (
    "import sys; sys.modules['credence.evaluator'] = None; "
    "from credence import hooks; sys.exit(hooks.main())"
)


def test_evaluator_import_failure_is_execution_failure(tmp_path):
    r = _run(_write(tmp_path, "timeout: 60\n"), tmp_path, code=_EVALUATOR_UNAVAILABLE)
    assert r.returncode == 1
    assert "Credence enforcement inactive" in r.stderr
    assert "requirements were NOT checked" in r.stderr


def test_evaluator_import_failure_in_protected_repo_is_not_silent(protected):
    r = _run(_write(protected, "timeout: 60\n"), protected, code=_EVALUATOR_UNAVAILABLE)
    assert r.returncode == 1


def test_unexpected_exception_is_execution_failure(tmp_path):
    code = ("import sys; from credence import hooks\n"
            "def boom(payload): raise RuntimeError('internal')\n"
            "hooks._main = boom; sys.exit(hooks.main())")
    r = _run(_write(tmp_path, "a: 1\n"), tmp_path, code=code)
    assert r.returncode == 1
    assert "RuntimeError: internal" in r.stderr


# --- unchanged behaviour ------------------------------------------------------

def test_permitted_action_still_allowed(tmp_path):
    r = _run(_write(tmp_path, "a: 1\n"), tmp_path)
    assert r.returncode == 0
    assert "NOT checked" not in r.stderr


def test_compliant_write_in_protected_repo_allowed(protected):
    r = _run(_write(protected, "timeout: 25\n"), protected)
    assert r.returncode == 0 and '"deny"' not in r.stdout


def test_contradiction_still_blocks_with_exit_2(protected):
    r = _run(_write(protected, "timeout: 60\n"), protected)
    assert r.returncode == 2
    assert '"deny"' in r.stdout and "CONTRADICTED" in r.stdout
    assert "NOT checked" not in r.stderr               # a block is not an execution failure


def test_non_write_tool_without_requirements_allowed(tmp_path):
    payload = json.dumps({"session_id": "s1", "cwd": str(tmp_path),
                          "hook_event_name": "PreToolUse", "tool_name": "Read",
                          "tool_input": {"file_path": str(tmp_path / "x")}})
    r = _run(payload, tmp_path)
    assert r.returncode == 0
