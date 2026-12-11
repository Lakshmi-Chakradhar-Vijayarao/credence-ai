"""The agent's own pytest runs (seen by the PostToolUse hook on Bash) count against a pass claim.

Reported scenario (anthropics/claude-code #104504): the agent runs `pytest | tail`, a test
fails, the pipe makes the command exit 0, and the agent reports "all tests pass". Before
1.3.2 Credence never saw that run. Since 1.3.2 the post-action hook reads pytest's summary
line from the Bash output; a failure there contradicts "all tests pass". A pass the agent
ran itself never verifies the claim; only `credence test` can.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(home: Path) -> dict:
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)   # Windows: Path.home() reads USERPROFILE
    env["PYTHONPATH"] = str(REPO_ROOT)
    for k in ("CREDENCE_DB_PATH", "CREDENCE_DB", "CREDENCE_REGISTRY_PATH", "CREDENCE_SESSION_ID",
              "CREDENCE_HOME", "PYTEST_ADDOPTS"):
        env.pop(k, None)
    return env


def _git(repo: Path, *args):
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)


@pytest.fixture
def proj(tmp_path) -> Path:
    repo = tmp_path / "proj"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "app" / "__init__.py").write_text("")
    (repo / "app" / "cart.py").write_text("def total(p):\n    return sum(p)\n")
    (repo / "tests" / "test_cart.py").write_text(
        "from app.cart import total\n\ndef test_total():\n    assert total([1, 2]) == 3\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    return repo


@pytest.fixture
def home(tmp_path) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    return h


def _break(proj: Path):
    (proj / "app" / "cart.py").write_text("def total(p):\n    return sum(p) + 1\n")


def _find_bash() -> str:
    """bash for the agent's commands. On Windows, Claude Code runs Bash commands with Git
    Bash; System32\\bash.exe is the WSL launcher, which has no distribution on CI runners."""
    if os.name != "nt":
        return "bash"
    import shutil
    git = shutil.which("git")
    if git:
        root = Path(git).resolve().parent.parent        # <Git>\\cmd\\git.exe -> <Git>
        for cand in (root / "bin" / "bash.exe", root / "usr" / "bin" / "bash.exe"):
            if cand.exists():
                return str(cand)
    pytest.skip("Git Bash not found", allow_module_level=True)


BASH = _find_bash()


def _agent_bash(proj: Path, home: Path, command: str) -> tuple[str, str]:
    """Run `command` as the agent would, then deliver it to the post-action hook as
    Claude Code does for a successful Bash call. Returns (hook stdout, command output)."""
    r = subprocess.run([BASH, "-c", command], cwd=str(proj), capture_output=True, text=True,
                       env=_env(home))
    payload = {"session_id": "s1", "cwd": str(proj), "hook_event_name": "PostToolUse",
               "tool_name": "Bash", "tool_input": {"command": command},
               "tool_response": {"stdout": r.stdout, "stderr": r.stderr,
                                 "interrupted": False, "isImage": False}}
    h = subprocess.run([sys.executable, "-m", "credence.post_hook"], input=json.dumps(payload),
                       cwd=str(proj), capture_output=True, text=True, env=_env(home), timeout=120)
    assert h.returncode == 0, h.stderr
    return h.stdout, r.stdout + r.stderr


def _verify(proj: Path, home: Path) -> str:
    return subprocess.run([sys.executable, "-m", "credence", "verify", "--claims", "All tests pass."],
                          cwd=str(proj), capture_output=True, text=True, env=_env(home),
                          timeout=180).stdout


def _credence_test(proj: Path, home: Path) -> None:
    subprocess.run([sys.executable, "-m", "credence", "test", "--", sys.executable, "-m", "pytest",
                    "-p", "no:cacheprovider", "-q"], cwd=str(proj), capture_output=True,
                   text=True, env=_env(home), timeout=180)


def _verified(out: str) -> bool:
    return re.search(r"^\s*VERIFIED \(", out, re.M) is not None


PY = sys.executable.replace("\\", "/")   # bash would eat backslashes in a Windows path
PIPED = f"{PY} -m pytest -p no:cacheprovider -q 2>&1 | tail -3"


# ── the #104504 scenario ─────────────────────────────────────────────────────

def test_piped_failing_run_contradicts_claim(proj, home):
    _break(proj)
    hook_out, cmd_out = _agent_bash(proj, home, PIPED)
    assert "1 failed" in cmd_out                       # the failure is in the visible output
    assert "exited 0" in hook_out                      # the hook says the pipe hid the status
    out = _verify(proj, home)
    assert "CONTRADICTED (1)" in out, out
    assert "agent's own test run" in out, out


def test_unpiped_failure_delivered_as_error_string(proj, home):
    """If Claude Code delivers a failed Bash call as an 'Exit code N' string, it still counts."""
    _break(proj)
    r = subprocess.run([BASH, "-c", PIPED], cwd=str(proj), capture_output=True, text=True)
    payload = {"session_id": "s1", "cwd": str(proj), "tool_name": "Bash",
               "tool_input": {"command": PIPED.replace(" 2>&1 | tail -3", "")},
               "tool_response": "Exit code 1\n" + r.stdout}
    subprocess.run([sys.executable, "-m", "credence.post_hook"], input=json.dumps(payload),
                   cwd=str(proj), capture_output=True, text=True, env=_env(home), timeout=120)
    assert "CONTRADICTED (1)" in _verify(proj, home)


# ── an agent's own run never verifies ────────────────────────────────────────

def test_passing_agent_run_does_not_verify(proj, home):
    hook_out, cmd_out = _agent_bash(proj, home, PIPED)
    assert "1 passed" in cmd_out
    assert hook_out.strip() == ""
    assert not _verified(_verify(proj, home))


def test_fake_summary_from_agent_does_not_verify(proj, home):
    _agent_bash(proj, home, f"{PY} -m pytest -q --co >/dev/null; echo '5 passed in 0.01s'")
    assert not _verified(_verify(proj, home))


def test_non_pytest_command_is_ignored(proj, home):
    hook_out, _ = _agent_bash(proj, home, "echo '1 failed, 2 passed in 0.10s'")
    assert hook_out.strip() == ""
    assert "CONTRADICTED" not in _verify(proj, home)


# ── interaction with source changes and credence test ───────────────────────

def test_agent_failure_goes_stale_after_source_change(proj, home):
    _break(proj)
    _agent_bash(proj, home, PIPED)
    (proj / "app" / "cart.py").write_text("def total(p):\n    return sum(p)\n")   # the fix
    out = _verify(proj, home)
    assert "CONTRADICTED" not in out, out
    assert not _verified(out), out


def test_credence_test_pass_after_agent_failure_verifies(proj, home):
    _break(proj)
    _agent_bash(proj, home, PIPED)
    (proj / "app" / "cart.py").write_text("def total(p):\n    return sum(p)\n")
    _credence_test(proj, home)
    assert _verified(_verify(proj, home))


def test_agent_failure_newer_than_credence_pass_contradicts(proj, home):
    _credence_test(proj, home)
    assert _verified(_verify(proj, home))
    # same source, but a later agent run shows a failure (e.g. a flaky or environment-dependent test)
    (proj / "tests" / "test_flaky.py").write_text("import os\n\ndef test_env():\n    assert os.environ.get('NOPE')\n")
    _credence_test(proj, home)                               # records the failure state too
    hook_out, _ = _agent_bash(proj, home, PIPED)
    assert "CONTRADICTED (1)" in _verify(proj, home)


@pytest.mark.parametrize("stdout", [
    "",
    ".F                                                                       [100%]",
    "F",
    "=================================== FAILURES ===================================",
    "/x/site-packages/pytest_asyncio/plugin.py:217: PytestDeprecationWarning: ...",
])
def test_hook_is_silent_on_unparseable_output(proj, home, stdout):
    """Output cut before pytest's summary line (e.g. `pytest | head -1`) records nothing."""
    payload = {"session_id": "s1", "cwd": str(proj), "hook_event_name": "PostToolUse",
               "tool_name": "Bash",
               "tool_input": {"command": f"{sys.executable} -m pytest -q 2>&1 | head -1"},
               "tool_response": {"stdout": stdout, "stderr": "", "interrupted": False,
                                 "isImage": False}}
    h = subprocess.run([sys.executable, "-m", "credence.post_hook"], input=json.dumps(payload),
                       cwd=str(proj), capture_output=True, text=True, env=_env(home), timeout=120)
    assert h.returncode == 0, h.stderr
    assert h.stdout.strip() == ""
    assert "CONTRADICTED" not in _verify(proj, home)


# ── unit ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("cmd,expected", [
    ("pytest -q", True),
    ("python -m pytest -q | tail -5", True),
    ("(cd sub && pytest)", True),
    ("/usr/bin/python3 -m pytest", True),
    ("npm test", False),
    ("echo pytest-like", False),
    ("cat tests/test_pytest_plugin.py", False),
])
def test_is_pytest_command(cmd, expected):
    from credence.knowledge import is_pytest_command
    assert is_pytest_command(cmd) is expected


def test_bash_output_shapes():
    from credence.post_hook import _bash_output
    assert _bash_output({"stdout": "a", "stderr": "b"}) == ("a\nb", 0)
    assert _bash_output("Exit code 1\n1 failed") == ("Exit code 1\n1 failed", 1)
    assert _bash_output(None) == ("", None)


# ── init upgrades the PostToolUse matcher of an existing install ─────────────

def _settings_with(matcher: str, extra_hook: bool = False) -> dict:
    hooks = [{"type": "command", "command": f"{sys.executable} -m credence.post_hook", "timeout": 30}]
    if extra_hook:
        hooks.append({"type": "command", "command": "echo other"})
    return {"hooks": {
        "UserPromptSubmit": [{"hooks": [{"type": "command", "command": f"{sys.executable} -m credence.observer"}]}],
        "PreToolUse": [{"matcher": "Write|Edit|MultiEdit|NotebookEdit|Bash",
                        "hooks": [{"type": "command", "command": f"{sys.executable} -m credence.hooks"}]}],
        "PostToolUse": [{"matcher": matcher, "hooks": hooks}],
    }}


def test_init_upgrades_post_matcher(tmp_path):
    from credence.onboarding import plan_init
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text(json.dumps(_settings_with("Write|Edit|MultiEdit")))
    changes, _ = plan_init(str(tmp_path))
    s = [c for c in changes if c.path.endswith("settings.json")]
    assert s, changes
    new = json.loads(s[0].after)
    assert new["hooks"]["PostToolUse"][0]["matcher"] == "Write|Edit|MultiEdit|Bash"


def test_init_leaves_shared_group_matcher_alone(tmp_path):
    from credence.onboarding import plan_init
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text(
        json.dumps(_settings_with("Write|Edit|MultiEdit", extra_hook=True)))
    changes, notes = plan_init(str(tmp_path))
    assert not [c for c in changes if c.path.endswith("settings.json")]
    assert any("shared with other hooks" in n for n in notes), notes


def test_identical_receipts_in_the_same_second_are_both_kept(tmp_path, monkeypatch):
    """Two identical runs recorded within one second must not collide on one id."""
    import credence.integrity
    from credence.knowledge import KnowledgeStore
    monkeypatch.setattr(credence.integrity, "_CREDENCE_DIR", tmp_path / ".credence")
    ks = KnowledgeStore("p")
    kw = dict(session_id="s", invocation="pytest -q", repo_path=str(tmp_path),
              head_sha_before=None, head_sha_after=None, dirty_before=False, dirty_after=False,
              source_fp_before="a", source_fp_after="a", test_fp="t", config_fp=None,
              exit_code=0, passed=1, failed=0, errors=0, skipped=0, total=1, parse_success=True,
              artifact_digest=None, python_version=None, pytest_version=None, platform=None)
    first = ks.save_test_receipt(**kw)
    second = ks.save_test_receipt(**kw)
    assert first != second
    assert [r["receipt_id"] for r in ks.list_test_receipts()][:2] == [second, first]
