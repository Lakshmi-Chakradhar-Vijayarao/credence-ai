"""The PreToolUse hook blocks agent writes to Credence's own state and to the Claude Code settings
that register its hooks; reads and unrelated writes pass. Pattern check, not a sandbox."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

from credence.selfguard import check_tool_call  # noqa: E402

BLOCKED = [
    "echo x > .credence/requirements.json",
    "echo x >> ~/.credence/events.jsonl",
    "sed -i 's/a/b/' .claude/settings.json",
    "sed -i.bak 's/a/b/' .claude/settings.local.json",
    "rm -rf .credence",
    "cp evil.json ~/.claude/settings.json",
    "mv .credence/requirements.json /tmp/x",
    "tee -a .credence/x < in",
    "FOO=1 sudo rm .credence/a",
    "echo hi > /dev/null && rm .claude/settings.local.json",
    "truncate -s 0 $HOME/.credence/events.jsonl",
    "rm -rf .claude",
    "rm -rf ~",
    "rm -rf .",
    "git clean -fdx",
]
ALLOWED = [
    "cat .credence/requirements.json",
    "cat .credence/requirements.json > out.txt",
    "cp .credence/requirements.json backup.json",
    "grep -c '>' .credence/requirements.json",
    'git commit -m "update .credence > notes"',
    "cat <<EOF > notes.md\nwrite to .credence/requirements.json\nEOF",
    "pytest -q 2>&1 | tail -5",
    "ls ~/.credence",
    "python3 -m credence remember numeric_max --file a.yaml --key t --value 3",
    "echo ok > build/settings.json",
    "rm -rf build dist",
    "rm -rf ~/.claude/projects/old",
    "git clean -fd",
]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    home = tmp_path / "home"; home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("CREDENCE_HOME", raising=False)
    monkeypatch.delenv("CREDENCE_ALLOW_STATE_WRITES", raising=False)
    r = tmp_path / "proj"; r.mkdir()
    return r


@pytest.mark.parametrize("cmd", BLOCKED)
def test_bash_writes_to_protected_paths_are_blocked(repo, cmd):
    assert check_tool_call("Bash", {"command": cmd}, str(repo), str(repo)), cmd


@pytest.mark.parametrize("cmd", ALLOWED)
def test_reads_and_unrelated_writes_pass(repo, cmd):
    assert check_tool_call("Bash", {"command": cmd}, str(repo), str(repo)) is None, cmd


def test_file_tools_on_protected_paths_are_blocked(repo):
    home = Path(os.environ["HOME"])
    assert check_tool_call("Write", {"file_path": str(repo / ".credence" / "r.json")}, str(repo), str(repo))
    assert check_tool_call("Edit", {"file_path": str(home / ".claude" / "settings.json")}, str(repo), str(repo))
    assert check_tool_call("Edit", {"file_path": str(repo / ".claude" / "settings.local.json")}, str(repo), str(repo))
    assert check_tool_call("Write", {"file_path": str(home / ".credence" / "x")}, str(repo), str(repo))
    assert check_tool_call("Write", {"file_path": str(repo / "src" / "a.py")}, str(repo), str(repo)) is None
    assert check_tool_call("Write", {"file_path": str(home / ".claude" / "projects" / "m.md")}, str(repo), str(repo)) is None


def test_credence_home_override_is_protected(repo, tmp_path, monkeypatch):
    ch = tmp_path / "ch"
    monkeypatch.setenv("CREDENCE_HOME", str(ch))
    assert check_tool_call("Bash", {"command": f"rm -r {ch}/projects"}, str(repo), str(repo))


def test_user_opt_out(repo, monkeypatch):
    monkeypatch.setenv("CREDENCE_ALLOW_STATE_WRITES", "1")
    assert check_tool_call("Bash", {"command": "rm -rf .credence"}, str(repo), str(repo)) is None


def test_hook_blocks_end_to_end(repo, tmp_path):
    payload = {"tool_name": "Bash", "tool_input": {"command": "echo x > .credence/requirements.json"},
               "cwd": str(repo), "session_id": "t"}
    env = dict(os.environ, HOME=os.environ["HOME"], PYTHONPATH=str(REPO_ROOT))
    env.pop("CREDENCE_ALLOW_STATE_WRITES", None)
    r = subprocess.run([sys.executable, "-m", "credence.hooks"], input=json.dumps(payload),
                       capture_output=True, text=True, env=env, cwd=str(repo), timeout=60)
    assert r.returncode == 2, r.stderr
    assert json.loads(r.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_windows_paths_split_without_mangling(monkeypatch):
    """On Windows, backslashes are path separators; POSIX splitting would eat them (CI, 17 Dec)."""
    import credence.selfguard as sg
    monkeypatch.setattr(sg.os, "name", "nt")
    assert sg._split(r'rm -r C:\Users\me\.credence\projects') == ["rm", "-r", r"C:\Users\me\.credence\projects"]
    assert sg._split(r'rm "C:\Program Files\x"') == ["rm", r"C:\Program Files\x"]
