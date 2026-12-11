"""Narrowed pytest runs (-k, -m, --lf, explicit paths, node ids) must not verify "all tests pass".

Reported scenario (anthropics/claude-code #104504): a run limited to one file or a -k filter
was reported as the full suite. Before 1.3.1, `credence verify --claims "All tests pass."`
returned VERIFIED for such a run.
"""
from __future__ import annotations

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


def _cli(args, cwd: Path, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "credence", *args], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=180)


def _git(repo: Path, *args):
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)


@pytest.fixture
def suite(tmp_path) -> Path:
    """A repo with three tests in two files, all passing."""
    repo = tmp_path / "proj"
    (repo / "tests").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "tests" / "test_a.py").write_text("def test_one():\n    assert 1\n\ndef test_two():\n    assert 2\n")
    (repo / "tests" / "test_b.py").write_text("def test_three():\n    assert 3\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    return repo


# ── unit: narrowed_run_reason ─────────────────────────────────────────────────

PY = "/usr/bin/python3 -m pytest -p no:cacheprovider -q"


@pytest.mark.parametrize("cmd", [
    f"{PY} -k test_one",
    f"{PY} -ktest_one",
    f"{PY} -k=test_one",
    f"{PY} -m slow",
    f"{PY} --lf",
    f"{PY} --last-failed",
    f"{PY} --sw",
    f"{PY} --deselect tests/test_a.py::test_one",
    f"{PY} --ignore tests/test_b.py",
    f"{PY} tests/test_a.py",
    f"{PY} tests/test_a.py::test_one",
    "pytest tests/test_b.py",
])
def test_narrowed_commands_are_detected(suite, cmd):
    from credence.knowledge import narrowed_run_reason
    assert narrowed_run_reason(cmd, str(suite)), cmd


@pytest.mark.parametrize("cmd", [
    PY,
    "pytest",
    "pytest -q -x",
    "pytest --maxfail 3",
    "pytest --tb short -q",
    "pytest -p no:cacheprovider",
    "pytest tests",
    "pytest tests/",
    "pytest .",
    "pytest tests/test_a.py tests/test_b.py",
    f"{PY} -- tests",
])
def test_full_suite_commands_are_not_flagged(suite, cmd):
    from credence.knowledge import narrowed_run_reason
    assert narrowed_run_reason(cmd, str(suite)) is None, cmd


def test_python_dash_m_is_not_read_as_marker_filter(suite):
    """`python -m pytest`: the -m belongs to python, not pytest."""
    from credence.knowledge import narrowed_run_reason
    assert narrowed_run_reason("python -m pytest -q", str(suite)) is None


def test_non_pytest_command_is_not_judged(suite):
    from credence.knowledge import narrowed_run_reason
    assert narrowed_run_reason("make test", str(suite)) is None


# ── end to end: credence test -> credence verify --claims ────────────────────

def _run(suite: Path, home: Path, *pytest_args: str) -> str:
    return _cli(["test", "--", sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
                 *pytest_args], suite, _env(home)).stdout


def _verify(suite: Path, home: Path, claim: str = "All tests pass.") -> str:
    return _cli(["verify", "--claims", claim], suite, _env(home)).stdout


def _verified(out: str) -> bool:
    return re.search(r"^\s*VERIFIED \(", out, re.M) is not None


@pytest.mark.parametrize("args", [("-k", "test_one"), ("tests/test_b.py",), ("tests/test_a.py::test_two",)])
def test_partial_pass_does_not_verify_all_tests_pass(tmp_path, suite, args):
    home = tmp_path / "home"; home.mkdir()
    t = _run(suite, home, *args)
    assert "Scope:         PARTIAL" in t, t
    out = _verify(suite, home)
    assert not _verified(out), out
    assert "partial run" in out.lower() or "UNVERIFIED" in out, out


def test_full_run_still_verifies(tmp_path, suite):
    home = tmp_path / "home"; home.mkdir()
    t = _run(suite, home)
    assert "PARTIAL" not in t, t
    out = _verify(suite, home)
    assert _verified(out), out


def test_full_run_after_partial_run_verifies(tmp_path, suite):
    home = tmp_path / "home"; home.mkdir()
    _run(suite, home, "-k", "test_one")
    assert not _verified(_verify(suite, home))
    _run(suite, home)
    assert _verified(_verify(suite, home))


def test_partial_run_with_failure_still_contradicts(tmp_path, suite):
    home = tmp_path / "home"; home.mkdir()
    (suite / "tests" / "test_b.py").write_text("def test_three():\n    assert 0\n")
    _git(suite, "commit", "-qam", "break")
    _run(suite, home, "tests/test_b.py")
    out = _verify(suite, home)
    assert "CONTRADICTED (1)" in out, out
