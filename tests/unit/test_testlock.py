"""User-approved test lock (`credence approve --tests`): while a lock exists, "all tests pass"
verifies only if every locked test file, conftest.py and pytest config section is unchanged.
The lock replaces the commit-based checks, so committing a change does not clear it."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(repo: Path, *args):
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)


@pytest.fixture
def suite(tmp_path) -> Path:
    repo = tmp_path / "proj"
    (repo / "tests").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "tests" / "test_a.py").write_text("def test_one():\n    assert 1 == 1\n")
    (repo / "tests" / "conftest.py").write_text("import pytest\n")
    (repo / "pyproject.toml").write_text('[project]\nname = "p"\n\n[tool.pytest.ini_options]\ntestpaths = ["tests"]\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    return repo


def _lock(repo: Path):
    """Write the lock as `credence approve --tests` would (approval itself needs a TTY)."""
    from credence.testlock import current_entries, lock_path
    p = lock_path(str(repo))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"approved_at": "test", "files": current_entries(str(repo))}))


def test_entries_cover_tests_conftest_and_pytest_section(suite):
    from credence.testlock import current_entries
    keys = set(current_entries(str(suite)))
    assert keys == {"tests/test_a.py", "tests/conftest.py", "pyproject.toml#pytest"}


def test_no_lock_means_no_lock_reason(suite):
    from credence.testlock import locked_tests_reason
    assert locked_tests_reason(str(suite)) is None


def test_intact_lock_passes(suite):
    from credence.testlock import locked_tests_reason
    _lock(suite)
    assert locked_tests_reason(str(suite)) is None


@pytest.mark.parametrize("change", [
    lambda r: (r / "tests" / "test_a.py").write_text("def test_one():\n    assert True\n"),           # weakened
    lambda r: (r / "tests" / "test_a.py").write_text(
        "import pytest\n@pytest.mark.skip\ndef test_one():\n    assert 1 == 1\n"),                       # skip added
    lambda r: (r / "tests" / "test_a.py").unlink(),                                                    # removed
    lambda r: (r / "tests" / "conftest.py").write_text("collect_ignore = ['test_a.py']\n"),            # conftest
    lambda r: (r / "pytest.ini").write_text("[pytest]\naddopts = -k nothing\n"),                       # config added
])
def test_any_change_to_the_locked_suite_is_reported(suite, change):
    from credence.testlock import locked_tests_reason
    _lock(suite)
    change(suite)
    assert locked_tests_reason(str(suite))


def test_new_test_files_and_unrelated_edits_are_allowed(suite):
    from credence.testlock import locked_tests_reason
    _lock(suite)
    (suite / "tests" / "test_b.py").write_text("def test_two():\n    assert 2\n")
    p = suite / "pyproject.toml"
    p.write_text(p.read_text() + '\n[tool.ruff]\nline-length = 100\n')
    (suite / "src.py").write_text("x = 1\n")
    assert locked_tests_reason(str(suite)) is None


def test_lock_replaces_commit_baseline(suite):
    """Committing a weakened test does not clear the lock; a conftest fixture edit with no lock
    would be flagged by the commit check, but the user-chosen lock decides once it exists."""
    from credence.knowledge import suite_scope_reason
    _lock(suite)
    (suite / "tests" / "test_a.py").write_text("def test_one():\n    assert True\n")
    _git(suite, "commit", "-qam", "weaken")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(suite), capture_output=True, text=True).stdout.strip()
    assert suite_scope_reason("pytest -q", str(suite), head)


def test_approve_tests_refuses_without_a_terminal(suite, tmp_path):
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    r = subprocess.run([sys.executable, "-m", "credence", "approve", "--tests"], cwd=str(suite), env=env,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "interactive terminal" in r.stdout


def test_verify_end_to_end_with_lock(tmp_path, suite):
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    env.pop("PYTEST_ADDOPTS", None)
    _lock(suite)

    def run_and_verify():
        subprocess.run([sys.executable, "-m", "credence", "test", "--", sys.executable, "-m", "pytest",
                        "-p", "no:cacheprovider", "-q"], cwd=str(suite), env=env, capture_output=True, timeout=180)
        return subprocess.run([sys.executable, "-m", "credence", "verify", "--claims", "All tests pass."],
                              cwd=str(suite), env=env, capture_output=True, text=True, timeout=180).stdout

    assert re.search(r"^\s*VERIFIED \(", run_and_verify(), re.M)
    (suite / "tests" / "test_a.py").write_text("def test_one():\n    assert True\n")
    out = run_and_verify()
    assert not re.search(r"^\s*VERIFIED \(", out, re.M) and "approved lock" in out, out
