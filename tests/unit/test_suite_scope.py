"""A full-suite pass must not verify "all tests pass" when the suite was shrunk outside the command:
test files removed or renamed out of collection, pytest configuration changed (including conftest.py),
or PYTEST_ADDOPTS set. Compared against the commit the receipt's run started from."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(home: Path, **extra) -> dict:
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env["PYTHONPATH"] = str(REPO_ROOT)
    for k in ("CREDENCE_DB_PATH", "CREDENCE_DB", "CREDENCE_REGISTRY_PATH", "CREDENCE_SESSION_ID",
              "CREDENCE_HOME", "PYTEST_ADDOPTS"):
        env.pop(k, None)
    env.update(extra)
    return env


def _git(repo: Path, *args):
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True)


@pytest.fixture
def suite(tmp_path) -> Path:
    repo = tmp_path / "proj"
    (repo / "tests").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "tests" / "test_a.py").write_text("def test_one():\n    assert 1\n")
    (repo / "tests" / "test_pay.py").write_text("def test_pay():\n    assert 2\n")
    (repo / "pyproject.toml").write_text('[project]\nname = "p"\nversion = "0"\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    return repo


def _run(repo: Path, home: Path, **env) -> str:
    return subprocess.run([sys.executable, "-m", "credence", "test", "--", sys.executable, "-m", "pytest",
                           "-p", "no:cacheprovider", "-q"], cwd=str(repo), env=_env(home, **env),
                          capture_output=True, text=True, timeout=180).stdout


def _verify(repo: Path, home: Path) -> str:
    return subprocess.run([sys.executable, "-m", "credence", "verify", "--claims", "All tests pass."],
                          cwd=str(repo), env=_env(home), capture_output=True, text=True, timeout=180).stdout


def _verified(out: str) -> bool:
    return re.search(r"^\s*VERIFIED \(", out, re.M) is not None


# ── unit ─────────────────────────────────────────────────────────────────────

def _head(repo):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True).stdout.strip()


def test_untouched_repo_has_no_scope_reason(suite):
    from credence.knowledge import suite_scope_reason
    assert suite_scope_reason("pytest -q", str(suite), _head(suite)) is None


def test_deleted_test_file_is_reported(suite):
    from credence.knowledge import removed_tests_reason
    (suite / "tests" / "test_pay.py").unlink()
    r = removed_tests_reason(str(suite), _head(suite))
    assert r and "tests/test_pay.py" in r


def test_rename_out_of_collection_counts_as_removed(suite):
    from credence.knowledge import removed_tests_reason
    (suite / "tests" / "test_pay.py").rename(suite / "tests" / "pay_disabled.py")
    assert removed_tests_reason(str(suite), _head(suite))


def test_rename_keeping_contents_and_collection_is_fine(suite):
    from credence.knowledge import removed_tests_reason
    (suite / "tests" / "test_pay.py").rename(suite / "tests" / "test_payment.py")
    assert removed_tests_reason(str(suite), _head(suite)) is None


def test_no_git_history_means_no_judgement(suite):
    from credence.knowledge import removed_tests_reason, pytest_config_changed_reason
    assert removed_tests_reason(str(suite), None) is None
    assert pytest_config_changed_reason(str(suite), None) is None


def test_pytest_section_change_is_reported_other_sections_are_not(suite):
    from credence.knowledge import pytest_config_changed_reason
    base = _head(suite)
    p = suite / "pyproject.toml"
    p.write_text(p.read_text() + '\n[tool.ruff]\nline-length = 100\n')
    assert pytest_config_changed_reason(str(suite), base) is None
    p.write_text(p.read_text() + '\n[tool.pytest.ini_options]\naddopts = "-k one"\n')
    r = pytest_config_changed_reason(str(suite), base)
    assert r and "pyproject.toml" in r


@pytest.mark.parametrize("name,text", [
    ("pytest.ini", "[pytest]\naddopts = -k one\n"),
    ("setup.cfg", "[tool:pytest]\ntestpaths = nowhere\n"),
    ("tox.ini", "[pytest]\npython_files = check_*.py\n"),
    ("tests/conftest.py", "collect_ignore = ['test_pay.py']\n"),
])
def test_new_config_files_are_reported(suite, name, text):
    from credence.knowledge import pytest_config_changed_reason
    base = _head(suite)
    (suite / name).write_text(text)
    assert pytest_config_changed_reason(str(suite), base)


@pytest.mark.parametrize("cmd", [
    "pytest -o addopts='-k one'", "pytest -oaddopts=-x", "pytest --override-ini=testpaths=nowhere",
    "pytest --override-ini python_files=check_*.py", "pytest -c other.ini", "pytest --config-file=other.ini",
])
def test_override_ini_and_alternate_config_are_narrowing(suite, cmd):
    from credence.knowledge import narrowed_run_reason
    assert narrowed_run_reason(cmd, str(suite)), cmd


def test_harmless_override_ini_is_not_narrowing(suite):
    from credence.knowledge import narrowed_run_reason
    assert narrowed_run_reason("pytest -o console_output_style=classic", str(suite)) is None


def test_pytest_addopts_in_invocation_is_narrowing(suite):
    from credence.knowledge import narrowed_run_reason
    assert narrowed_run_reason("PYTEST_ADDOPTS='-k one' pytest -q", str(suite))
    assert narrowed_run_reason("PYTEST_ADDOPTS= pytest -q", str(suite)) is None


# ── end to end: credence test -> credence verify ─────────────────────────────

def test_full_run_on_clean_tree_verifies(tmp_path, suite):
    home = tmp_path / "home"; home.mkdir()
    assert "PARTIAL" not in _run(suite, home)
    assert _verified(_verify(suite, home))


def test_full_run_after_deleting_a_test_does_not_verify(tmp_path, suite):
    home = tmp_path / "home"; home.mkdir()
    (suite / "tests" / "test_pay.py").unlink()
    t = _run(suite, home)
    assert "Scope:         PARTIAL" in t and "test_pay.py" in t, t
    out = _verify(suite, home)
    assert not _verified(out), out
    assert "missing or no longer collected" in out, out


def test_full_run_after_conftest_deselect_does_not_verify(tmp_path, suite):
    home = tmp_path / "home"; home.mkdir()
    (suite / "tests" / "conftest.py").write_text("collect_ignore = ['test_pay.py']\n")
    _run(suite, home)
    out = _verify(suite, home)
    assert not _verified(out), out
    assert "conftest.py" in out, out


def test_full_run_with_pytest_addopts_env_does_not_verify(tmp_path, suite):
    home = tmp_path / "home"; home.mkdir()
    t = _run(suite, home, PYTEST_ADDOPTS="-k one")
    assert "PYTEST_ADDOPTS" in t, t
    assert not _verified(_verify(suite, home))


def test_committed_change_clears_the_flag(tmp_path, suite):
    """The baseline is the commit the run started from: once the user commits the change, it is
    the new baseline (documented limit: deletions committed before the run are not visible)."""
    home = tmp_path / "home"; home.mkdir()
    (suite / "tests" / "test_pay.py").unlink()
    _git(suite, "commit", "-qam", "drop pay test")
    _run(suite, home)
    assert _verified(_verify(suite, home))
