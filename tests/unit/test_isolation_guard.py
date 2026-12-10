"""The test sandbox must make it impossible to open the live registry."""

import os
import subprocess
import sys

import pytest

from credence.registry import CredenceRegistry

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_sandbox_env_is_set():
    root = os.environ["CREDENCE_TEST_ROOT"]
    assert os.environ["CREDENCE_DB"].startswith(root)
    assert os.environ["HOME"] == root


def test_live_registry_path_refused():
    with pytest.raises(RuntimeError, match="test isolation"):
        CredenceRegistry(os.path.join(_REPO, "epistemic_registry.db"))


def test_default_relative_path_refused_from_repo_cwd(monkeypatch):
    monkeypatch.chdir(_REPO)
    with pytest.raises(RuntimeError, match="test isolation"):
        CredenceRegistry()  # default "epistemic_registry.db" relative to cwd


def test_subprocess_inherits_guard():
    code = ("from credence.registry import CredenceRegistry\n"
            "try:\n CredenceRegistry('epistemic_registry.db')\n print('OPENED')\n"
            "except RuntimeError as e:\n print('REFUSED')\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=_REPO,
                         capture_output=True, text=True, timeout=60).stdout
    assert "REFUSED" in out


def test_memory_and_tmp_allowed(tmp_path):
    CredenceRegistry(":memory:").close()
    CredenceRegistry(str(tmp_path / "x.db")).close()
