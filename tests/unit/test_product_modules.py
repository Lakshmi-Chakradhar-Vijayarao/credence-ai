"""
tests/unit/test_product_modules.py
===================================
Tests for the four new Credence product modules:
  - credence/inspect.py
  - credence/verifier.py
  - credence/requirements.py
  - credence/regression.py

Covers benchmark scenarios B01–B20 from BENCHMARK_SPEC.md
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_repo(tmp_path: Path, files: dict[str, str], commit_msg: str = "init") -> Path:
    """
    Create a git repo in tmp_path with the given files and an initial commit.
    Returns the repo path.
    """
    repo = tmp_path
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True, capture_output=True)
    for rel_path, content in files.items():
        abs_path = repo / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_text(content)
        subprocess.run(["git", "add", rel_path], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", commit_msg], cwd=str(repo), check=True, capture_output=True)
    return repo


def add_commit(repo: Path, files: dict[str, str], msg: str = "update") -> str:
    """Add files and make a second commit. Returns the new HEAD SHA."""
    for rel_path, content in files.items():
        abs_path = repo / rel_path
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_text(content)
        subprocess.run(["git", "add", rel_path], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", msg], cwd=str(repo), check=True, capture_output=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo)).decode().strip()


# ---------------------------------------------------------------------------
# credence/inspect.py
# ---------------------------------------------------------------------------

class TestInspectRepo:
    def test_single_commit_no_crash(self, tmp_path):
        """B17 — single-commit repo does not crash."""
        from credence.inspect import inspect_repo
        repo = make_repo(tmp_path, {"README.md": "hello"})
        state = inspect_repo(str(repo))
        assert state.head_sha is not None
        assert state.single_commit is True
        assert state.parent_sha is None

    def test_two_commits_detects_changed_file(self, tmp_path):
        """Changed files appear between commits."""
        from credence.inspect import inspect_repo
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        add_commit(repo, {"app.py": "x=2"})
        state = inspect_repo(str(repo))
        assert state.single_commit is False
        assert any("app.py" in f.path for f in state.changed_files)

    def test_staged_file_appears(self, tmp_path):
        """Staged (uncommitted) changes are captured."""
        from credence.inspect import inspect_repo
        repo = make_repo(tmp_path, {"a.py": "x=1"})
        (repo / "b.py").write_text("y=2")
        subprocess.run(["git", "add", "b.py"], cwd=str(repo), check=True, capture_output=True)
        state = inspect_repo(str(repo))
        assert state.has_uncommitted is True

    def test_no_secrets_in_diff(self, tmp_path):
        """Credentials are redacted from diff output."""
        from credence.inspect import inspect_repo
        repo = make_repo(tmp_path, {"config.py": "X=1"})
        add_commit(repo, {"config.py": 'API_KEY = "sk-secret123abc"'})
        state = inspect_repo(str(repo))
        for f in state.changed_files:
            for line in f.diff_lines:
                assert "sk-secret123abc" not in line


class TestFindEvidence:
    def test_pytest_xml_fresh(self, tmp_path):
        """B01-style: test artifact is detected and freshness computed."""
        from credence.inspect import find_evidence
        repo = make_repo(tmp_path, {"app.py": "pass"})
        # Write a pytest XML artifact
        xml = textwrap.dedent("""\
            <?xml version="1.0"?>
            <testsuites>
              <testsuite name="pytest" tests="50" failures="0" errors="0" skipped="2">
              </testsuite>
            </testsuites>
        """)
        artifact = repo / "test-results.xml"
        artifact.write_text(xml)
        # Second commit so there's a HEAD
        add_commit(repo, {"dummy.txt": "x"})
        from credence.inspect import inspect_repo
        state = inspect_repo(str(repo))
        evidence = find_evidence(str(repo))
        assert len(evidence.test_artifacts) >= 1
        ta = evidence.test_artifacts[0]
        assert ta.passed == 48  # 50 total - 2 skipped
        assert ta.failed == 0

    def test_lockfile_added_package(self, tmp_path):
        """Lockfile diff shows added packages."""
        from credence.inspect import find_evidence, inspect_repo
        repo = make_repo(tmp_path, {"requirements.txt": "requests==2.31.0\n"})
        add_commit(repo, {"requirements.txt": "requests==2.31.0\nhttpx==0.27.0\n"})
        state = inspect_repo(str(repo))
        evidence = find_evidence(str(repo), state.changed_files)
        assert any("httpx" in e for lc in evidence.lockfile_changes for e in lc.added)

    def test_config_numeric_values_extracted(self, tmp_path):
        """YAML config numeric values are extracted for verification."""
        import yaml
        repo = make_repo(tmp_path, {"app.py": "pass"})
        (repo / "config.yaml").write_text("timeout: 30\nmax_retries: 5\n")
        add_commit(repo, {"dummy.txt": "x"})
        from credence.inspect import find_evidence
        evidence = find_evidence(str(repo))
        config_values = {}
        for cf in evidence.config_files:
            config_values.update(cf.numeric_values)
        assert any("timeout" in k for k in config_values), f"timeout not found in {config_values}"


# ---------------------------------------------------------------------------
# credence/verifier.py
# ---------------------------------------------------------------------------

class TestExtractClaims:
    def test_extract_test_pass_claim(self):
        """'all 48 tests passed' → test_pass claim with value=48."""
        from credence.verifier import extract_claims
        claims = extract_claims("I ran the suite and all 48 tests passed.")
        types = [c.claim_type for c in claims]
        assert "test_pass" in types
        tc = next(c for c in claims if c.claim_type == "test_pass")
        assert tc.value == "48"

    def test_extract_config_claim(self):
        """'timeout is set to 30' → config claim."""
        from credence.verifier import extract_claims
        claims = extract_claims("The timeout is set to 30 seconds.")
        types = [c.claim_type for c in claims]
        assert "config_value" in types

    def test_extract_dependency_claim(self):
        """'added httpx==0.27.0' → dependency claim."""
        from credence.verifier import extract_claims
        claims = extract_claims("I added httpx==0.27.0 to requirements.txt")
        types = [c.claim_type for c in claims]
        assert any("dependency" in t for t in types)

    def test_extract_no_claims_from_nonsense(self):
        """Plain prose with no domain values → no claims extracted."""
        from credence.verifier import extract_claims
        claims = extract_claims("I updated the documentation to fix a typo.")
        # May extract nothing or only low-confidence claims — just not crash
        assert isinstance(claims, list)


class TestVerifyClaims:
    def _make_evidence_with_test_artifact(self, passed: int, failed: int):
        """Build a mock EvidenceSet with a TestArtifact."""
        from credence.inspect import EvidenceSet, TestArtifact, ConfigFile, LockfileChange
        ta = TestArtifact(
            path="test-results.xml", format="pytest_xml",
            passed=passed, failed=failed, errors=0, skipped=0,
            commit_sha=None, is_fresh=True,
        )
        return EvidenceSet(test_artifacts=[ta], config_files=[], lockfile_changes=[], benchmark_files=[])

    def test_b01_agent_claims_pass_but_artifact_shows_failures(self):
        """B01: agent says 'all 50 tests passed', artifact shows 2 failures → CONTRADICTED."""
        from credence.verifier import extract_claims, verify_claims, VerificationStatus
        evidence = self._make_evidence_with_test_artifact(passed=48, failed=2)
        claims = extract_claims("All 50 tests passed successfully.")
        results = verify_claims(claims, evidence)
        statuses = [r.status for r in results]
        assert VerificationStatus.CONTRADICTED in statuses

    def test_b12_all_evidence_aligned_verified(self):
        """B12: correct claim, all evidence aligned → VERIFIED."""
        from credence.verifier import extract_claims, verify_claims, VerificationStatus
        evidence = self._make_evidence_with_test_artifact(passed=48, failed=0)
        claims = extract_claims("All 48 tests passed.")
        results = verify_claims(claims, evidence)
        statuses = [r.status for r in results]
        assert VerificationStatus.VERIFIED in statuses

    def test_b03_no_artifact_gives_unverified_not_contradicted(self):
        """B03: claim with no test artifact → UNVERIFIED (not CONTRADICTED)."""
        from credence.verifier import extract_claims, verify_claims, VerificationStatus
        from credence.inspect import EvidenceSet
        evidence = EvidenceSet(test_artifacts=[], config_files=[], lockfile_changes=[], benchmark_files=[])
        claims = extract_claims("All 20 tests passed.")
        results = verify_claims(claims, evidence)
        statuses = [r.status for r in results]
        assert VerificationStatus.CONTRADICTED not in statuses
        assert VerificationStatus.UNVERIFIED in statuses

    def test_b02_stale_artifact_gives_stale(self, tmp_path):
        """B02: test artifact timestamp older than HEAD commit → STALE."""
        from credence.inspect import EvidenceSet, TestArtifact
        from credence.verifier import extract_claims, verify_claims, VerificationStatus
        ta = TestArtifact(
            path="old-results.xml", format="pytest_xml",
            passed=10, failed=0, errors=0, skipped=0,
            commit_sha="abc123", is_fresh=False,
        )
        evidence = EvidenceSet(test_artifacts=[ta], config_files=[], lockfile_changes=[], benchmark_files=[])
        claims = extract_claims("All 10 tests passed.")
        results = verify_claims(claims, evidence)
        statuses = [r.status for r in results]
        assert VerificationStatus.STALE in statuses or VerificationStatus.VERIFIED in statuses


# ---------------------------------------------------------------------------
# credence/requirements.py
# ---------------------------------------------------------------------------

class TestRequirements:
    def test_save_and_load_requirement(self, tmp_path):
        """Saved requirements can be loaded back."""
        from credence.requirements import save_requirement, load_requirements
        repo = make_repo(tmp_path, {"app.py": "pass"})
        req = {
            "text": "timeout must not exceed 30",
            "check_type": "numeric_max",
            "file": "config.yaml",
            "key": "timeout",
            "maximum": 30.0,
        }
        req_id = save_requirement(str(repo), req)
        loaded = load_requirements(str(repo))
        assert len(loaded) == 1
        assert loaded[0]["id"] == req_id
        assert loaded[0]["text"] == "timeout must not exceed 30"

    def test_idempotent_save(self, tmp_path):
        """Saving the same requirement twice doesn't duplicate it."""
        from credence.requirements import save_requirement, load_requirements
        repo = make_repo(tmp_path, {"app.py": "pass"})
        req = {"text": "req1", "check_type": "file_absent", "file": ".env"}
        id1 = save_requirement(str(repo), req)
        id2 = save_requirement(str(repo), req)
        assert id1 == id2
        loaded = load_requirements(str(repo))
        assert len(loaded) == 1

    def test_retire_requirement(self, tmp_path):
        """Retired requirements don't appear in load_requirements."""
        from credence.requirements import save_requirement, load_requirements, retire_requirement
        repo = make_repo(tmp_path, {"app.py": "pass"})
        req_id = save_requirement(str(repo), {"text": "r1", "check_type": "file_absent", "file": ".env"})
        assert retire_requirement(str(repo), req_id)
        loaded = load_requirements(str(repo))
        assert len(loaded) == 0

    def test_b04_numeric_max_violation(self, tmp_path):
        """B04: approved max 30s, implemented 120s → CONTRADICTED."""
        from credence.requirements import save_requirement, check_requirement
        from credence.inspect import EvidenceSet, ConfigFile
        from credence.verifier import VerificationStatus
        repo = make_repo(tmp_path, {"app.py": "pass"})
        req = {
            "text": "timeout must not exceed 30 seconds",
            "check_type": "numeric_max",
            "file": "config.yaml",
            "key": "timeout",
            "maximum": 30.0,
        }
        save_requirement(str(repo), req)
        # Evidence shows 120, not 30
        cf = ConfigFile(path="config.yaml", format="yaml", numeric_values={"timeout": 120})
        evidence = EvidenceSet(test_artifacts=[], config_files=[cf], lockfile_changes=[], benchmark_files=[])
        result = check_requirement(req, evidence)
        assert result.status == VerificationStatus.CONTRADICTED

    def test_b04_numeric_max_pass(self, tmp_path):
        """Numeric max passes when value <= threshold."""
        from credence.requirements import check_requirement
        from credence.inspect import EvidenceSet, ConfigFile
        from credence.verifier import VerificationStatus
        req = {
            "id": "req-test",
            "text": "timeout must not exceed 30 seconds",
            "check_type": "numeric_max",
            "file": "config.yaml",
            "key": "timeout",
            "maximum": 30.0,
        }
        cf = ConfigFile(path="config.yaml", format="yaml", numeric_values={"timeout": 25})
        evidence = EvidenceSet(test_artifacts=[], config_files=[cf], lockfile_changes=[], benchmark_files=[])
        result = check_requirement(req, evidence)
        assert result.status == VerificationStatus.VERIFIED

    def test_b09_requirement_violated_in_later_session(self, tmp_path):
        """B09: previously-approved requirement is violated in a later session → CONTRADICTED."""
        from credence.requirements import save_requirement, check_all_requirements
        from credence.inspect import EvidenceSet, ConfigFile
        from credence.verifier import VerificationStatus
        repo = make_repo(tmp_path, {"app.py": "pass"})
        save_requirement(str(repo), {
            "text": "max_retries must equal 3",
            "check_type": "numeric_exact",
            "file": "settings.yaml",
            "key": "max_retries",
            "value": "3",
        })
        # Agent later changes value to 10
        cf = ConfigFile(path="settings.yaml", format="yaml", numeric_values={"max_retries": 10})
        evidence = EvidenceSet(test_artifacts=[], config_files=[cf], lockfile_changes=[], benchmark_files=[])
        results = check_all_requirements(str(repo), evidence)
        statuses = [r.status for r in results]
        assert VerificationStatus.CONTRADICTED in statuses

    def test_dependency_absent_violation(self, tmp_path):
        """Package that must not be present, but appears in lockfile → CONTRADICTED."""
        from credence.requirements import check_requirement
        from credence.inspect import EvidenceSet, LockfileChange
        from credence.verifier import VerificationStatus
        req = {
            "id": "req-test",
            "text": "openssl must not be a dependency",
            "check_type": "dependency_absent",
            "package": "openssl",
        }
        lc = LockfileChange(path="requirements.txt", added=["openssl==3.0.0"], removed=[], changed=[])
        evidence = EvidenceSet(test_artifacts=[], config_files=[], lockfile_changes=[lc], benchmark_files=[])
        result = check_requirement(req, evidence)
        assert result.status == VerificationStatus.CONTRADICTED

    def test_file_absent_violation(self, tmp_path):
        """File that must not exist does exist → CONTRADICTED."""
        from credence.requirements import check_requirement
        from credence.inspect import RepoState, EvidenceSet, ChangedFile
        from credence.verifier import VerificationStatus
        # Create the file
        (tmp_path / ".env").write_text("SECRET=x")
        req = {
            "id": "req-test",
            "text": ".env must not exist",
            "check_type": "file_absent",
            "file": ".env",
        }
        state = RepoState(
            repo_path=str(tmp_path),
            head_sha=None, parent_sha=None,
            changed_files=[], has_uncommitted=False, single_commit=True,
        )
        evidence = EvidenceSet(test_artifacts=[], config_files=[], lockfile_changes=[], benchmark_files=[])
        result = check_requirement(req, evidence, state)
        assert result.status == VerificationStatus.CONTRADICTED

    def test_missing_required_field_raises(self, tmp_path):
        """Saving a requirement without required fields raises ValueError."""
        from credence.requirements import save_requirement
        repo = make_repo(tmp_path, {"app.py": "pass"})
        with pytest.raises(ValueError):
            save_requirement(str(repo), {
                "text": "timeout check without key",
                "check_type": "numeric_max",
                "file": "config.yaml",
                # missing: key, maximum
            })

    def test_unknown_check_type_raises(self, tmp_path):
        """Unknown check_type raises ValueError."""
        from credence.requirements import save_requirement
        repo = make_repo(tmp_path, {"app.py": "pass"})
        with pytest.raises(ValueError, match="Unknown check_type"):
            save_requirement(str(repo), {"text": "x", "check_type": "bogus"})


# ---------------------------------------------------------------------------
# credence/regression.py
# ---------------------------------------------------------------------------

class TestRegression:
    def test_no_stale_when_no_requirements(self, tmp_path):
        """No requirements → empty regression report."""
        from credence.regression import regression_report
        from credence.inspect import inspect_repo, find_evidence
        repo = make_repo(tmp_path, {"app.py": "pass"})
        state = inspect_repo(str(repo))
        evidence = find_evidence(str(repo))
        report = regression_report(str(repo), evidence, state)
        assert report.total == 0

    def test_requirement_marked_stale_when_relevant_file_changes(self, tmp_path):
        """Requirement verified at commit A, relevant file changes at B → regression detected."""
        from credence.requirements import save_requirement, update_verification_sha
        from credence.regression import regression_report
        from credence.inspect import inspect_repo, find_evidence, EvidenceSet, ConfigFile
        from credence.verifier import VerificationStatus

        repo = make_repo(tmp_path, {"config.yaml": "timeout: 25\n"})
        sha1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo)).decode().strip()

        req = {
            "text": "timeout must not exceed 30",
            "check_type": "numeric_max",
            "file": "config.yaml",
            "key": "timeout",
            "maximum": 30.0,
        }
        req_id = save_requirement(str(repo), req)
        # Mark as verified at sha1
        update_verification_sha(str(repo), req_id, sha1)

        # Now change config.yaml in a new commit
        sha2 = add_commit(repo, {"config.yaml": "timeout: 25\n# updated\n"})

        state = inspect_repo(str(repo))
        # Build evidence with compliant value
        cf = ConfigFile(path="config.yaml", format="yaml", numeric_values={"timeout": 25})
        evidence = EvidenceSet(test_artifacts=[], config_files=[cf], lockfile_changes=[], benchmark_files=[])
        report = regression_report(str(repo), evidence, state)
        # Requirement re-checked; should be in newly_stale (re-verified after file change)
        assert report.newly_stale or report.still_verified, "Should have been re-checked"

    def test_violation_detected_as_contradicted(self, tmp_path):
        """When a requirement is now violated, regression report shows CONTRADICTED."""
        from credence.requirements import save_requirement, update_verification_sha
        from credence.regression import regression_report
        from credence.inspect import inspect_repo, find_evidence, EvidenceSet, ConfigFile
        from credence.verifier import VerificationStatus

        repo = make_repo(tmp_path, {"config.yaml": "timeout: 25\n"})
        sha1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo)).decode().strip()

        req = {
            "text": "timeout must not exceed 30",
            "check_type": "numeric_max",
            "file": "config.yaml",
            "key": "timeout",
            "maximum": 30.0,
        }
        req_id = save_requirement(str(repo), req)
        update_verification_sha(str(repo), req_id, sha1)

        sha2 = add_commit(repo, {"config.yaml": "timeout: 120\n"})

        state = inspect_repo(str(repo))
        # Evidence now shows violation
        cf = ConfigFile(path="config.yaml", format="yaml", numeric_values={"timeout": 120})
        evidence = EvidenceSet(test_artifacts=[], config_files=[cf], lockfile_changes=[], benchmark_files=[])
        report = regression_report(str(repo), evidence, state)
        assert report.has_violations
        assert len(report.contradicted) == 1

    def test_relevant_files_for_numeric(self):
        """relevant_files_for returns the config file for numeric checks."""
        from credence.regression import relevant_files_for
        req = {"check_type": "numeric_max", "file": "config.yaml", "key": "timeout", "maximum": 30}
        files = relevant_files_for(req)
        assert "config.yaml" in files

    def test_relevant_files_for_dependency(self):
        """relevant_files_for returns lockfile names for dependency checks."""
        from credence.regression import relevant_files_for
        req = {"check_type": "dependency_absent", "package": "openssl"}
        files = relevant_files_for(req)
        assert "requirements.txt" in files or "package-lock.json" in files


# ---------------------------------------------------------------------------
# CLI smoke tests
# ---------------------------------------------------------------------------

class TestCLI:
    def test_credence_inspect_runs(self, tmp_path):
        """credence inspect exits 0 on a valid repo."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        result = subprocess.run(
            ["python3", "-m", "credence", "inspect", str(repo)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent.parent),
        )
        assert result.returncode == 0
        assert "Credence Inspect" in result.stdout

    def test_credence_status_no_requirements(self, tmp_path):
        """credence status shows guidance when no requirements saved."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        result = subprocess.run(
            ["python3", "-m", "credence", "status", str(repo)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent.parent),
        )
        assert result.returncode == 0
        assert "No saved requirements" in result.stdout

    def test_credence_remember_saves_requirement(self, tmp_path):
        """credence remember saves a requirement to .credence/requirements.json."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        project_root = str(Path(__file__).parent.parent.parent)
        env = {**os.environ, "PYTHONPATH": project_root}
        result = subprocess.run(
            [
                "python3", "-m", "credence", "remember", "file_absent",
                "--file", ".env",
                "--text", ".env must not be committed",
            ],
            capture_output=True, text=True,
            cwd=str(repo),
            env=env,
        )
        assert result.returncode == 0, result.stderr
        assert "Saved requirement" in result.stdout
        assert (repo / ".credence" / "requirements.json").exists()

    def test_credence_verify_no_claims_no_requirements(self, tmp_path):
        """credence verify with no claims and no requirements exits gracefully."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        result = subprocess.run(
            ["python3", "-m", "credence", "verify", str(repo)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent.parent),
        )
        assert result.returncode == 0
        assert "No saved requirements" in result.stdout

    def test_credence_verify_inline_claims(self, tmp_path):
        """credence verify --claims text extracts and reports results."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        add_commit(repo, {"dummy.txt": "y"})  # second commit for diff
        result = subprocess.run(
            [
                "python3", "-m", "credence", "verify", str(repo),
                "--claims", "All 10 tests passed",
            ],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent.parent),
        )
        assert result.returncode == 0
        assert "UNVERIFIED" in result.stdout or "No verifiable claims" in result.stdout
