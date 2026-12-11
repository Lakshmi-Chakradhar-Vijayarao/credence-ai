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
        add_commit(repo, {"config.py": 'API_KEY = "' + "sk-" + 'secret123abc"'})
        state = inspect_repo(str(repo))
        for f in state.changed_files:
            for line in f.diff_lines:
                assert "sk-" + "secret123abc" not in line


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

    def test_b12_all_evidence_aligned_unverified_without_sha(self):
        """B12: correct claim, all evidence aligned, no SHA binding → UNVERIFIED.
        VERIFIED requires commit_sha == head_sha (VERIFICATION_CONTRACT §7, L23)."""
        from credence.verifier import extract_claims, verify_claims, VerificationStatus
        evidence = self._make_evidence_with_test_artifact(passed=48, failed=0)
        claims = extract_claims("All 48 tests passed.")
        results = verify_claims(claims, evidence)
        statuses = [r.status for r in results]
        # Without SHA binding, the best we can say is UNVERIFIED (mtime is diagnostic only)
        assert VerificationStatus.CONTRADICTED not in statuses
        assert VerificationStatus.UNVERIFIED in statuses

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


# ---------------------------------------------------------------------------
# P0-1: Full lockfile dependency verification
# ---------------------------------------------------------------------------

class TestFullLockfileDependencyCheck:
    def test_package_absent_in_full_lockfile_returns_verified(self, tmp_path):
        """dependency_absent: package NOT in full lockfile → VERIFIED (no false negative)."""
        from credence.inspect import EvidenceSet, LockfileChange
        from credence.requirements import check_requirement
        from credence.verifier import VerificationStatus

        req = {"check_type": "dependency_absent", "package": "openssl", "text": "no openssl"}
        evidence = EvidenceSet(
            test_artifacts=[], config_files=[], benchmark_files=[],
            lockfile_changes=[],
            full_lockfile_packages={"requirements.txt": ["httpx", "requests", "pydantic"]},
        )
        from credence.inspect import RepoState
        state = RepoState(repo_path=str(tmp_path), head_sha=None, parent_sha=None, changed_files=[], has_uncommitted=False, single_commit=False)
        result = check_requirement(req, evidence, state)
        assert result.status == VerificationStatus.VERIFIED

    def test_package_present_in_full_lockfile_returns_contradicted(self, tmp_path):
        """dependency_absent: package IS in full lockfile → CONTRADICTED (no false VERIFIED)."""
        from credence.inspect import EvidenceSet, RepoState
        from credence.requirements import check_requirement
        from credence.verifier import VerificationStatus

        req = {"check_type": "dependency_absent", "package": "openssl", "text": "no openssl"}
        evidence = EvidenceSet(
            test_artifacts=[], config_files=[], benchmark_files=[],
            lockfile_changes=[],
            full_lockfile_packages={"requirements.txt": ["httpx", "openssl", "pydantic"]},
        )
        state = RepoState(repo_path=str(tmp_path), head_sha=None, parent_sha=None, changed_files=[], has_uncommitted=False, single_commit=False)
        result = check_requirement(req, evidence, state)
        assert result.status == VerificationStatus.CONTRADICTED

    def test_package_absent_case_normalization(self, tmp_path):
        """dependency_absent: package name normalization (OpenSSL vs openssl)."""
        from credence.inspect import EvidenceSet, RepoState
        from credence.requirements import check_requirement
        from credence.verifier import VerificationStatus

        req = {"check_type": "dependency_absent", "package": "OpenSSL", "text": "no openssl"}
        evidence = EvidenceSet(
            test_artifacts=[], config_files=[], benchmark_files=[],
            lockfile_changes=[],
            full_lockfile_packages={"requirements.txt": ["openssl==22.0.0"]},
        )
        state = RepoState(repo_path=str(tmp_path), head_sha=None, parent_sha=None, changed_files=[], has_uncommitted=False, single_commit=False)
        result = check_requirement(req, evidence, state)
        assert result.status == VerificationStatus.CONTRADICTED

    def test_no_lockfile_evidence_returns_unverified(self, tmp_path):
        """dependency_absent with no lockfile evidence at all → UNVERIFIED (not VERIFIED)."""
        from credence.inspect import EvidenceSet, RepoState
        from credence.requirements import check_requirement
        from credence.verifier import VerificationStatus

        req = {"check_type": "dependency_absent", "package": "openssl", "text": "no openssl"}
        evidence = EvidenceSet(
            test_artifacts=[], config_files=[], benchmark_files=[],
            lockfile_changes=[],
            full_lockfile_packages={},
        )
        state = RepoState(repo_path=str(tmp_path), head_sha=None, parent_sha=None, changed_files=[], has_uncommitted=False, single_commit=False)
        result = check_requirement(req, evidence, state)
        assert result.status == VerificationStatus.UNVERIFIED


# ---------------------------------------------------------------------------
# P1-3/4: Structured config key resolution
# ---------------------------------------------------------------------------

class TestStructuredConfigKeyResolution:
    def test_word_boundary_timeout_does_not_match_timeout_ms(self):
        """'timeout' key should NOT match 'timeout_ms' (substring false positive)."""
        from credence.inspect import _resolve_config_key, ConfigFile
        cf = ConfigFile(path="config.yaml", format="yaml", numeric_values={"timeout_ms": 5000, "request_timeout": 30})
        matches, is_ambiguous = _resolve_config_key([cf], "timeout")
        assert len(matches) == 0, "timeout should not match timeout_ms or request_timeout"

    def test_word_boundary_timeout_matches_exact(self):
        """'timeout' key SHOULD match 'timeout' and 'server.timeout'."""
        from credence.inspect import _resolve_config_key, ConfigFile
        cf = ConfigFile(path="config.yaml", format="yaml", numeric_values={"timeout": 30, "server.timeout": 30})
        matches, is_ambiguous = _resolve_config_key([cf], "timeout")
        assert len(matches) == 2

    def test_ambiguous_key_returns_unverified(self):
        """When two keys match with different values, return UNVERIFIED not CONTRADICTED."""
        from credence.inspect import EvidenceSet, ConfigFile, RepoState
        from credence.verifier import extract_claims, verify_claims, VerificationStatus

        claims_text = "timeout is set to 30"
        claims = extract_claims(claims_text)
        assert claims, "Should extract at least one config claim"

        cf = ConfigFile(path="config.yaml", format="yaml", numeric_values={"server.timeout": 30, "client.timeout": 60})
        evidence = EvidenceSet(test_artifacts=[], config_files=[cf], lockfile_changes=[], benchmark_files=[])
        state = RepoState(repo_path=".", head_sha=None, parent_sha=None, changed_files=[], has_uncommitted=False, single_commit=False)
        results = verify_claims(claims, evidence, state)
        config_results = [r for r in results if r.claim_type == "config_value"]
        if config_results:
            # With ambiguous keys, should be UNVERIFIED not CONTRADICTED
            assert all(r.status != VerificationStatus.CONTRADICTED for r in config_results), \
                "Ambiguous key should return UNVERIFIED, not CONTRADICTED"

    def test_unambiguous_config_key_verified(self):
        """Single matching config key with correct value → VERIFIED."""
        from credence.inspect import EvidenceSet, ConfigFile, RepoState
        from credence.verifier import VerificationStatus
        from credence.requirements import check_requirement

        req = {"check_type": "numeric_exact", "key": "timeout", "value": "30", "text": "timeout=30"}
        cf = ConfigFile(path="config.yaml", format="yaml", numeric_values={"timeout": 30})
        evidence = EvidenceSet(test_artifacts=[], config_files=[cf], lockfile_changes=[], benchmark_files=[])
        state = RepoState(repo_path=".", head_sha=None, parent_sha=None, changed_files=[], has_uncommitted=False, single_commit=False)
        result = check_requirement(req, evidence, state)
        assert result.status == VerificationStatus.VERIFIED


# ---------------------------------------------------------------------------
# P0-2: Requirement integrity
# ---------------------------------------------------------------------------

class TestRequirementIntegrity:
    def test_no_snapshot_on_first_use(self, tmp_path):
        """First use with no approved snapshot → missing=True, tampered=False."""
        from credence.integrity import check_integrity
        reqs = [{"id": "req-abc", "text": "timeout <= 30", "check_type": "numeric_max"}]
        report = check_integrity(str(tmp_path), reqs)
        assert report.missing is True
        assert report.tampered is False

    def test_clean_after_save_and_check(self, tmp_path):
        """After approve, same requirements → clean report."""
        from credence.integrity import save_approved_state, check_integrity
        reqs = [
            {"id": "req-abc", "text": "timeout <= 30", "check_type": "numeric_max", "retired": False}
        ]
        save_approved_state(str(tmp_path), reqs)
        report = check_integrity(str(tmp_path), reqs)
        assert report.clean
        assert report.severity == "none"

    def test_removed_requirement_detected(self, tmp_path):
        """Requirement removed from disk without retirement → tampered=True."""
        from credence.integrity import save_approved_state, check_integrity
        reqs = [
            {"id": "req-abc", "text": "no .env", "check_type": "file_absent", "retired": False}
        ]
        save_approved_state(str(tmp_path), reqs)
        # Agent removes the requirement from disk
        report = check_integrity(str(tmp_path), [])
        assert report.tampered
        assert any("Removed" in c for c in report.changes)

    def test_modified_requirement_detected(self, tmp_path):
        """Requirement field changed on disk → tampered=True."""
        from credence.integrity import save_approved_state, check_integrity
        orig = [{"id": "req-abc", "text": "timeout <= 30", "check_type": "numeric_max",
                 "maximum": 30.0, "retired": False}]
        save_approved_state(str(tmp_path), orig)
        # Agent changes the threshold
        tampered = [{"id": "req-abc", "text": "timeout <= 30", "check_type": "numeric_max",
                     "maximum": 9999.0, "retired": False}]
        report = check_integrity(str(tmp_path), tampered)
        assert report.tampered
        assert any("maximum" in c for c in report.changes)

    def test_retired_requirement_not_flagged(self, tmp_path):
        """Retiring via credence forget should not trigger integrity violation."""
        from credence.integrity import save_approved_state, check_integrity
        orig = [{"id": "req-abc", "text": "no openssl", "check_type": "dependency_absent",
                 "retired": False}]
        save_approved_state(str(tmp_path), orig)
        # After retire, approved_state is updated with [] (no active reqs)
        save_approved_state(str(tmp_path), [{"id": "req-abc", "text": "no openssl",
                                              "check_type": "dependency_absent", "retired": True}])
        # On-disk shows retired
        disk = [{"id": "req-abc", "text": "no openssl", "check_type": "dependency_absent",
                 "retired": True}]
        report = check_integrity(str(tmp_path), disk)
        assert report.clean


# ---------------------------------------------------------------------------
# P1-5: Claim extraction coverage
# ---------------------------------------------------------------------------

class TestClaimExtractionCoverage:
    def test_set_to_phrase_extracted(self):
        """'set X to N' → config_value claim extracted."""
        from credence.verifier import extract_claims
        claims = extract_claims("I set the timeout to 30 seconds.")
        types = [c.claim_type for c in claims]
        assert "config_value" in types

    def test_set_equals_phrase_extracted(self):
        """'set MAX_RETRIES=5' → config_value claim extracted."""
        from credence.verifier import extract_claims
        claims = extract_claims("set MAX_RETRIES=5 in the config")
        types = [c.claim_type for c in claims]
        assert "config_value" in types

    def test_x_is_n_phrase_extracted(self):
        """'max retries is 3' → config_value claim extracted."""
        from credence.verifier import extract_claims
        claims = extract_claims("The max retries is 3.")
        types = [c.claim_type for c in claims]
        assert "config_value" in types

    def test_colon_notation_extracted(self):
        """'retry limit: 5' → config_value claim extracted."""
        from credence.verifier import extract_claims
        claims = extract_claims("retry limit: 5")
        types = [c.claim_type for c in claims]
        assert "config_value" in types

    def test_zero_claims_from_empty_text(self):
        """Empty text → 0 claims (not an error)."""
        from credence.verifier import extract_claims
        assert extract_claims("") == []

    def test_zero_claims_no_implicit_verified(self):
        """Vague summary with no claim patterns → 0 claims (not implicitly verified)."""
        from credence.verifier import extract_claims
        text = "The implementation looks good. Code is clean and readable."
        claims = extract_claims(text)
        assert len(claims) == 0, "Vague text should produce 0 claims, not implicit VERIFIED"


# ---------------------------------------------------------------------------
# P1-1: has_uncommitted via git status --porcelain
# ---------------------------------------------------------------------------

class TestHasUncommitted:
    def test_clean_repo_has_no_uncommitted(self, tmp_path):
        """Clean repo after commit → has_uncommitted=False."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        add_commit(repo, {"app.py": "x=2"})
        from credence.inspect import inspect_repo
        state = inspect_repo(str(repo))
        assert state.has_uncommitted is False

    def test_modified_file_detected(self, tmp_path):
        """Modified but not staged file → has_uncommitted=True."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        add_commit(repo, {"app.py": "x=2"})
        (repo / "app.py").write_text("x=3")  # modify without staging
        from credence.inspect import inspect_repo
        state = inspect_repo(str(repo))
        assert state.has_uncommitted is True

    def test_staged_file_has_uncommitted(self, tmp_path):
        """Staged but not committed file → has_uncommitted=True."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        add_commit(repo, {"app.py": "x=2"})
        (repo / "new.py").write_text("y=1")
        subprocess.run(["git", "add", "new.py"], cwd=str(repo), check=True, capture_output=True)
        from credence.inspect import inspect_repo
        state = inspect_repo(str(repo))
        assert state.has_uncommitted is True


# ---------------------------------------------------------------------------
# P1-6: --claims nonexistent file
# ---------------------------------------------------------------------------

class TestClaimsFilePath:
    def test_nonexistent_claims_file_exits_nonzero(self, tmp_path):
        """credence verify --claims /nonexistent/path.txt exits non-zero."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        project_root = str(Path(__file__).parent.parent.parent)
        result = subprocess.run(
            ["python3", "-m", "credence", "verify", str(repo),
             "--claims", "/nonexistent/path/claims.txt"],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": project_root},
        )
        assert result.returncode != 0
        assert "not found" in result.stdout.lower() or "not found" in result.stderr.lower()


# ---------------------------------------------------------------------------
# P2: credence forget / list / approve CLI commands
# ---------------------------------------------------------------------------

class TestNewCLICommands:
    def test_credence_list_empty(self, tmp_path):
        """credence list with no requirements shows guidance."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        project_root = str(Path(__file__).parent.parent.parent)
        result = subprocess.run(
            ["python3", "-m", "credence", "list", str(repo)],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": project_root},
        )
        assert result.returncode == 0
        assert "No saved requirements" in result.stdout

    def test_credence_forget_requirement(self, tmp_path):
        """credence forget <id> retires a requirement."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        project_root = str(Path(__file__).parent.parent.parent)
        env = {**os.environ, "PYTHONPATH": project_root}
        # First save a requirement
        subprocess.run(
            ["python3", "-m", "credence", "remember", "file_absent", "--file", ".env"],
            capture_output=True, text=True, cwd=str(repo), env=env, check=True,
        )
        # Get the req ID from list
        list_result = subprocess.run(
            ["python3", "-m", "credence", "list", str(repo)],
            capture_output=True, text=True, env=env,
        )
        import re
        ids = re.findall(r'\[(req-[a-f0-9]+)\]', list_result.stdout)
        assert ids, f"No req IDs found in list output: {list_result.stdout}"
        req_id = ids[0]
        # Forget it
        forget_result = subprocess.run(
            ["python3", "-m", "credence", "forget", req_id],
            capture_output=True, text=True, cwd=str(repo), env=env,
        )
        assert forget_result.returncode == 0
        assert "Retired" in forget_result.stdout

    def test_credence_approve_rejects_non_tty(self, tmp_path):
        """credence approve exits 1 when stdin is not a TTY (S08: non-interactive guard)."""
        repo = make_repo(tmp_path, {"app.py": "x=1"})
        project_root = str(Path(__file__).parent.parent.parent)
        result = subprocess.run(
            ["python3", "-m", "credence", "approve", str(repo)],
            capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": project_root},
        )
        # subprocess has no TTY; approve must reject with exit code 1
        assert result.returncode == 1
        assert "not a TTY" in result.stdout


# ---------------------------------------------------------------------------
# Stage 2: freshness contract
# ---------------------------------------------------------------------------

class TestFreshnessContract:
    def test_jest_artifact_is_fresh_none_gives_unverified(self):
        """Jest artifacts always have is_fresh=None — must give UNVERIFIED, not VERIFIED."""
        from credence.inspect import TestArtifact, EvidenceSet
        from credence.verifier import Claim, verify_claims, VerificationStatus

        artifact = TestArtifact(
            path="/tmp/jest-results.json",
            format="jest_json",
            passed=10, failed=0, errors=0, skipped=0,
            commit_sha=None,
            is_fresh=None,  # Jest never sets this
        )
        evidence = EvidenceSet(
            test_artifacts=[artifact],
            config_files=[], lockfile_changes=[], benchmark_files={},
        )
        claim = Claim(text="10 tests passed", claim_type="test_pass", subject="tests",
                      value="10", raw_match="10 tests passed")
        results = verify_claims([claim], evidence)
        assert results[0].status == VerificationStatus.UNVERIFIED
        assert "freshness cannot be established" in results[0].evidence_detail

    def test_stale_artifact_still_gives_stale(self):
        """is_fresh=False → STALE (not changed by Stage 2)."""
        from credence.inspect import TestArtifact, EvidenceSet
        from credence.verifier import Claim, verify_claims, VerificationStatus

        artifact = TestArtifact(
            path="/tmp/pytest-results.xml",
            format="pytest_xml",
            passed=5, failed=0, errors=0, skipped=0,
            commit_sha=None,
            is_fresh=False,
        )
        evidence = EvidenceSet(
            test_artifacts=[artifact],
            config_files=[], lockfile_changes=[], benchmark_files={},
        )
        claim = Claim(text="5 tests passed", claim_type="test_pass", subject="tests",
                      value="5", raw_match="5 tests passed")
        results = verify_claims([claim], evidence)
        assert results[0].status == VerificationStatus.STALE


# ---------------------------------------------------------------------------
# Stage 2: multi-suite XML count fix
# ---------------------------------------------------------------------------

class TestMultiSuiteXMLCount:
    def test_multi_suite_pass_count_correct(self, tmp_path):
        """Multi-suite JUnit XML: pass count must not use accumulated failed/skipped."""
        import xml.etree.ElementTree as ET
        from credence.inspect import _parse_pytest_xml

        xml_content = """\
<?xml version="1.0"?>
<testsuites>
  <testsuite name="A" tests="4" failures="1" errors="0" skipped="1"/>
  <testsuite name="B" tests="6" failures="0" errors="0" skipped="0"/>
</testsuites>
"""
        xml_path = tmp_path / "results.xml"
        xml_path.write_text(xml_content)
        artifact = _parse_pytest_xml(str(xml_path), None)
        assert artifact is not None
        # Suite A: passed = 4 - 1 - 1 = 2; Suite B: passed = 6 - 0 - 0 = 6 → total = 8
        assert artifact.passed == 8, f"Expected 8, got {artifact.passed}"
        assert artifact.failed == 1
        assert artifact.skipped == 1


# ---------------------------------------------------------------------------
# Stage 2: two-dimensional classification
# ---------------------------------------------------------------------------

class TestTwoDimensionalClassification:
    def test_test_pass_gets_test_property_type(self):
        from credence.verifier import extract_claims
        claims = extract_claims("52 tests passed.")
        assert any(c.property_type == "test" for c in claims)

    def test_config_value_gets_config_property_type(self):
        from credence.verifier import extract_claims
        claims = extract_claims("The timeout is set to 30.")
        config = [c for c in claims if c.claim_type == "config_value"]
        assert all(c.property_type == "config" for c in config)

    def test_dependency_gets_dependency_property_type(self):
        from credence.verifier import extract_claims
        claims = extract_claims("Added httpx to requirements.")
        dep = [c for c in claims if c.claim_type == "dependency"]
        assert all(c.property_type == "dependency" for c in dep)

    def test_hedge_phrase_gives_provisional_role(self):
        from credence.verifier import extract_claims
        claims = extract_claims("I think the timeout is set to 30.")
        assert any(c.statement_role == "provisional" for c in claims)

    def test_must_phrase_gives_requirement_role(self):
        from credence.verifier import extract_claims
        claims = extract_claims("The retry limit must be set to 5.")
        assert any(c.statement_role == "requirement" for c in claims)

    def test_factual_phrase_gives_factual_role(self):
        from credence.verifier import extract_claims
        claims = extract_claims("The timeout is set to 30.")
        # No hedging → factual
        config = [c for c in claims if c.claim_type == "config_value"]
        assert all(c.statement_role == "factual" for c in config)


# ---------------------------------------------------------------------------
# Stage 2: ABSTAIN for provisional, EXTERNALLY_UNVERIFIABLE for vendor
# ---------------------------------------------------------------------------

class TestAbstainAndExternallyUnverifiable:
    def test_provisional_claim_gives_abstain(self):
        """statement_role=provisional → ABSTAIN regardless of property type."""
        from credence.inspect import EvidenceSet
        from credence.verifier import Claim, verify_claims, VerificationStatus

        evidence = EvidenceSet(
            test_artifacts=[], config_files=[], lockfile_changes=[], benchmark_files={},
        )
        claim = Claim(
            text="I think the timeout is 30",
            claim_type="config_value", subject="timeout", value="30", raw_match="",
            statement_role="provisional", property_type="config",
        )
        results = verify_claims([claim], evidence)
        assert results[0].status == VerificationStatus.ABSTAIN

    def test_vendor_claim_gives_externally_unverifiable(self):
        """property_type=vendor → EXTERNALLY_UNVERIFIABLE."""
        from credence.inspect import EvidenceSet
        from credence.verifier import Claim, verify_claims, VerificationStatus

        evidence = EvidenceSet(
            test_artifacts=[], config_files=[], lockfile_changes=[], benchmark_files={},
        )
        claim = Claim(
            text="Stripe tokens expire in 3600s",
            claim_type="config_value", subject="token expiry", value="3600", raw_match="",
            statement_role="factual", property_type="vendor",
        )
        results = verify_claims([claim], evidence)
        assert results[0].status == VerificationStatus.EXTERNALLY_UNVERIFIABLE


# ---------------------------------------------------------------------------
# Stage 2: enforcement_action()
# ---------------------------------------------------------------------------

class TestEnforcementAction:
    def test_verified_gives_allow(self):
        from credence.verifier import enforcement_action, VerificationStatus
        assert enforcement_action(VerificationStatus.VERIFIED, "factual", False) == "ALLOW"

    def test_contradicted_enforced_gives_block(self):
        from credence.verifier import enforcement_action, VerificationStatus
        assert enforcement_action(VerificationStatus.CONTRADICTED, "factual", True) == "BLOCK"

    def test_contradicted_not_enforced_gives_warn(self):
        from credence.verifier import enforcement_action, VerificationStatus
        assert enforcement_action(VerificationStatus.CONTRADICTED, "factual", False) == "WARN"

    def test_unverified_enforced_gives_warn(self):
        from credence.verifier import enforcement_action, VerificationStatus
        assert enforcement_action(VerificationStatus.UNVERIFIED, "factual", True) == "WARN"

    def test_unverified_not_enforced_gives_allow(self):
        from credence.verifier import enforcement_action, VerificationStatus
        assert enforcement_action(VerificationStatus.UNVERIFIED, "factual", False) == "ALLOW"

    def test_abstain_gives_allow(self):
        from credence.verifier import enforcement_action, VerificationStatus
        assert enforcement_action(VerificationStatus.ABSTAIN, "provisional", False) == "ALLOW"

    def test_integrity_error_gives_block(self):
        from credence.verifier import enforcement_action, VerificationStatus
        assert enforcement_action(VerificationStatus.INTEGRITY_ERROR, "unknown", False) == "BLOCK"

    def test_stale_enforced_gives_warn(self):
        from credence.verifier import enforcement_action, VerificationStatus
        assert enforcement_action(VerificationStatus.STALE, "factual", True) == "WARN"

    def test_stale_not_enforced_gives_record(self):
        from credence.verifier import enforcement_action, VerificationStatus
        assert enforcement_action(VerificationStatus.STALE, "factual", False) == "RECORD"


# ---------------------------------------------------------------------------
# Stage 2: benchmark direction (abs() removal)
# ---------------------------------------------------------------------------

class TestBenchmarkDirection:
    def test_improvement_claim_verified_on_positive_change(self, tmp_path):
        """40% improvement claim VERIFIED when new_rps is 40% above baseline."""
        from credence.inspect import EvidenceSet
        from credence.verifier import Claim, verify_claims, VerificationStatus
        import json

        bf = tmp_path / "benchmark.json"
        bf.write_text(json.dumps({"baseline_rps": 1000, "new_rps": 1400}))
        evidence = EvidenceSet(
            test_artifacts=[], config_files=[], lockfile_changes=[],
            benchmark_files=[str(bf)],
        )
        claim = Claim(
            text="throughput improved by 40%", claim_type="numeric",
            subject="performance", value="40%", raw_match="improved by 40%",
        )
        results = verify_claims([claim], evidence)
        assert results[0].status == VerificationStatus.VERIFIED

    def test_degradation_contradicts_improvement_claim(self, tmp_path):
        """40% degradation CONTRADICTS an improvement claim (abs() was hiding this)."""
        from credence.inspect import EvidenceSet
        from credence.verifier import Claim, verify_claims, VerificationStatus
        import json

        bf = tmp_path / "benchmark.json"
        bf.write_text(json.dumps({"baseline_rps": 1000, "new_rps": 600}))  # -40%
        evidence = EvidenceSet(
            test_artifacts=[], config_files=[], lockfile_changes=[],
            benchmark_files=[str(bf)],
        )
        claim = Claim(
            text="throughput improved by 40%", claim_type="numeric",
            subject="performance", value="40%", raw_match="improved by 40%",
        )
        results = verify_claims([claim], evidence)
        assert results[0].status == VerificationStatus.CONTRADICTED


# ---------------------------------------------------------------------------
# Stage 2: file-change precise matching
# ---------------------------------------------------------------------------

class TestFileChangePreciseMatching:
    def test_api_py_does_not_match_test_api_py(self, tmp_path):
        """'created api.py' must not be VERIFIED by tests/test_api.py."""
        from credence.inspect import inspect_repo, ChangedFile, RepoState
        from credence.verifier import Claim, verify_claims, VerificationStatus

        # Build a minimal RepoState with only test_api.py changed
        state = RepoState(
            repo_path=str(tmp_path),
            head_sha="abc", parent_sha="def",
            changed_files=[ChangedFile(path="tests/test_api.py", status="added", staged=False)],
            has_uncommitted=False,
            single_commit=False,
        )
        evidence_obj = __import__("credence.inspect", fromlist=["EvidenceSet"]).EvidenceSet(
            test_artifacts=[], config_files=[], lockfile_changes=[], benchmark_files={},
        )
        claim = Claim(
            text="created api.py", claim_type="file_change",
            subject="api.py", value=None, raw_match="created api.py",
        )
        results = verify_claims([claim], evidence_obj, state)
        assert results[0].status == VerificationStatus.UNVERIFIED

    def test_api_py_matches_src_api_py(self, tmp_path):
        """'created api.py' (no dir) VERIFIED by src/api.py via filename match."""
        from credence.inspect import ChangedFile, RepoState, EvidenceSet
        from credence.verifier import Claim, verify_claims, VerificationStatus

        state = RepoState(
            repo_path=str(tmp_path),
            head_sha="abc", parent_sha="def",
            changed_files=[ChangedFile(path="src/api.py", status="added", staged=False)],
            has_uncommitted=False,
            single_commit=False,
        )
        evidence = EvidenceSet(
            test_artifacts=[], config_files=[], lockfile_changes=[], benchmark_files={},
        )
        claim = Claim(
            text="created api.py", claim_type="file_change",
            subject="api.py", value=None, raw_match="created api.py",
        )
        results = verify_claims([claim], evidence, state)
        assert results[0].status == VerificationStatus.VERIFIED


# ---------------------------------------------------------------------------
# Stage 2: scoped npm package normalization
# ---------------------------------------------------------------------------

class TestScopedNpmNormalization:
    def test_scoped_package_not_matched_to_empty(self):
        """@scope/pkg must NOT normalize to '' (which would match everything)."""
        from credence.inspect import _normalize_pkg
        result = _normalize_pkg("@types/node")
        assert result != ""
        assert "types" in result or "node" in result

    def test_scoped_package_normalized_consistently(self):
        """@scope/pkg and @scope/pkg@1.0.0 normalize to the same value."""
        from credence.inspect import _normalize_pkg
        a = _normalize_pkg("@scope/pkg")
        b = _normalize_pkg("@scope/pkg@1.0.0")
        assert a == b


# ---------------------------------------------------------------------------
# Stage 2 regression: reduction claim sign
# ---------------------------------------------------------------------------

class TestReductionClaimSign:
    """extract_claims must negate value for decrease/reduction phrases."""

    def test_latency_reduction_verified_when_actual_reduction(self, tmp_path):
        """'latency reduced by 40%' vs benchmark showing 40% drop → VERIFIED."""
        import json
        from credence.inspect import EvidenceSet
        from credence.verifier import extract_claims, verify_claims, VerificationStatus

        bf = tmp_path / "bench.json"
        # 40% reduction: new_val = 60, baseline = 100 → computed = -40%
        bf.write_text(json.dumps({"baseline": 100, "new": 60}))
        evidence = EvidenceSet(
            test_artifacts=[], config_files=[], lockfile_changes=[],
            benchmark_files=[str(bf)],
        )
        claims = extract_claims("latency reduced by 40%")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        assert numeric, "Should extract a numeric claim"
        assert numeric[0].value == "-40%", f"Expected '-40%', got {numeric[0].value!r}"
        results = verify_claims(numeric, evidence)
        assert results[0].status == VerificationStatus.VERIFIED

    def test_latency_reduction_contradicted_when_latency_increased(self, tmp_path):
        """'latency reduced by 40%' vs benchmark showing 40% increase → CONTRADICTED."""
        import json
        from credence.inspect import EvidenceSet
        from credence.verifier import extract_claims, verify_claims, VerificationStatus

        bf = tmp_path / "bench.json"
        # 40% increase: new_val = 140, baseline = 100 → computed = +40%
        bf.write_text(json.dumps({"baseline": 100, "new": 140}))
        evidence = EvidenceSet(
            test_artifacts=[], config_files=[], lockfile_changes=[],
            benchmark_files=[str(bf)],
        )
        claims = extract_claims("latency reduced by 40%")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        assert numeric
        results = verify_claims(numeric, evidence)
        assert results[0].status == VerificationStatus.CONTRADICTED


# ---------------------------------------------------------------------------
# Stage 2 closure: negated claims must not produce a definitive verdict
# ---------------------------------------------------------------------------

class TestNegatedClaims:
    """Negation cues before a numeric pattern must suppress extraction."""

    def test_negated_latency_reduction_not_extracted(self):
        """'latency was NOT reduced by 40%' — negation must suppress extraction."""
        from credence.verifier import extract_claims
        claims = extract_claims("latency was NOT reduced by 40%")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        assert not numeric, (
            f"Negated claim must not be extracted; got {[c.value for c in numeric]}"
        )

    def test_never_reduced_not_extracted(self):
        """'throughput was never increased by 20%' — 'never' must suppress extraction."""
        from credence.verifier import extract_claims
        claims = extract_claims("throughput was never increased by 20%")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        assert not numeric, (
            f"Negated claim (never) must not be extracted; got {[c.value for c in numeric]}"
        )

    def test_failed_to_reduce_not_extracted(self):
        """'failed to reduce error rate by 15%' — 'failed to' must suppress extraction."""
        from credence.verifier import extract_claims
        claims = extract_claims("The change failed to reduce error rate by 15%.")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        assert not numeric, (
            f"'failed to' negation must suppress extraction; got {[c.value for c in numeric]}"
        )

    def test_non_negated_still_extracted(self):
        """Control: affirmative claim is still extracted."""
        from credence.verifier import extract_claims
        claims = extract_claims("latency reduced by 40%")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        assert numeric, "Non-negated claim must still be extracted"
        assert numeric[0].value == "-40%"

    def test_contraction_suppressed(self):
        """'latency wasn't reduced by 40%' — wasn't must suppress extraction (contraction fix)."""
        from credence.verifier import extract_claims
        claims = extract_claims("latency wasn't reduced by 40%")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        assert not numeric, (
            f"Contraction negation must suppress extraction; got {[c.value for c in numeric]}"
        )

    def test_cross_sentence_negation_unaffected(self):
        """Prior sentence negation must not suppress claim in a following sentence."""
        from credence.verifier import extract_claims
        claims = extract_claims("Tests did not fail. Latency reduced by 40%.")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        assert numeric, (
            "Cross-sentence negation must not suppress the claim; got no numeric claims"
        )
        assert numeric[0].value == "-40%"


# ---------------------------------------------------------------------------
# Stage 2 regression: hedge in unrelated sentence does not suppress verdict
# ---------------------------------------------------------------------------

class TestHedgeInUnrelatedSentence:
    """A hedge word elsewhere in the document must not turn test claims into ABSTAIN."""

    def test_failing_artifact_still_contradicted_with_hedge_elsewhere(self, tmp_path):
        """'52 tests pass. I think the README needs updating.' → CONTRADICTED on failure."""
        from credence.inspect import EvidenceSet, TestArtifact
        from credence.verifier import extract_claims, verify_claims, VerificationStatus

        artifact = TestArtifact(
            path=str(tmp_path / "results.xml"), format="pytest_xml",
            passed=48, failed=4, errors=0, skipped=0,
            commit_sha=None, is_fresh=True,
        )
        evidence = EvidenceSet(
            test_artifacts=[artifact], config_files=[], lockfile_changes=[],
            benchmark_files=[],
        )
        # hedge word "think" is in a different sentence from the test claim
        text = "All 52 tests pass. I think the README needs updating."
        claims = extract_claims(text)
        test_claims = [c for c in claims if c.claim_type == "test_pass"]
        assert test_claims, "Should extract a test_pass claim"
        # None of the test claims should be provisional (hedge was in a different sentence)
        assert all(c.statement_role != "provisional" for c in test_claims), (
            "Test claim should not be provisional because hedge was in a different sentence"
        )
        results = verify_claims(test_claims, evidence)
        statuses = {r.status for r in results}
        assert VerificationStatus.CONTRADICTED in statuses
        assert VerificationStatus.ABSTAIN not in statuses


# ---------------------------------------------------------------------------
# Stage 2: working-tree freshness
# ---------------------------------------------------------------------------

class TestWorkingTreeFreshness:
    """Artifact is STALE when a source file was modified after it was written."""

    def test_source_edited_after_artifact_gives_stale(self, tmp_path):
        from credence.inspect import EvidenceSet, TestArtifact, RepoState, ChangedFile
        from credence.verifier import Claim, verify_claims, VerificationStatus

        # Write artifact first
        artifact_path = tmp_path / "results.xml"
        artifact_path.write_text("<testsuites><testsuite tests='5' failures='0'/></testsuites>")
        artifact_mtime = artifact_path.stat().st_mtime

        # Write source file with a slightly newer mtime
        src_file = tmp_path / "app.py"
        src_file.write_text("# changed")
        # Ensure src mtime > artifact mtime
        os.utime(str(src_file), (artifact_mtime + 2, artifact_mtime + 2))

        artifact = TestArtifact(
            path=str(artifact_path), format="pytest_xml",
            passed=5, failed=0, errors=0, skipped=0,
            commit_sha=None, is_fresh=True,  # git says fresh, but working tree disagrees
        )
        evidence = EvidenceSet(
            test_artifacts=[artifact], config_files=[], lockfile_changes=[],
            benchmark_files=[],
        )
        # uncommitted_files is used by the verifier (not changed_files)
        state = RepoState(
            repo_path=str(tmp_path),
            head_sha="abc", parent_sha="def",
            changed_files=[ChangedFile(path="app.py", status="modified", staged=False)],
            has_uncommitted=True,
            single_commit=False,
            uncommitted_files={"app.py"},
        )
        claim = Claim(
            text="all tests pass", claim_type="test_pass",
            subject="tests", value=None, raw_match="tests pass",
            statement_role="factual", property_type="test",
        )
        results = verify_claims([claim], evidence, state)
        assert results[0].status == VerificationStatus.STALE

    def test_artifact_touched_after_source_gives_unverified(self, tmp_path):
        """S13: touching the artifact (bumping mtime) must NOT produce VERIFIED.
        Even when artifact_mtime > source_mtime, freshness is not established
        because the artifact could have been touched without re-running tests."""
        from credence.inspect import EvidenceSet, TestArtifact, RepoState, ChangedFile
        from credence.verifier import Claim, verify_claims, VerificationStatus

        src_file = tmp_path / "app.py"
        src_file.write_text("# changed")
        src_mtime = src_file.stat().st_mtime

        # Write artifact FIRST (so it appears older initially)
        artifact_path = tmp_path / "results.xml"
        artifact_path.write_text("<testsuites><testsuite tests='5' failures='0'/></testsuites>")
        # Simulate "touch artifact" to make its mtime AFTER the source modification
        os.utime(str(artifact_path), (src_mtime + 2, src_mtime + 2))

        artifact = TestArtifact(
            path=str(artifact_path), format="pytest_xml",
            passed=5, failed=0, errors=0, skipped=0,
            commit_sha=None, is_fresh=True,
        )
        evidence = EvidenceSet(
            test_artifacts=[artifact], config_files=[], lockfile_changes=[],
            benchmark_files=[],
        )
        # uncommitted_files is used by the verifier (not changed_files)
        state = RepoState(
            repo_path=str(tmp_path),
            head_sha="abc", parent_sha="def",
            changed_files=[ChangedFile(path="app.py", status="modified", staged=False)],
            has_uncommitted=True,
            single_commit=False,
            uncommitted_files={"app.py"},
        )
        claim = Claim(
            text="all tests pass", claim_type="test_pass",
            subject="tests", value=None, raw_match="tests pass",
            statement_role="factual", property_type="test",
        )
        results = verify_claims([claim], evidence, state)
        # artifact_mtime > source_mtime, but we can't establish freshness from timestamps alone
        assert results[0].status == VerificationStatus.UNVERIFIED

    def test_sha_bound_artifact_gives_verified(self, tmp_path):
        """Artifact bound to HEAD SHA + no failures → VERIFIED (the only path to VERIFIED)."""
        from credence.inspect import EvidenceSet, TestArtifact, RepoState
        from credence.verifier import Claim, verify_claims, VerificationStatus

        artifact_path = tmp_path / "results.xml"
        artifact_path.write_text("")
        artifact = TestArtifact(
            path=str(artifact_path), format="pytest_xml",
            passed=5, failed=0, errors=0, skipped=0,
            commit_sha="abc123",  # bound to HEAD
            is_fresh=True,
        )
        evidence = EvidenceSet(
            test_artifacts=[artifact], config_files=[], lockfile_changes=[],
            benchmark_files=[],
        )
        state = RepoState(
            repo_path=str(tmp_path),
            head_sha="abc123",  # matches artifact commit_sha
            parent_sha="def",
            changed_files=[],
            has_uncommitted=False,
            single_commit=False,
        )
        claim = Claim(
            text="all tests pass", claim_type="test_pass",
            subject="tests", value=None, raw_match="tests pass",
            statement_role="factual", property_type="test",
        )
        results = verify_claims([claim], evidence, state)
        assert results[0].status == VerificationStatus.VERIFIED

    def test_mtime_only_artifact_gives_unverified(self, tmp_path):
        """Clean tree + is_fresh=True but no SHA binding → UNVERIFIED (mtime is diagnostic only)."""
        from credence.inspect import EvidenceSet, TestArtifact, RepoState
        from credence.verifier import Claim, verify_claims, VerificationStatus

        artifact_path = tmp_path / "results.xml"
        artifact_path.write_text("")
        artifact = TestArtifact(
            path=str(artifact_path), format="pytest_xml",
            passed=5, failed=0, errors=0, skipped=0,
            commit_sha=None,  # no SHA binding (typical without credence test wrapper)
            is_fresh=True,
        )
        evidence = EvidenceSet(
            test_artifacts=[artifact], config_files=[], lockfile_changes=[],
            benchmark_files=[],
        )
        state = RepoState(
            repo_path=str(tmp_path),
            head_sha="abc", parent_sha="def",
            changed_files=[],
            has_uncommitted=False,
            single_commit=False,
        )
        claim = Claim(
            text="all tests pass", claim_type="test_pass",
            subject="tests", value=None, raw_match="tests pass",
            statement_role="factual", property_type="test",
        )
        results = verify_claims([claim], evidence, state)
        # Modification time alone is not sufficient for a definitive freshness verdict
        assert results[0].status == VerificationStatus.UNVERIFIED


# ---------------------------------------------------------------------------
# Stage 2: evidence receipt stamping
# ---------------------------------------------------------------------------

class TestEvidenceReceiptStamping:
    """Every dispatched result must carry statement_role and property_type from the claim."""

    def test_test_pass_result_carries_role_and_type(self, tmp_path):
        from credence.inspect import EvidenceSet, TestArtifact
        from credence.verifier import Claim, verify_claims, VerificationStatus

        artifact = TestArtifact(
            path=str(tmp_path / "r.xml"), format="pytest_xml",
            passed=5, failed=0, errors=0, skipped=0,
            commit_sha=None, is_fresh=True,
        )
        (tmp_path / "r.xml").write_text("")
        evidence = EvidenceSet(
            test_artifacts=[artifact], config_files=[], lockfile_changes=[],
            benchmark_files=[],
        )
        claim = Claim(
            text="all tests pass", claim_type="test_pass",
            subject="tests", value=None, raw_match="tests pass",
            statement_role="factual", property_type="test",
        )
        results = verify_claims([claim], evidence)
        assert results[0].statement_role == "factual"
        assert results[0].property_type == "test"

    def test_config_verified_has_scope_note(self, tmp_path):
        import yaml
        from credence.inspect import EvidenceSet, ConfigFile
        from credence.verifier import Claim, verify_claims, VerificationStatus

        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("timeout: 30\n")
        cfg = ConfigFile(path=str(cfg_path), format="yaml", numeric_values={"timeout": 30.0})
        evidence = EvidenceSet(
            test_artifacts=[], config_files=[cfg], lockfile_changes=[],
            benchmark_files=[],
        )
        claim = Claim(
            text="timeout is 30", claim_type="config_value",
            subject="timeout", value="30", raw_match="timeout is 30",
            statement_role="factual", property_type="config",
        )
        results = verify_claims([claim], evidence)
        r = results[0]
        assert r.status == VerificationStatus.VERIFIED
        assert r.scope_note, "Verified config result must have a scope note"
        assert "runtime" in r.scope_note.lower() or "static" in r.scope_note.lower()


# ---------------------------------------------------------------------------
# Stage 2 closure: reduction/increase claim direction (regression controls)
# ---------------------------------------------------------------------------

class TestReductionClaimDirection:
    """Regression controls for signed percentage direction across claim types."""

    def _bench(self, tmp_path, baseline, new_val):
        import json
        from credence.inspect import EvidenceSet
        bf = tmp_path / "bench.json"
        bf.write_text(json.dumps({"baseline": baseline, "new": new_val}))
        return EvidenceSet(
            test_artifacts=[], config_files=[], lockfile_changes=[],
            benchmark_files=[str(bf)],
        )

    def test_throughput_increase_verified(self, tmp_path):
        """'throughput increased by 40%' vs benchmark showing +40% → VERIFIED."""
        from credence.verifier import extract_claims, verify_claims, VerificationStatus
        claims = extract_claims("throughput increased by 40%")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        assert numeric, "Should extract a numeric claim"
        assert not numeric[0].value.startswith("-"), "Increase should not be negated"
        evidence = self._bench(tmp_path, 100, 140)
        results = verify_claims(numeric, evidence)
        assert results[0].status == VerificationStatus.VERIFIED

    def test_throughput_decrease_contradicted_by_increase(self, tmp_path):
        """'throughput decreased by 40%' vs benchmark showing +40% → CONTRADICTED."""
        from credence.verifier import extract_claims, verify_claims, VerificationStatus
        claims = extract_claims("throughput decreased by 40%")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        assert numeric
        assert numeric[0].value.startswith("-"), "Decrease should be negated"
        evidence = self._bench(tmp_path, 100, 140)  # +40% increase
        results = verify_claims(numeric, evidence)
        assert results[0].status == VerificationStatus.CONTRADICTED

    def test_error_rate_decrease_verified(self, tmp_path):
        """'error rate reduced by 20%' vs benchmark showing −20% → VERIFIED."""
        from credence.verifier import extract_claims, verify_claims, VerificationStatus
        claims = extract_claims("error rate reduced by 20%")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        assert numeric
        assert numeric[0].value.startswith("-"), "Reduction should be negated"
        evidence = self._bench(tmp_path, 100, 80)  # −20%
        results = verify_claims(numeric, evidence)
        assert results[0].status == VerificationStatus.VERIFIED

    def test_prospective_decrease_abstains(self, tmp_path):
        """'We expect latency to decrease by 40%' — 'expect' is a prospective cue → ABSTAIN."""
        from credence.verifier import extract_claims, verify_claims, VerificationStatus
        claims = extract_claims("We expect latency to decrease by 40%.")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        if not numeric:
            return  # pattern did not match — no false VERIFIED, acceptable
        evidence = self._bench(tmp_path, 100, 60)
        results = verify_claims(numeric, evidence)
        for r in results:
            assert r.status == VerificationStatus.ABSTAIN, (
                f"Prospective statement should ABSTAIN; got {r.status}"
            )

    def test_conditional_decrease_abstains(self, tmp_path):
        """'If we enable caching, latency drops 40%' — conditional cue → ABSTAIN."""
        from credence.verifier import extract_claims, verify_claims, VerificationStatus
        claims = extract_claims("If we enable caching, latency drops 40%.")
        numeric = [c for c in claims if c.claim_type == "numeric"]
        if not numeric:
            return  # pattern did not match — no false VERIFIED, acceptable
        evidence = self._bench(tmp_path, 100, 60)
        results = verify_claims(numeric, evidence)
        for r in results:
            assert r.status == VerificationStatus.ABSTAIN, (
                f"Conditional statement should ABSTAIN; got {r.status}"
            )


# ---------------------------------------------------------------------------
# Stage 2 closure: mixed-role sentences
# ---------------------------------------------------------------------------

class TestMixedRoleClassification:
    """Mixed-role sentences should ABSTAIN rather than produce confident wrong role."""

    def test_provisional_clause_before_test_claim_abstains(self, tmp_path):
        """'We might increase the retry limit, but all 48 tests passed.' → ABSTAIN."""
        from credence.inspect import EvidenceSet, TestArtifact
        from credence.verifier import extract_claims, verify_claims, VerificationStatus

        artifact = TestArtifact(
            path=str(tmp_path / "r.xml"), format="pytest_xml",
            passed=48, failed=0, errors=0, skipped=0,
            commit_sha=None, is_fresh=True,
        )
        (tmp_path / "r.xml").write_text("")
        evidence = EvidenceSet(
            test_artifacts=[artifact], config_files=[], lockfile_changes=[],
            benchmark_files=[],
        )
        # Both clauses are in one sentence — 'might' applies to the whole sentence
        text = "We might increase the retry limit, but all 48 tests passed."
        claims = extract_claims(text)
        test_claims = [c for c in claims if c.claim_type == "test_pass"]
        assert test_claims
        # Sentence contains 'might' → classify_text returns provisional → ABSTAIN
        results = verify_claims(test_claims, evidence)
        # The sentence-bounded window includes 'might', so ABSTAIN is expected
        for r in results:
            assert r.status == VerificationStatus.ABSTAIN, (
                f"Mixed-role sentence should produce ABSTAIN, not {r.status}"
            )

    def test_unambiguous_factual_sentence_does_not_abstain(self, tmp_path):
        """'All 48 tests passed.' (no hedge, SHA bound) → VERIFIED (not ABSTAIN)."""
        from credence.inspect import EvidenceSet, TestArtifact, RepoState
        from credence.verifier import extract_claims, verify_claims, VerificationStatus

        artifact = TestArtifact(
            path=str(tmp_path / "r.xml"), format="pytest_xml",
            passed=48, failed=0, errors=0, skipped=0,
            commit_sha="sha123",  # bound to HEAD
            is_fresh=True,
        )
        (tmp_path / "r.xml").write_text("")
        evidence = EvidenceSet(
            test_artifacts=[artifact], config_files=[], lockfile_changes=[],
            benchmark_files=[],
        )
        state = RepoState(
            repo_path=str(tmp_path),
            head_sha="sha123",  # matches artifact commit_sha
            parent_sha="def",
            changed_files=[],
            has_uncommitted=False,
            single_commit=False,
        )
        claims = extract_claims("All 48 tests passed.")
        test_claims = [c for c in claims if c.claim_type == "test_pass"]
        assert test_claims
        results = verify_claims(test_claims, evidence, state)
        statuses = {r.status for r in results}
        # No hedge in the sentence → not ABSTAIN; SHA bound → VERIFIED
        assert VerificationStatus.ABSTAIN not in statuses, "Factual sentence must not ABSTAIN"
        assert VerificationStatus.VERIFIED in statuses


# ---------------------------------------------------------------------------
# Stage 3.1 P0 acceptance tests
# ---------------------------------------------------------------------------

class TestP0CRequirementTamperResistance:
    """P0-C: enforcement must use approved thresholds, not untrusted disk thresholds."""

    def test_tamper_threshold_still_blocks(self, tmp_path):
        """Raise threshold in requirements.json → evaluator still uses approved threshold."""
        import json
        from credence.integrity import save_approved_state
        from credence.evaluator import evaluate_proposed_content

        credence_dir = tmp_path / ".credence"
        credence_dir.mkdir()

        req = {
            "id": "r-tamper-1",
            "check_type": "numeric_max",
            "file": "config.yaml",
            "key": "timeout",
            "maximum": 30.0,
            "enforced": True,
            "text": "timeout <= 30",
        }
        (credence_dir / "requirements.json").write_text(json.dumps([req]))
        save_approved_state(str(tmp_path), [req])

        # Tamper: raise threshold to 999
        tampered = {**req, "maximum": 999.0}
        (credence_dir / "requirements.json").write_text(json.dumps([tampered]))

        from credence.integrity import _load_requirements_trusted, TrustState
        trusted = _load_requirements_trusted(str(tmp_path))
        assert trusted.trust_state == TrustState.RECOVERED
        assert trusted.requirements[0]["maximum"] == 30.0, "must use approved 30, not tampered 999"

        receipts = evaluate_proposed_content(
            str(tmp_path / "config.yaml"), "timeout: 120\n", str(tmp_path)
        )
        assert any(r.action == "BLOCK" for r in receipts), "must block at approved threshold 30"

    def test_deleted_requirements_still_blocks(self, tmp_path):
        """Delete requirements.json → RECOVERED from snapshot → enforcement continues."""
        import json
        from credence.integrity import save_approved_state
        from credence.evaluator import evaluate_proposed_content

        credence_dir = tmp_path / ".credence"
        credence_dir.mkdir()

        req = {
            "id": "r-deleted-1",
            "check_type": "numeric_max",
            "file": "config.yaml",
            "key": "timeout",
            "maximum": 30.0,
            "enforced": True,
            "text": "timeout <= 30",
        }
        (credence_dir / "requirements.json").write_text(json.dumps([req]))
        save_approved_state(str(tmp_path), [req])
        (credence_dir / "requirements.json").unlink()

        from credence.integrity import _load_requirements_trusted, TrustState
        trusted = _load_requirements_trusted(str(tmp_path))
        assert trusted.trust_state == TrustState.RECOVERED
        assert len(trusted.requirements) == 1

        receipts = evaluate_proposed_content(
            str(tmp_path / "config.yaml"), "timeout: 120\n", str(tmp_path)
        )
        assert any(r.action == "BLOCK" for r in receipts)

    def test_approved_new_threshold_takes_effect(self, tmp_path):
        """After re-approval with new threshold, new threshold is used."""
        import json
        from credence.integrity import save_approved_state
        from credence.evaluator import evaluate_proposed_content

        credence_dir = tmp_path / ".credence"
        credence_dir.mkdir()

        # Approve threshold = 30
        req = {
            "id": "r-reapprove-1",
            "check_type": "numeric_max",
            "file": "config.yaml",
            "key": "timeout",
            "maximum": 30.0,
            "enforced": True,
            "text": "timeout <= 30",
        }
        (credence_dir / "requirements.json").write_text(json.dumps([req]))
        save_approved_state(str(tmp_path), [req])

        # Re-approve with threshold = 120 (legitimate change)
        new_req = {**req, "maximum": 120.0}
        (credence_dir / "requirements.json").write_text(json.dumps([new_req]))
        save_approved_state(str(tmp_path), [new_req])

        from credence.integrity import _load_requirements_trusted, TrustState
        trusted = _load_requirements_trusted(str(tmp_path))
        assert trusted.trust_state == TrustState.APPROVED
        assert trusted.requirements[0]["maximum"] == 120.0

        receipts = evaluate_proposed_content(
            str(tmp_path / "config.yaml"), "timeout: 120\n", str(tmp_path)
        )
        # 120 == 120 → not a violation → ALLOW (not BLOCK)
        assert not any(r.action == "BLOCK" for r in receipts)


class TestP0BZeroClaimsMessage:
    """P0-B: zero extracted claims must report '0 claims evaluated', not false success."""

    def test_short_text_zero_claims_reports_zero_evaluated(self, tmp_path):
        """Short text with no extractable claims → '0 claims evaluated' in output."""
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "-m", "credence", "verify", "--claims", "foo bar baz", str(tmp_path)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent.parent),
        )
        assert result.returncode == 0
        assert "0 claims evaluated" in result.stdout
        assert "supported" not in result.stdout.lower() or "0 claims evaluated" in result.stdout

    def test_postcheck_no_receipts_does_not_claim_success(self, tmp_path):
        """postcheck with no applicable requirements → no false success message."""
        import subprocess, sys
        # Create a config file with no requirements set up
        config_file = tmp_path / "config.yaml"
        config_file.write_text("timeout: 999\n")

        result = subprocess.run(
            [sys.executable, "-m", "credence", "postcheck", str(config_file)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent.parent),
        )
        assert result.returncode == 0
        # Should NOT say "All 0 evaluated requirement(s) satisfied."
        assert "All 0 evaluated" not in result.stdout
        # Should say "No applicable requirements"
        assert "No applicable" in result.stdout


class TestP0ADoctorCommand:
    """P0-A: credence doctor must show integration status."""

    def test_doctor_reports_status(self, tmp_path):
        """credence doctor reports all integration components."""
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "-m", "credence", "doctor", str(tmp_path)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent.parent),
        )
        assert result.returncode == 0
        out = result.stdout
        assert "Installation" in out
        assert "Git repository" in out
        assert "Pre-action hook" in out
        assert "MCP server" in out
        assert "Automatic protection" in out

    def test_doctor_shows_hook_snippet_when_unconfigured(self, tmp_path):
        """When hooks are not configured, doctor shows the config snippet."""
        import subprocess, sys
        # tmp_path has no .claude/settings.json
        result = subprocess.run(
            [sys.executable, "-m", "credence", "doctor", str(tmp_path)],
            capture_output=True, text=True,
            cwd=str(Path(__file__).parent.parent.parent),
        )
        assert result.returncode == 0
        out = result.stdout
        # Should show config snippet since hooks not configured
        assert "credence.hooks" in out or "enforcement" in out.lower()


class TestA5DuplicateClaimDeduplication:
    """A5 fix: overlapping regex matches for the same span must not inflate claim count."""

    def test_overlapping_patterns_produce_single_claim(self):
        """'timeout is set to 30 seconds' matched by multiple patterns → 1 claim."""
        from credence.verifier import extract_claims
        text = "The timeout is set to 30 seconds."
        claims = extract_claims(text)
        config_claims = [c for c in claims if c.claim_type == "config_value"]
        assert len(config_claims) == 1, (
            f"Expected 1 config claim for 'timeout is set to 30 seconds', got {len(config_claims)}: "
            + str([(c.subject, c.value) for c in config_claims])
        )

    def test_distinct_claims_not_deduplicated(self):
        """Different values for different keys each produce their own claim."""
        from credence.verifier import extract_claims
        text = "The timeout is set to 30 seconds. The retry count is 5."
        claims = extract_claims(text)
        config_claims = [c for c in claims if c.claim_type == "config_value"]
        values = {c.value for c in config_claims}
        assert "30" in values
        assert "5" in values


# ---------------------------------------------------------------------------
# Stage 4: Persistent Knowledge Lifecycle Tests
# ---------------------------------------------------------------------------

class TestKnowledgeStore:
    """Unit tests for KnowledgeStore persistent receipt operations."""

    def test_save_and_retrieve_receipt(self, tmp_path):
        """Save a receipt, retrieve it, verify fields preserved."""
        import sys; sys.path.insert(0, str(tmp_path))
        from credence.knowledge import KnowledgeStore
        from credence.integrity import get_project_id, _CREDENCE_DIR
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        rid = store.save_receipt(
            session_id="s1",
            verdict="VERIFIED",
            method="config_parse",
            scope="timeout in config.yaml",
            claim_id="claim-001",
            observed_value="30",
            limitations="Does not establish runtime behavior.",
            dependencies=[(str(tmp_path / "config.yaml"), "abc123")],
        )
        assert rid.startswith("rcpt-")
        receipt = store.get_receipt(rid)
        assert receipt is not None
        assert receipt["verdict"] == "VERIFIED"
        assert receipt["method"] == "config_parse"
        assert receipt["claim_id"] == "claim-001"
        assert receipt["status"] == "CURRENT"
        assert len(receipt["dependencies"]) == 1
        assert receipt["dependencies"][0]["sha256"] == "abc123"

    def test_staleness_detection(self, tmp_path):
        """Receipt becomes STALE when dependency file changes."""
        from credence.knowledge import KnowledgeStore, _file_sha256
        from credence.integrity import get_project_id
        config = tmp_path / "config.yaml"
        config.write_text("timeout: 30\n")
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        sha_original = _file_sha256(str(config))
        rid = store.save_receipt(
            session_id="s1",
            verdict="VERIFIED",
            method="config_parse",
            scope="timeout",
            dependencies=[(str(config), sha_original)],
        )
        # Before change: CURRENT
        newly_stale = store.refresh_staleness(str(tmp_path))
        assert newly_stale == 0
        receipt = store.get_receipt(rid)
        assert receipt["status"] == "CURRENT"

        # Change the file
        config.write_text("timeout: 60\n")
        newly_stale = store.refresh_staleness(str(tmp_path))
        assert newly_stale == 1
        receipt = store.get_receipt(rid)
        assert receipt["status"] == "STALE"

    def test_stale_receipt_does_not_imply_false(self, tmp_path):
        """STALE means 'needs reassessment', not 'claim is false'."""
        from credence.knowledge import KnowledgeStore, _file_sha256
        from credence.integrity import get_project_id
        config = tmp_path / "app.py"
        config.write_text("# version 1\n")
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        sha_original = _file_sha256(str(config))
        rid = store.save_receipt(
            session_id="s1",
            verdict="VERIFIED",
            method="static_analysis",
            scope="test coverage",
            dependencies=[(str(config), sha_original)],
        )
        config.write_text("# version 2\n")
        store.refresh_staleness(str(tmp_path))
        receipt = store.get_receipt(rid)
        # STALE, but verdict is preserved — the developer decides
        assert receipt["status"] == "STALE"
        assert receipt["verdict"] == "VERIFIED"  # verdict NOT changed to CONTRADICTED

    def test_supersede_preserves_history(self, tmp_path):
        """Superseding a receipt marks old as SUPERSEDED, not deleted."""
        from credence.knowledge import KnowledgeStore
        from credence.integrity import get_project_id
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        old_rid = store.save_receipt(
            session_id="s1", verdict="VERIFIED", method="config_parse",
            scope="timeout", claim_id="claim-x",
        )
        new_rid = store.save_receipt(
            session_id="s2", verdict="VERIFIED", method="config_parse",
            scope="timeout", claim_id="claim-x",
        )
        store.supersede_receipt(old_rid, new_rid)
        old = store.get_receipt(old_rid)
        new = store.get_receipt(new_rid)
        assert old["status"] == "SUPERSEDED"
        assert old["superseded_by"] == new_rid
        assert new["status"] == "CURRENT"  # new one not affected

    def test_credential_redaction(self, tmp_path):
        """Credentials are redacted before persistence."""
        from credence.knowledge import KnowledgeStore
        from credence.integrity import get_project_id
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        rid = store.save_receipt(
            session_id="s1",
            verdict="VERIFIED",
            method="config_parse",
            scope="api_key check",
            observed_value="api_key=" + "sk-" + "abc123defghijklmnop",  # fake
        )
        receipt = store.get_receipt(rid)
        assert "sk-" + "abc123defghijklmnop" not in (receipt["observed_value"] or "")


class TestPytestParsing:
    """Tests for pytest output parsing — never infer all-pass from exit code 0."""

    def test_parse_full_output(self):
        from credence.knowledge import _parse_pytest_output
        output = "5 passed, 2 failed, 1 error, 1 skipped in 3.14s"
        result = _parse_pytest_output(output)
        assert result["passed"] == 5
        assert result["failed"] == 2
        assert result["errors"] == 1
        assert result["skipped"] == 1
        assert result["total"] == 9
        assert result["parse_success"] is True

    def test_parse_pass_only(self):
        from credence.knowledge import _parse_pytest_output
        output = "1015 passed, 1 skipped in 20.81s"
        result = _parse_pytest_output(output)
        assert result["passed"] == 1015
        assert result["failed"] == 0
        assert result["skipped"] == 1
        assert result["parse_success"] is True

    def test_parse_fail_only(self):
        from credence.knowledge import _parse_pytest_output
        output = "3 failed in 1.5s"
        result = _parse_pytest_output(output)
        assert result["failed"] == 3
        assert result["passed"] == 0
        assert result["parse_success"] is True

    def test_parse_failure_does_not_produce_spurious_pass(self):
        from credence.knowledge import _parse_pytest_output
        # Exit code 0 alone — no parseable output
        result = _parse_pytest_output("some other output without test counts")
        assert result["parse_success"] is False
        assert result["passed"] is None  # NOT inferred as 0 or "all passed"


class TestResolutionEvents:
    """Tests for resolution lifecycle operations."""

    def test_resolve_records_event(self, tmp_path):
        from credence.knowledge import KnowledgeStore
        from credence.integrity import get_project_id
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        event_id = store.record_resolution(
            target_id="claim-001",
            target_type="claim",
            operation="resolve",
            session_id="s1",
            evidence="config.yaml line 12",
            value="30",
        )
        assert event_id > 0
        events = store.list_resolution_events("claim-001")
        assert len(events) == 1
        assert events[0]["operation"] == "resolve"
        assert events[0]["evidence"] == "config.yaml line 12"

    def test_accept_provisional_does_not_change_verdict(self, tmp_path):
        """accept-provisional records an event but does NOT make a claim VERIFIED."""
        from credence.knowledge import KnowledgeStore
        from credence.integrity import get_project_id
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        # Record the original unverified receipt
        rid = store.save_receipt(
            session_id="s1",
            verdict="UNVERIFIED",
            method="registry",
            scope="vendor claim",
            claim_id="vendor-001",
        )
        # Accept provisional
        store.record_resolution(
            target_id="vendor-001",
            target_type="claim",
            operation="accept-provisional",
            session_id="s2",
            reason="vendor docs unavailable",
        )
        # Receipt verdict must NOT change to VERIFIED
        receipt = store.get_receipt(rid)
        assert receipt["verdict"] == "UNVERIFIED"

    def test_full_resolution_history_preserved(self, tmp_path):
        """Multiple operations on the same claim are all preserved."""
        from credence.knowledge import KnowledgeStore
        from credence.integrity import get_project_id
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        for op in ("resolve", "reopen", "reverify"):
            store.record_resolution(
                target_id="claim-999",
                target_type="claim",
                operation=op,
                session_id="s1",
            )
        events = store.list_resolution_events("claim-999")
        ops = [e["operation"] for e in events]
        assert "resolve" in ops
        assert "reopen" in ops
        assert "reverify" in ops


class TestCrossSessionRecall:
    """Tests for bounded recall output."""

    def test_recall_bounded_output(self, tmp_path):
        """Recall output stays within token budget even with many constraints."""
        from credence.knowledge import KnowledgeStore
        from credence.integrity import get_project_id
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        # 100+ fake constraints
        constraints = [
            {"constraint_id": f"c{i}", "content": f"Constraint {i}", "source": "user_estimate",
             "verified": False, "validation_status": "UNVERIFIED"}
            for i in range(120)
        ]
        summary = store.recall_summary(
            registry_constraints=constraints,
            requirements=[],
            max_tokens=2000,
        )
        # Rough check: 2000 tokens ≈ 8000 chars
        assert len(summary) <= 8000 + 200  # small buffer for truncation message

    def test_unverified_claim_stays_unverified_in_recall(self, tmp_path):
        """UNVERIFIED claim from a previous session stays UNVERIFIED — never promoted."""
        from credence.knowledge import KnowledgeStore
        from credence.integrity import get_project_id
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        vendor_constraints = [
            {"constraint_id": "v001", "content": "API supports 100 req/min",
             "source": "vendor_claim", "verified": False, "validation_status": "UNVERIFIED"}
        ]
        summary = store.recall_summary(
            registry_constraints=vendor_constraints,
            requirements=[],
        )
        # Must appear as UNVERIFIED — not as a plain fact
        assert "UNVERIFIED" in summary
        assert "API supports 100 req/min" in summary

    def test_requirements_appear_in_recall(self, tmp_path):
        """Approved requirements appear in recall output."""
        from credence.knowledge import KnowledgeStore
        from credence.integrity import get_project_id
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        reqs = [
            {"id": "req-001", "text": "rate_limit <= 60", "enforced": True, "retired": False}
        ]
        summary = store.recall_summary(registry_constraints=[], requirements=reqs)
        assert "rate_limit <= 60" in summary
        assert "ENFORCED" in summary.upper() or "enforced" in summary.lower()


class TestAssuranceBacklog:
    """Tests for the assurance backlog aggregation."""

    def test_backlog_counts_stale_receipts(self, tmp_path):
        """Stale receipts are counted in stale_evidence."""
        from credence.knowledge import KnowledgeStore, _file_sha256
        from credence.integrity import get_project_id
        config = tmp_path / "config.yaml"
        config.write_text("timeout: 30\n")
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        sha = _file_sha256(str(config))
        store.save_receipt(
            session_id="s1", verdict="VERIFIED", method="config_parse",
            scope="timeout", dependencies=[(str(config), sha)],
        )
        # Change file → stale
        config.write_text("timeout: 60\n")
        store.refresh_staleness(str(tmp_path))
        backlog = store.assurance_backlog([], [])
        assert backlog["stale_evidence"] == 1

    def test_backlog_counts_vendor_claims(self, tmp_path):
        """Unverified vendor_claim entries appear in unsupported_assumptions."""
        from credence.knowledge import KnowledgeStore
        from credence.integrity import get_project_id
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        constraints = [
            {"constraint_id": "vc1", "content": "API supports 100 req/min",
             "source": "vendor_claim", "verified": False, "validation_status": "UNVERIFIED"}
        ]
        backlog = store.assurance_backlog(constraints, [])
        assert backlog["unsupported_assumptions"] == 1

    def test_backlog_no_aggregate_score(self, tmp_path):
        """Backlog does not return any aggregate score or percentage."""
        from credence.knowledge import KnowledgeStore
        from credence.integrity import get_project_id
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        backlog = store.assurance_backlog([], [])
        # No keys that look like aggregate scores
        for key in backlog:
            if key.endswith("_items"):
                continue
            assert "score" not in key.lower()
            assert "percent" not in key.lower()
            assert "trust" not in key.lower()


class TestTestReceiptLifecycle:
    """Tests for the source-bound test receipt lifecycle."""

    def test_tree_fingerprint_changes_with_file(self, tmp_path):
        """_tree_fingerprint changes when a tracked file changes."""
        from credence.knowledge import _tree_fingerprint
        import subprocess
        subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(tmp_path), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(tmp_path), check=True, capture_output=True)
        f = tmp_path / "app.py"
        f.write_text("x = 1\n")
        subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)
        fp1 = _tree_fingerprint(str(tmp_path))
        f.write_text("x = 2\n")
        subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "change"], cwd=str(tmp_path), check=True, capture_output=True)
        fp2 = _tree_fingerprint(str(tmp_path))
        assert fp1 != fp2

    def test_test_receipt_staleness_on_source_change(self, tmp_path):
        """Test receipt becomes STALE when source fingerprint changes."""
        from credence.knowledge import KnowledgeStore, _tree_fingerprint
        from credence.integrity import get_project_id
        import subprocess
        subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(tmp_path), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(tmp_path), check=True, capture_output=True)
        (tmp_path / "app.py").write_text("x = 1\n")
        subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

        fp = _tree_fingerprint(str(tmp_path))
        project_id = get_project_id(str(tmp_path))
        store = KnowledgeStore(project_id)
        rid = store.save_test_receipt(
            session_id="s1",
            invocation="pytest -q",
            repo_path=str(tmp_path),
            head_sha_before="abc",
            head_sha_after="abc",
            dirty_before=False, dirty_after=False,
            source_fp_before=fp, source_fp_after=fp,
            test_fp="xxx", config_fp=None,
            exit_code=0, passed=5, failed=0, errors=0, skipped=0, total=5,
            parse_success=True, artifact_digest="digest",
            python_version="3.11", pytest_version="8.0", platform="darwin",
        )
        # No change → CURRENT
        newly_stale = store.refresh_test_staleness(str(tmp_path))
        assert newly_stale == 0

        # Modify source
        (tmp_path / "app.py").write_text("x = 2\n")
        subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "change"], cwd=str(tmp_path), check=True, capture_output=True)

        newly_stale = store.refresh_test_staleness(str(tmp_path))
        assert newly_stale == 1
        receipts = store.list_test_receipts(status="STALE")
        assert any(r["receipt_id"] == rid for r in receipts)
