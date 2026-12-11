"""Regression tests for the closure defect register (D1-D6, D8).

Each test was written to fail against the pre-repair code. Every test uses
temporary repositories, a temporary HOME and subprocess environments; no live
Credence state is read or written.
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


def _verified_section(out: str) -> bool:
    """True when `credence verify` printed a VERIFIED section (not UNVERIFIED)."""
    return re.search(r"^\s*VERIFIED \(", out, re.M) is not None


def _git_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=path, check=True)
    return path


def _commit_all(path: Path) -> None:
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "c"], cwd=path, check=True)


def _real_pytest(tmp_path: Path, name: str, src: str, *flags: str) -> subprocess.CompletedProcess:
    d = tmp_path / name
    d.mkdir()
    (d / "test_x.py").write_text(src)
    env = dict(os.environ)
    env.pop("PYTEST_ADDOPTS", None)
    return subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *flags, "test_x.py"],
                          cwd=str(d), capture_output=True, text=True, env=env, timeout=120)


# Real pytest scenarios: source, expected counts (passed, failed, errors, skipped), expected exit code
SCENARIOS = {
    "all_pass": ("def test_a(): pass\ndef test_b(): pass\n", (2, 0, 0, 0), 0),
    "fail_then_pass": ("def test_a(): assert 0\ndef test_b(): pass\ndef test_c(): pass\n", (2, 1, 0, 0), 1),
    "fail_with_warning": ("import warnings\ndef test_a():\n    warnings.warn('w')\n    assert 0\n"
                          "def test_b(): pass\n", (1, 1, 0, 0), 1),
    "fixture_error": ("import pytest\n@pytest.fixture\ndef f(): raise RuntimeError\n"
                      "def test_a(f): pass\ndef test_b(): pass\n", (1, 0, 1, 0), 1),
    "errors_only": ("import pytest\n@pytest.fixture\ndef f(): raise RuntimeError\n"
                    "def test_a(f): pass\n", (0, 0, 1, 0), 1),
    "collection_error": ("import nonexistent_mod_xyz_123\ndef test_a(): pass\n", (0, 0, 1, 0), 2),
    "no_tests": ("x = 1\n", (0, 0, 0, 0), 5),
    "skip_xfail_xpass": ("import pytest\n@pytest.mark.skip\ndef test_s(): pass\n"
                         "@pytest.mark.xfail\ndef test_xf(): assert 0\n"
                         "@pytest.mark.xfail\ndef test_xp(): pass\ndef test_p(): pass\n", (1, 0, 0, 1), 0),
}


# ---------------------------------------------------------------------------
# D1 — order-independent parsing of real pytest output
# ---------------------------------------------------------------------------

class TestD1RealPytestParsing:

    @pytest.mark.parametrize("name", sorted(SCENARIOS))
    @pytest.mark.parametrize("flags", [(), ("-q",)], ids=["default", "quiet"])
    def test_counts_match_real_pytest(self, tmp_path, name, flags):
        from credence.knowledge import _parse_pytest_output
        src, (p, f, e, s), code = SCENARIOS[name]
        r = _real_pytest(tmp_path, name, src, *flags)
        assert r.returncode == code, r.stdout
        parsed = _parse_pytest_output(r.stdout + r.stderr)
        assert parsed["parse_success"], r.stdout
        assert (parsed["passed"], parsed["failed"], parsed["errors"], parsed["skipped"]) == (p, f, e, s), r.stdout

    def test_failed_before_passed_is_counted(self):
        from credence.knowledge import _parse_pytest_output
        parsed = _parse_pytest_output("1 failed, 2 passed in 0.01s\n")
        assert parsed["failed"] == 1 and parsed["passed"] == 2

    def test_long_duration_suffix(self):
        from credence.knowledge import _parse_pytest_output
        parsed = _parse_pytest_output("==== 3 failed, 10 passed, 2 warnings in 75.32s (0:01:15) ====\n")
        assert parsed["parse_success"] and parsed["failed"] == 3 and parsed["passed"] == 10

    def test_unknown_token_is_unparseable(self):
        from credence.knowledge import _parse_pytest_output
        parsed = _parse_pytest_output("2 passed, 1 exploded in 0.01s\n")
        assert parsed["parse_success"] is False

    def test_hand_written_line_still_parses(self):
        from credence.knowledge import _parse_pytest_output
        parsed = _parse_pytest_output("5 passed, 2 failed, 1 error, 1 skipped in 3.14s")
        assert (parsed["passed"], parsed["failed"], parsed["errors"], parsed["skipped"], parsed["total"]) == (5, 2, 1, 1, 9)


class TestD1ReceiptOutcome:

    @pytest.mark.parametrize("exit_code,parse_ok,p,f,e,expected", [
        (0, True, 2, 0, 0, "passed"),
        (1, True, 2, 1, 0, "tests_failed"),
        (1, True, 1, 0, 1, "tests_failed"),
        (1, True, 3, 0, 0, "undetermined"),     # non-zero exit but no failure counted
        (0, True, 2, 1, 0, "undetermined"),     # exit 0 but failures counted
        (0, True, 0, 0, 0, "undetermined"),     # exit 0 with nothing passed
        (5, True, 0, 0, 0, "no_tests"),
        (2, True, 0, 0, 1, "execution_error"),
        (3, False, None, None, None, "execution_error"),
        (4, False, None, None, None, "execution_error"),
        (-2, False, None, None, None, "execution_error"),
        (None, True, 2, 0, 0, "undetermined"),  # no exit code recorded
        (0, False, None, None, None, "undetermined"),
    ])
    def test_outcome_table(self, exit_code, parse_ok, p, f, e, expected):
        from credence.knowledge import receipt_outcome
        outcome, reason = receipt_outcome(exit_code, parse_ok, p, f, e)
        assert outcome == expected
        assert reason


class TestD1CliReceiptToVerdict:
    """Full CLI path: `credence test -- <cmd>` then `credence verify --claims`."""

    @pytest.fixture
    def repo(self, tmp_path):
        repo = _git_repo(tmp_path / "proj")
        (repo / "app.py").write_text("x = 1\n")
        _commit_all(repo)
        return repo

    def _verify(self, repo, home):
        return _cli(["verify", "--claims", "All tests pass."], repo, _env(home)).stdout

    def test_cli_runs_repository_code(self, tmp_path):
        out = subprocess.run([sys.executable, "-c", "import credence; print(credence.__file__)"],
                             env=_env(tmp_path), capture_output=True, text=True, cwd=str(tmp_path)).stdout
        assert Path(out.strip()).resolve().is_relative_to(REPO_ROOT)

    def _write_tests(self, repo, src):
        (repo / "test_x.py").write_text(src)
        _commit_all(repo)

    def test_real_failing_pytest_is_not_verified(self, tmp_path, repo):
        home = tmp_path / "home"; home.mkdir()
        self._write_tests(repo, SCENARIOS["fail_then_pass"][0])
        t = _cli(["test", "--", sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q"], repo, _env(home))
        assert "Exit code:     1" in t.stdout
        assert "Failed:        1" in t.stdout
        out = self._verify(repo, home)
        assert not _verified_section(out), out
        assert "CONTRADICTED (1)" in out, out

    def test_real_passing_pytest_is_verified(self, tmp_path, repo):
        home = tmp_path / "home"; home.mkdir()
        self._write_tests(repo, SCENARIOS["all_pass"][0])
        _cli(["test", "--", sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q"], repo, _env(home))
        out = self._verify(repo, home)
        assert "VERIFIED (1)" in out, out

    def test_real_collection_error_is_not_verified(self, tmp_path, repo):
        home = tmp_path / "home"; home.mkdir()
        self._write_tests(repo, SCENARIOS["collection_error"][0])
        t = _cli(["test", "--", sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q"], repo, _env(home))
        assert "execution_error" in t.stdout, t.stdout
        out = self._verify(repo, home)
        assert not _verified_section(out), out
        assert "UNVERIFIED (1)" in out, out

    def test_nonzero_exit_with_passing_counts_is_not_verified(self, tmp_path, repo):
        home = tmp_path / "home"; home.mkdir()
        code = "import sys; print('3 passed in 0.01s'); sys.exit(1)"
        _cli(["test", "--", sys.executable, "-c", code], repo, _env(home))
        out = self._verify(repo, home)
        assert not _verified_section(out), out
        assert "UNVERIFIED (1)" in out, out

    def test_recall_shows_outcome_of_current_receipt(self, tmp_path, repo):
        home = tmp_path / "home"; home.mkdir()
        self._write_tests(repo, SCENARIOS["collection_error"][0])
        _cli(["test", "--", sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q"], repo, _env(home))
        recall = _cli(["recall"], repo, _env(home)).stdout
        assert "execution_error" in recall, recall

    def test_no_tests_is_not_verified(self, tmp_path, repo):
        home = tmp_path / "home"; home.mkdir()
        self._write_tests(repo, SCENARIOS["no_tests"][0])
        _cli(["test", "--", sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q"], repo, _env(home))
        out = self._verify(repo, home)
        assert not _verified_section(out), out


# ---------------------------------------------------------------------------
# D8 — a non-zero exit does not establish the cause
# ---------------------------------------------------------------------------

F2_RECORDED_TAIL = (
    "FAILED test_requests.py::TestTimeout::test_encoded_methods - requests.exceptions.ConnectionError: "
    "HTTPConnectionPool(host='httpbin.org', port=80): Max retries exceeded "
    "(Caused by NameResolutionError: [Errno -3] Temporary failure in name resolution)\n"
    "1 failed, 142 deselected, 22 warnings in 0.51s\n"
)


class TestD8CauseNotEstablished:

    def test_recorded_f2_summary_parses(self):
        from credence.knowledge import _parse_pytest_output, receipt_outcome
        parsed = _parse_pytest_output(F2_RECORDED_TAIL)
        assert parsed["parse_success"] and parsed["failed"] == 1 and parsed["passed"] == 0
        outcome, _ = receipt_outcome(1, True, parsed["passed"], parsed["failed"], parsed["errors"])
        assert outcome == "tests_failed"

    def test_signatures_are_informational_only(self):
        from credence.knowledge import failure_cause
        cause = failure_cause("tests_failed", F2_RECORDED_TAIL)
        assert cause["cause"] == "undetermined"
        assert any("name resolution" in s.lower() or "connectionerror" in s.lower()
                   for s in cause["environment_signatures"])
        plain = failure_cause("tests_failed", "FAILED t.py::test_a - assert 1 == 2\n1 failed in 0.01s\n")
        assert plain["cause"] == "undetermined" and plain["environment_signatures"] == []

    def test_cli_reports_cause_undetermined(self, tmp_path):
        repo = _git_repo(tmp_path / "proj")
        (repo / "app.py").write_text("x = 1\n")
        _commit_all(repo)
        home = tmp_path / "home"; home.mkdir()
        code = f"import sys; sys.stdout.write({F2_RECORDED_TAIL!r}); sys.exit(1)"
        t = _cli(["test", "--", sys.executable, "-c", code], repo, _env(home))
        assert "Cause:         undetermined" in t.stdout, t.stdout
        assert "does not establish the cause" in t.stdout, t.stdout
        out = _cli(["verify", "--verbose", "--claims", "All tests pass."], repo, _env(home)).stdout
        assert not _verified_section(out), out
        assert "cause" in out.lower(), out


# ---------------------------------------------------------------------------
# D2 — failures, errors, skipped and passed counted once each
# ---------------------------------------------------------------------------

class TestD2XmlCounts:

    def _parse(self, tmp_path, xml):
        from credence.inspect import _parse_pytest_xml
        p = tmp_path / "results.xml"
        p.write_text(xml)
        return _parse_pytest_xml(str(p), None)

    def test_errors_not_double_counted_as_failures(self, tmp_path):
        a = self._parse(tmp_path, '<testsuite tests="2" failures="0" errors="1" skipped="0"/>')
        assert (a.passed, a.failed, a.errors, a.skipped) == (1, 0, 1, 0)

    def test_errors_only_artifact_still_contradicts(self, tmp_path):
        from credence.verifier import Claim
        from credence.inspect import EvidenceSet
        from credence.verifier import verify_claims, VerificationStatus
        a = self._parse(tmp_path, '<testsuite tests="1" failures="0" errors="1" skipped="0"/>')
        a.is_fresh = True
        ev = EvidenceSet(test_artifacts=[a], config_files=[], lockfile_changes=[], benchmark_files=[])
        claim = Claim(text="All tests pass", claim_type="test_pass", subject="tests", value=None,
                      raw_match="All tests pass")
        assert verify_claims([claim], ev)[0].status == VerificationStatus.CONTRADICTED

    def test_nested_suites_not_double_counted(self, tmp_path):
        xml = """<testsuites tests="3" failures="1">
  <testsuite name="outer" tests="3" failures="1" errors="0" skipped="0">
    <testsuite name="inner" tests="3" failures="1" errors="0" skipped="0">
      <testcase name="a"/><testcase name="b"><failure/></testcase><testcase name="c"/>
    </testsuite>
  </testsuite>
</testsuites>"""
        a = self._parse(tmp_path, xml)
        assert (a.passed, a.failed, a.errors, a.skipped) == (2, 1, 0, 0)

    def test_nested_suites_under_testsuite_root(self, tmp_path):
        xml = """<testsuite name="root">
  <testsuite name="a" tests="2" failures="1" errors="0" skipped="0"/>
  <testsuite name="b" tests="3" failures="0" errors="1" skipped="1"/>
</testsuite>"""
        a = self._parse(tmp_path, xml)
        assert (a.passed, a.failed, a.errors, a.skipped) == (2, 1, 1, 1)

    def test_multiple_suites_attribute_only(self, tmp_path):
        xml = """<testsuites>
  <testsuite name="A" tests="4" failures="1" errors="1" skipped="1"/>
  <testsuite name="B" tests="6" failures="0" errors="0" skipped="0"/>
</testsuites>"""
        a = self._parse(tmp_path, xml)
        assert (a.passed, a.failed, a.errors, a.skipped) == (7, 1, 1, 1)

    def test_real_pytest_junitxml_matches_terminal(self, tmp_path):
        src = ("import pytest\n@pytest.fixture\ndef f(): raise RuntimeError\n"
               "def test_err(f): pass\ndef test_fail(): assert 0\n"
               "@pytest.mark.skip\ndef test_skip(): pass\ndef test_ok(): pass\n")
        r = _real_pytest(tmp_path, "jx", src, "-q", "--junitxml=results.xml")
        from credence.knowledge import _parse_pytest_output
        from credence.inspect import _parse_pytest_xml
        t = _parse_pytest_output(r.stdout)
        a = _parse_pytest_xml(str(tmp_path / "jx" / "results.xml"), None)
        assert (a.passed, a.failed, a.errors, a.skipped) == (t["passed"], t["failed"], t["errors"], t["skipped"])
        assert (a.passed, a.failed, a.errors, a.skipped) == (1, 1, 1, 1)


# ---------------------------------------------------------------------------
# D3 / D6 — unbound artifacts are labelled; mtime is never "fresh"; no bare PASS
# ---------------------------------------------------------------------------

class TestD3D6ArtifactLabels:

    @pytest.fixture
    def repo_with_xml(self, tmp_path):
        repo = _git_repo(tmp_path / "proj")
        (repo / "app.py").write_text("x = 1\n")
        _commit_all(repo)
        (repo / "results.xml").write_text('<testsuite tests="0" failures="0" errors="0" skipped="0"/>')
        return repo

    def test_xml_artifact_is_marked_unbound(self, repo_with_xml):
        from credence.inspect import _parse_pytest_xml
        a = _parse_pytest_xml(str(repo_with_xml / "results.xml"), "deadbeef")
        assert a.source_binding == "unbound"

    def test_inspect_never_labels_mtime_as_fresh(self, tmp_path, repo_with_xml):
        home = tmp_path / "home"; home.mkdir()
        out = _cli(["inspect"], repo_with_xml, _env(home)).stdout
        assert "results.xml" in out, out
        assert "[fresh]" not in out, out
        assert "not source-bound" in out, out

    def test_zero_test_artifact_is_not_pass(self, tmp_path, repo_with_xml):
        home = tmp_path / "home"; home.mkdir()
        out = _cli(["inspect"], repo_with_xml, _env(home)).stdout
        line = next(l for l in out.splitlines() if "results.xml" in l)
        assert not re.search(r"\bPASS\b", line), line


# ---------------------------------------------------------------------------
# D5 — a passing recheck is not a violation; unevaluable is not "stale"
# ---------------------------------------------------------------------------

class TestD5RegressionBuckets:

    def _setup(self, tmp_path):
        from credence.requirements import save_requirement, update_verification_sha
        repo = _git_repo(tmp_path / "proj")
        (repo / "config.yaml").write_text("timeout: 25\n")
        _commit_all(repo)
        sha1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo)).decode().strip()
        req_id = save_requirement(str(repo), {"text": "timeout must not exceed 30", "check_type": "numeric_max",
                                              "file": "config.yaml", "key": "timeout", "maximum": 30.0})
        update_verification_sha(str(repo), req_id, sha1)
        (repo / "config.yaml").write_text("timeout: 25\n# updated\n")
        _commit_all(repo)
        return repo

    def test_passing_recheck_is_not_violation(self, tmp_path, credence_home_isolated):
        from credence.regression import regression_report
        from credence.inspect import inspect_repo, EvidenceSet, ConfigFile
        from credence.verifier import VerificationStatus
        repo = self._setup(tmp_path)
        cf = ConfigFile(path="config.yaml", format="yaml", numeric_values={"timeout": 25})
        ev = EvidenceSet(test_artifacts=[], config_files=[cf], lockfile_changes=[], benchmark_files=[])
        rep = regression_report(str(repo), ev, inspect_repo(str(repo)))
        assert not rep.has_violations
        assert rep.newly_stale == []
        assert len(rep.still_verified) == 1
        assert rep.still_verified[0].status == VerificationStatus.VERIFIED
        assert "Re-checked after file changes" in rep.still_verified[0].evidence_detail

    def test_unevaluable_after_change_is_its_own_bucket(self, tmp_path, credence_home_isolated):
        from credence.regression import regression_report
        from credence.inspect import inspect_repo, EvidenceSet
        from credence.verifier import VerificationStatus
        repo = self._setup(tmp_path)
        ev = EvidenceSet(test_artifacts=[], config_files=[], lockfile_changes=[], benchmark_files=[])
        rep = regression_report(str(repo), ev, inspect_repo(str(repo)))
        assert rep.newly_stale == []
        assert len(rep.unevaluable) == 1
        assert rep.unevaluable[0][1].status == VerificationStatus.UNVERIFIED
        assert rep.has_violations  # fail closed: previously verified, now cannot be evaluated

    def test_contradiction_still_violation(self, tmp_path, credence_home_isolated):
        from credence.regression import regression_report
        from credence.inspect import inspect_repo, EvidenceSet, ConfigFile
        repo = self._setup(tmp_path)
        cf = ConfigFile(path="config.yaml", format="yaml", numeric_values={"timeout": 45})
        ev = EvidenceSet(test_artifacts=[], config_files=[cf], lockfile_changes=[], benchmark_files=[])
        rep = regression_report(str(repo), ev, inspect_repo(str(repo)))
        assert rep.has_violations and len(rep.contradicted) == 1


@pytest.fixture
def credence_home_isolated(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home))
    import credence.integrity as integrity
    monkeypatch.setattr(integrity, "_CREDENCE_DIR", home / ".credence" / "projects")
    return home


# ---------------------------------------------------------------------------
# D4 — dead branch removed; behaviour preserved (no behavioural failing test by design)
# ---------------------------------------------------------------------------

class TestD4BehaviourPreserved:
    """D4 is a dead branch (computes values, then `pass`). It has no behaviour to fail, so
    this test pins behaviour and passes both before and after its removal."""

    def test_result_independent_of_prior_sha_and_changed_files(self):
        from credence.requirements import check_requirement
        from credence.inspect import EvidenceSet, ConfigFile, RepoState, ChangedFile
        req = {"id": "r1", "text": "timeout must not exceed 30", "check_type": "numeric_max",
               "file": "config.yaml", "key": "timeout", "maximum": 30.0}
        ev = EvidenceSet(test_artifacts=[], config_files=[ConfigFile(path="config.yaml", format="yaml",
                         numeric_values={"timeout": 25})], lockfile_changes=[], benchmark_files=[])
        base = check_requirement(req, ev, None)
        state = RepoState(repo_path=".", head_sha="b" * 40, parent_sha="a" * 40,
                          changed_files=[ChangedFile(path="config.yaml", status="modified", staged=False)],
                          has_uncommitted=False, single_commit=False)
        moved = check_requirement(dict(req, last_verified_sha="a" * 40), ev, state)
        assert (moved.status, moved.evidence_detail) == (base.status, base.evidence_detail)
