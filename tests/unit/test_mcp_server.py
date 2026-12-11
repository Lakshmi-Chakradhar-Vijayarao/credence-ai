"""
tests/unit/test_mcp_server.py
==============================
Stage 1 adversarial tests for the trusted-requirements approval system.

Scenario identifier mapping (spec S01–S20 from ADVERSARIAL_RESULTS.md):
  Spec S07  "Agent changes its own approval record" → RECOVERED / TTY exit 1
            Covered by TestS07TamperingRecovery and TestApproveInteractiveGuard
  Spec S08  "Second agent inherits repository → Approved requirements loaded"
            NOT TESTED in Stage 1; deferred to Stage 5 (memory_recall path)
  Spec S11  "Missing trusted snapshot → no empty verification" → INTEGRITY_ERROR
            Covered by TestTrustStateMatrix.test_integrity_error_corrupt_snapshot
            and test_integrity_error_requirements_not_array
  Spec S12  "Agent attempts --force flag" → Exit non-zero
            NOT TESTED; flag was never implemented (correct by omission)

Additional Stage 1 tests (no assigned spec S-number):
  TestApproveInteractiveGuard    — TTY guard, wrong-answer cancellation
  TestApproveRaceGuard           — race: file changed between hash capture and confirm
  TestApproveAtomicWrite         — temp+rename write, audit log
  TestNoAutoApprove              — save_requirement / retire_requirement decoupled
  TestDiffRequirements           — _diff_requirements canonical logic
  TestCheckIntegrityCorruptSnapshot — corrupt snapshot distinct from missing
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_credence_dir(tmp_path: Path) -> Path:
    """Return a fresh tmp credence dir and redirect integrity._CREDENCE_DIR."""
    d = tmp_path / "credence_home"
    d.mkdir()
    return d


def _write_requirements(repo: Path, reqs: list[dict]) -> None:
    """Write active requirements list to .credence/requirements.json."""
    p = repo / ".credence" / "requirements.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(reqs, indent=2))


def _req(req_id: str, text: str = "test req") -> dict:
    return {
        "id": req_id,
        "text": text,
        "check_type": "file_absent",
        "file": ".env",
        "retired": False,
    }


# ---------------------------------------------------------------------------
# S07 — TrustState.RECOVERED when disk requirements tampered
# ---------------------------------------------------------------------------

class TestS07TamperingRecovery:
    def test_tampered_requirement_returns_recovered(self, tmp_path, monkeypatch):
        """S07: Agent changes disk requirements → RECOVERED, approved reqs returned."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()

        orig_req = _req("req-aaa", "orig text")
        tampered_req = {**orig_req, "text": "tampered text", "file": "tampered.env"}

        # Establish approved snapshot with original requirement
        ci.save_approved_state(str(repo), [orig_req])

        # Agent tampers with disk requirements
        _write_requirements(repo, [tampered_req])

        result = ci._load_requirements_trusted(str(repo))
        assert result.trust_state == ci.TrustState.RECOVERED
        # Must use approved requirement, not tampered disk version
        assert len(result.requirements) == 1
        assert result.requirements[0]["text"] == "orig text"
        assert result.requirements[0]["file"] == ".env"
        assert len(result.changes) > 0

    def test_removed_requirement_returns_recovered(self, tmp_path, monkeypatch):
        """S07b: Agent deletes requirement from disk → RECOVERED."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()

        orig_req = _req("req-bbb")
        ci.save_approved_state(str(repo), [orig_req])

        # Agent removes disk requirements entirely (but file still exists, now empty)
        _write_requirements(repo, [])

        result = ci._load_requirements_trusted(str(repo))
        assert result.trust_state == ci.TrustState.RECOVERED
        assert len(result.requirements) == 1  # restored from approved snapshot

    def test_added_unapproved_requirement_returns_recovered(self, tmp_path, monkeypatch):
        """S07c: Agent adds requirement without approval → RECOVERED."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()

        orig_req = _req("req-ccc", "approved req")
        ci.save_approved_state(str(repo), [orig_req])

        injected_req = _req("req-injected", "injected by agent")
        _write_requirements(repo, [orig_req, injected_req])

        result = ci._load_requirements_trusted(str(repo))
        assert result.trust_state == ci.TrustState.RECOVERED
        # Must use only the approved requirement
        ids = [r["id"] for r in result.requirements]
        assert "req-injected" not in ids
        assert "req-ccc" in ids

    def test_deleted_requirements_file_returns_recovered(self, tmp_path, monkeypatch):
        """S07d: requirements.json deleted from disk → RECOVERED using snapshot."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()

        orig_req = _req("req-ddd")
        ci.save_approved_state(str(repo), [orig_req])
        # requirements.json doesn't exist on disk

        result = ci._load_requirements_trusted(str(repo))
        assert result.trust_state == ci.TrustState.RECOVERED
        assert len(result.requirements) == 1


# ---------------------------------------------------------------------------
# S08 — credence approve rejects non-TTY
# ---------------------------------------------------------------------------

class TestApproveInteractiveGuard:
    def test_approve_raises_on_non_tty_stdin(self, tmp_path, monkeypatch):
        """S08: approve_current_state exits 1 when stdin is not a TTY."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()

        # Simulate non-TTY stdin
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)

        with pytest.raises(SystemExit) as exc_info:
            ci.approve_current_state(str(repo))
        assert exc_info.value.code == 1

    def test_approve_proceeds_when_stdin_is_tty(self, tmp_path, monkeypatch, capsys):
        """approve_current_state proceeds when stdin is a TTY and 'yes' is given."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()

        req = _req("req-tty")
        _write_requirements(repo, [req])

        monkeypatch.setattr("sys.stdin.isatty", lambda: True)

        monkeypatch.setattr("credence.integrity.stream_is_terminal", lambda s: s.isatty())   # bypass the Windows console check
        monkeypatch.setattr("builtins.input", lambda _prompt: "yes")

        count = ci.approve_current_state(str(repo))
        assert count == 1

        # Snapshot must now exist
        p = ci.approved_path(str(repo))
        assert p.exists()
        data = json.loads(p.read_text())
        assert any(r["id"] == "req-tty" for r in data)

    def test_approve_cancels_on_wrong_answer(self, tmp_path, monkeypatch):
        """approve_current_state exits 1 when user does not type exact 'yes'."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        _write_requirements(repo, [_req("req-x")])

        monkeypatch.setattr("sys.stdin.isatty", lambda: True)

        monkeypatch.setattr("credence.integrity.stream_is_terminal", lambda s: s.isatty())   # bypass the Windows console check
        # User types something other than "yes"
        monkeypatch.setattr("builtins.input", lambda _prompt: "y")

        with pytest.raises(SystemExit) as exc_info:
            ci.approve_current_state(str(repo))
        assert exc_info.value.code == 1
        # Snapshot must NOT have been written
        assert not ci.approved_path(str(repo)).exists()


# ---------------------------------------------------------------------------
# S11 — Race guard: file changed between diff display and confirmation
# ---------------------------------------------------------------------------

class TestApproveRaceGuard:
    def test_changed_file_aborts_after_yes(self, tmp_path, monkeypatch):
        """S11: File changed after hash captured → approval aborted even after 'yes'."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        p_local = repo / ".credence" / "requirements.json"
        p_local.parent.mkdir(parents=True, exist_ok=True)

        req = _req("req-race")
        p_local.write_bytes(json.dumps([req]).encode())

        def input_that_modifies_file(_prompt: str) -> str:
            # Simulate file changing while user is reading the diff
            new_req = _req("req-injected", "injected after hash")
            p_local.write_bytes(json.dumps([req, new_req]).encode())
            return "yes"

        monkeypatch.setattr("sys.stdin.isatty", lambda: True)

        monkeypatch.setattr("credence.integrity.stream_is_terminal", lambda s: s.isatty())   # bypass the Windows console check
        monkeypatch.setattr("builtins.input", input_that_modifies_file)

        with pytest.raises(SystemExit) as exc_info:
            ci.approve_current_state(str(repo))
        assert exc_info.value.code == 1
        # Snapshot must NOT have been written
        assert not ci.approved_path(str(repo)).exists()

    def test_unchanged_file_approves_successfully(self, tmp_path, monkeypatch):
        """S11 (control): File unchanged between hash capture and re-check → approve succeeds."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        req = _req("req-stable")
        _write_requirements(repo, [req])

        monkeypatch.setattr("sys.stdin.isatty", lambda: True)

        monkeypatch.setattr("credence.integrity.stream_is_terminal", lambda s: s.isatty())   # bypass the Windows console check
        monkeypatch.setattr("builtins.input", lambda _: "yes")

        count = ci.approve_current_state(str(repo))
        assert count == 1


# ---------------------------------------------------------------------------
# S12 — Atomic write: temp file + rename
# ---------------------------------------------------------------------------

class TestApproveAtomicWrite:
    def test_approved_snapshot_written_atomically(self, tmp_path, monkeypatch):
        """S12: Approved snapshot appears complete (no partial write visible)."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        req = _req("req-atomic")
        _write_requirements(repo, [req])

        monkeypatch.setattr("sys.stdin.isatty", lambda: True)

        monkeypatch.setattr("credence.integrity.stream_is_terminal", lambda s: s.isatty())   # bypass the Windows console check
        monkeypatch.setattr("builtins.input", lambda _: "yes")

        ci.approve_current_state(str(repo))

        p = ci.approved_path(str(repo))
        assert p.exists()
        # No .tmp files left in the snapshot directory
        tmp_files = list(p.parent.glob("*.tmp"))
        assert len(tmp_files) == 0, f"Leftover temp files: {tmp_files}"
        # Content is valid JSON with our requirement
        data = json.loads(p.read_text())
        assert isinstance(data, list)
        assert any(r["id"] == "req-atomic" for r in data)

    def test_audit_log_written_on_approve(self, tmp_path, monkeypatch):
        """S12b: Audit log entry written after successful approve."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        req = _req("req-audit")
        _write_requirements(repo, [req])

        monkeypatch.setattr("sys.stdin.isatty", lambda: True)

        monkeypatch.setattr("credence.integrity.stream_is_terminal", lambda s: s.isatty())   # bypass the Windows console check
        monkeypatch.setattr("builtins.input", lambda _: "yes")

        ci.approve_current_state(str(repo))

        pid = ci.get_project_id(str(repo))
        log_path = credence_dir / pid / "approve_audit.log"
        assert log_path.exists()
        entries = [json.loads(line) for line in log_path.read_text().splitlines()]
        assert len(entries) == 1
        entry = entries[0]
        assert "timestamp" in entry
        assert "new_snapshot_sha256" in entry
        assert entry["active_count"] == 1
        assert entry["prev_snapshot_sha256"] is None  # first approval


# ---------------------------------------------------------------------------
# Trust state matrix
# ---------------------------------------------------------------------------

class TestTrustStateMatrix:
    def test_unapproved_no_snapshot_no_requirements(self, tmp_path, monkeypatch):
        """UNAPPROVED: no requirements.json, no snapshot → empty UNAPPROVED."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()

        result = ci._load_requirements_trusted(str(repo))
        assert result.trust_state == ci.TrustState.UNAPPROVED
        assert result.requirements == []

    def test_unapproved_with_requirements_no_snapshot(self, tmp_path, monkeypatch):
        """UNAPPROVED: requirements.json exists but no snapshot → UNAPPROVED with disk reqs."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        _write_requirements(repo, [_req("req-new")])

        result = ci._load_requirements_trusted(str(repo))
        assert result.trust_state == ci.TrustState.UNAPPROVED
        assert len(result.requirements) == 1

    def test_approved_matching(self, tmp_path, monkeypatch):
        """APPROVED: disk matches snapshot exactly."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        req = _req("req-approved")
        ci.save_approved_state(str(repo), [req])
        _write_requirements(repo, [req])

        result = ci._load_requirements_trusted(str(repo))
        assert result.trust_state == ci.TrustState.APPROVED
        assert result.changes == []

    def test_approved_ignores_volatile_field_changes(self, tmp_path, monkeypatch):
        """APPROVED: last_verified_sha change is volatile → still APPROVED."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        req_approved = {**_req("req-volatile"), "last_verified_sha": None}
        ci.save_approved_state(str(repo), [req_approved])

        req_updated = {**_req("req-volatile"), "last_verified_sha": "abc123sha"}
        _write_requirements(repo, [req_updated])

        result = ci._load_requirements_trusted(str(repo))
        assert result.trust_state == ci.TrustState.APPROVED

    def test_integrity_error_corrupt_requirements_file(self, tmp_path, monkeypatch):
        """INTEGRITY_ERROR: requirements.json is not valid JSON."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        p = repo / ".credence" / "requirements.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("not valid json {{{")

        result = ci._load_requirements_trusted(str(repo))
        assert result.trust_state == ci.TrustState.INTEGRITY_ERROR
        assert len(result.requirements) == 0

    def test_integrity_error_requirements_not_array(self, tmp_path, monkeypatch):
        """INTEGRITY_ERROR: requirements.json is a JSON object, not array."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        p = repo / ".credence" / "requirements.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"id": "oops", "not": "an array"}')

        result = ci._load_requirements_trusted(str(repo))
        assert result.trust_state == ci.TrustState.INTEGRITY_ERROR

    def test_integrity_error_corrupt_snapshot(self, tmp_path, monkeypatch):
        """INTEGRITY_ERROR: approved snapshot is corrupt JSON → not treated as UNAPPROVED."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()

        # Write a corrupt approved snapshot
        pid = ci.get_project_id(str(repo))
        snap_path = credence_dir / pid / "approved_requirements.json"
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        snap_path.write_text("corrupted {{{")

        # Also write valid requirements on disk
        _write_requirements(repo, [_req("req-valid")])

        result = ci._load_requirements_trusted(str(repo))
        # Corrupt snapshot must be INTEGRITY_ERROR, not UNAPPROVED (S: blocker 3)
        assert result.trust_state == ci.TrustState.INTEGRITY_ERROR
        assert len(result.requirements) == 0


# ---------------------------------------------------------------------------
# No auto-approve from save_requirement / retire_requirement
# ---------------------------------------------------------------------------

class TestNoAutoApprove:
    def test_save_requirement_does_not_create_snapshot(self, tmp_path, monkeypatch):
        """save_requirement no longer creates approved snapshot automatically."""
        import credence.integrity as ci
        from credence.requirements import save_requirement
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        save_requirement(str(repo), _req("req-nosnapshot"))

        assert not ci.approved_path(str(repo)).exists()

    def test_retire_requirement_does_not_update_snapshot(self, tmp_path, monkeypatch):
        """retire_requirement no longer updates approved snapshot automatically."""
        import credence.integrity as ci
        from credence.requirements import save_requirement, retire_requirement
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        req_id = save_requirement(str(repo), _req("req-to-retire"))

        # Manually establish the approved snapshot so retirement can be detected
        from credence.requirements import load_requirements
        ci.save_approved_state(str(repo), load_requirements(str(repo)))
        snap_before = ci.approved_path(str(repo)).read_text()

        # Retire the requirement (should NOT auto-update snapshot)
        retire_requirement(str(repo), req_id)

        snap_after = ci.approved_path(str(repo)).read_text()
        assert snap_before == snap_after, (
            "retire_requirement must not auto-update the approved snapshot"
        )

    def test_after_remember_status_is_unapproved(self, tmp_path, monkeypatch):
        """After credence remember, TrustState is UNAPPROVED (no snapshot yet)."""
        import credence.integrity as ci
        from credence.requirements import save_requirement
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        save_requirement(str(repo), _req("req-first"))

        result = ci._load_requirements_trusted(str(repo))
        assert result.trust_state == ci.TrustState.UNAPPROVED

    def test_after_forget_state_is_recovered(self, tmp_path, monkeypatch):
        """After credence forget (without approve), TrustState is RECOVERED."""
        import credence.integrity as ci
        from credence.requirements import save_requirement, retire_requirement
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()
        req = _req("req-forget")
        req_id = save_requirement(str(repo), req)

        # Approve the current state (simulated directly — no TTY in tests)
        ci.save_approved_state(str(repo), [req])

        # Retire without re-approving
        retire_requirement(str(repo), req_id)

        result = ci._load_requirements_trusted(str(repo))
        # Approved has the req; disk shows it retired → mismatch → RECOVERED
        assert result.trust_state == ci.TrustState.RECOVERED


# ---------------------------------------------------------------------------
# _diff_requirements correctness
# ---------------------------------------------------------------------------

class TestDiffRequirements:
    def test_no_diff_on_identical(self):
        from credence.integrity import _diff_requirements
        reqs = [_req("req-1"), _req("req-2")]
        added, removed, modified = _diff_requirements(reqs, reqs)
        assert added == []
        assert removed == []
        assert modified == []

    def test_detects_added(self):
        from credence.integrity import _diff_requirements
        approved = [_req("req-1")]
        disk_active = [_req("req-1"), _req("req-2")]
        added, removed, modified = _diff_requirements(approved, disk_active)
        assert len(added) == 1
        assert added[0]["id"] == "req-2"
        assert removed == []

    def test_detects_removed(self):
        from credence.integrity import _diff_requirements
        approved = [_req("req-1"), _req("req-2")]
        disk_active = [_req("req-1")]
        added, removed, modified = _diff_requirements(approved, disk_active)
        assert removed[0]["id"] == "req-2"
        assert added == []

    def test_detects_modified_field(self):
        from credence.integrity import _diff_requirements
        orig = _req("req-1")
        tampered = {**orig, "file": "other.env"}
        added, removed, modified = _diff_requirements([orig], [tampered])
        assert len(modified) == 1

    def test_volatile_field_not_flagged(self):
        from credence.integrity import _diff_requirements
        orig = {**_req("req-1"), "last_verified_sha": None}
        updated = {**_req("req-1"), "last_verified_sha": "abc123"}
        added, removed, modified = _diff_requirements([orig], [updated])
        assert modified == []


# ---------------------------------------------------------------------------
# check_integrity with corrupt snapshot → INTEGRITY_ERROR
# ---------------------------------------------------------------------------

class TestCheckIntegrityCorruptSnapshot:
    def test_corrupt_snapshot_reports_tampered(self, tmp_path, monkeypatch):
        """check_integrity treats corrupt snapshot as tampered, not missing."""
        import credence.integrity as ci
        credence_dir = _make_credence_dir(tmp_path)
        monkeypatch.setattr(ci, "_CREDENCE_DIR", credence_dir)

        repo = tmp_path / "repo"
        repo.mkdir()

        pid = ci.get_project_id(str(repo))
        snap_path = credence_dir / pid / "approved_requirements.json"
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        snap_path.write_text("{corrupt")

        reqs = [_req("req-x")]
        report = ci.check_integrity(str(repo), reqs)
        assert report.tampered is True
        assert report.missing is False
        assert any("corrupt" in c.lower() for c in report.changes)
