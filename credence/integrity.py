"""
credence/integrity.py
=====================
Requirement integrity: approved-reference mechanism that detects unauthorized
modifications to the requirement registry.

The core problem: .credence/requirements.json lives in the project directory
where the coding agent operates. Without a separate reference, the agent can
modify or delete requirements silently and verification will use the tampered
version.

Design
------
The human developer approves a requirements snapshot via `credence approve`
(interactive, TTY-gated). The snapshot is written to
~/.credence/projects/<project-id>/approved_requirements.json — outside the
project directory, so a typical coding agent can't modify it.

At verification time, `_load_requirements_trusted()` reads requirements.json
exactly once, checks integrity, and returns a TrustedRequirements with an
explicit TrustState. Consumers must branch on trust_state before acting.

Trust states
------------
APPROVED       — disk matches approved snapshot; use disk requirements
UNAPPROVED     — no approved snapshot yet (first use); advisory only
RECOVERED      — tampering detected; approved snapshot used instead
INTEGRITY_ERROR — requirements.json or approved snapshot unreadable/corrupt

Approval protocol
-----------------
1. TTY check — refuses to run non-interactively (prevents agent invocation)
2. Read disk bytes ONCE and hash them immediately (h_shown)
3. Parse bytes and show diff vs current approved snapshot
4. Require exact "yes" from the user
5. Re-read disk bytes and re-hash — abort if hash differs from h_shown
6. Write approved snapshot from the shown data (not the second read)
   using temp file + fsync + os.replace for atomicity
7. Append audit record to approve_audit.log

Threat model
------------
- Protected against: agent with write access only to the project directory
- NOT protected against: agent with write access to the user's home directory
- Document this explicitly — do not claim tamper-proof protection

Public API
----------
    get_project_id(repo_path)                    → str
    approved_path(repo_path)                     → Path
    save_approved_state(repo_path, all_reqs)     → None   (kept for direct tests)
    load_approved_state(repo_path)               → list[dict] | None
    check_integrity(repo_path, disk_reqs)        → IntegrityReport
    _load_requirements_trusted(repo_path)        → TrustedRequirements
    approve_current_state(repo_path)             → int   (interactive; sys.exit on failure)
    TrustState                                   (enum)
    TrustedRequirements                          (dataclass)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional


from credence._resolve import credence_home as _credence_home

_CREDENCE_DIR = _credence_home() / "projects"

_VOLATILE_FIELDS = frozenset({
    "last_verified_sha",
    "created_at",
    "retired_at",
    "retired",
})


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class TrustState(str, Enum):
    APPROVED        = "approved"         # disk matches approved snapshot
    UNAPPROVED      = "unapproved"       # no approved snapshot yet (first use)
    RECOVERED       = "recovered"        # tampering detected; approved used
    INTEGRITY_ERROR = "integrity_error"  # file unreadable or corrupt


@dataclass
class TrustedRequirements:
    requirements: list[dict]   # active requirements to use for verification
    trust_state: TrustState    # epistemic status of these requirements
    changes: list[str]         # human-readable diff (empty when APPROVED)


@dataclass
class IntegrityReport:
    tampered: bool          # on-disk requirements differ from approved snapshot
    missing: bool           # no approved snapshot exists yet (first use or removed)
    changes: list[str]      # human-readable description of each change detected
    severity: str           # "none" | "low" | "high"

    @property
    def clean(self) -> bool:
        return not self.tampered and not self.missing


# ---------------------------------------------------------------------------
# Project identity
# ---------------------------------------------------------------------------

def get_project_id(repo_path: str) -> str:
    """
    Stable identifier for this project, based on the resolved absolute path.

    Uses first 12 hex chars of SHA256 — collision-free for any realistic number
    of projects on a single machine.
    """
    resolved = str(Path(repo_path).resolve())
    return hashlib.sha256(resolved.encode()).hexdigest()[:12]


def approved_path(repo_path: str) -> Path:
    """Return the path to the approved requirements snapshot for this project."""
    pid = get_project_id(repo_path)
    return _CREDENCE_DIR / pid / "approved_requirements.json"


# ---------------------------------------------------------------------------
# Diff helpers
# ---------------------------------------------------------------------------

def _canonical(entry: dict) -> dict:
    """Fields used for integrity comparison — excludes volatile fields."""
    return {k: v for k, v in entry.items() if k not in _VOLATILE_FIELDS}


def _diff_requirements(
    approved: list[dict],
    disk_active: list[dict],
) -> tuple[list[dict], list[dict], list[tuple[dict, dict]]]:
    """
    Compare approved snapshot vs current active requirements.

    Returns (added, removed, modified) where:
    - added: entries in disk_active not in approved
    - removed: entries in approved not in disk_active
    - modified: (disk_req, approved_req) pairs where canonical fields differ
    """
    approved_index = {r["id"]: r for r in approved}
    disk_index = {r["id"]: r for r in disk_active}

    added = [r for rid, r in disk_index.items() if rid not in approved_index]
    removed = [r for rid, r in approved_index.items() if rid not in disk_index]
    modified = [
        (disk_req, approved_index[rid])
        for rid, disk_req in disk_index.items()
        if rid in approved_index
        and _canonical(disk_req) != _canonical(approved_index[rid])
    ]
    return added, removed, modified


def _format_diff_changes(
    added: list[dict],
    removed: list[dict],
    modified: list[tuple[dict, dict]],
) -> list[str]:
    """Format diff tuples into human-readable change descriptions."""
    changes: list[str] = []
    for req in removed:
        changes.append(f"Removed: '{req.get('text', req.get('id', '?'))}'")
    for req in added:
        changes.append(f"Added without approval: '{req.get('text', req.get('id', '?'))}'")
    for disk_req, appr_req in modified:
        can_disk = _canonical(disk_req)
        can_appr = _canonical(appr_req)
        all_keys = sorted(set(can_disk.keys()) | set(can_appr.keys()))
        label = disk_req.get("text", disk_req.get("id", "?"))
        for field_name in all_keys:
            if can_disk.get(field_name) != can_appr.get(field_name):
                changes.append(
                    f"Modified '{label}': field '{field_name}' changed from "
                    f"{can_appr.get(field_name)!r} to {can_disk.get(field_name)!r}"
                )
    return changes


# ---------------------------------------------------------------------------
# Snapshot I/O — distinguish missing vs corrupt
# ---------------------------------------------------------------------------

def _snapshot_status(
    repo_path: str,
) -> tuple[str, Optional[list[dict]], str]:
    """
    Read the approved snapshot with explicit status.

    Returns one of:
        ("missing", None, "")            — no snapshot file
        ("ok",      list[dict], "")       — valid snapshot
        ("corrupt", None, error_message) — file exists but invalid
    """
    p = approved_path(repo_path)
    if not p.exists():
        return "missing", None, ""
    try:
        with open(p) as f:
            data = json.load(f)
        if not isinstance(data, list):
            return "corrupt", None, "snapshot is not a JSON array"
        for entry in data:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                return "corrupt", None, "snapshot contains entries without a string 'id'"
        return "ok", data, ""
    except json.JSONDecodeError as e:
        return "corrupt", None, f"JSON parse error: {e}"
    except OSError as e:
        return "corrupt", None, f"I/O error: {e}"


# ---------------------------------------------------------------------------
# Approved-state persistence (kept for direct use by tests and older callers)
# ---------------------------------------------------------------------------

def save_approved_state(repo_path: str, all_reqs: list[dict]) -> None:
    """
    Persist the current active requirements as the approved reference.

    NOTE: Since Stage 1, `credence approve` is the only sanctioned path to
    update the approved snapshot for normal use. This function is kept for
    tests that set up integrity fixtures directly.
    """
    p = approved_path(repo_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    active = [r for r in all_reqs if not r.get("retired", False)]
    with open(p, "w") as f:
        json.dump(active, f, indent=2)


def load_approved_state(repo_path: str) -> Optional[list[dict]]:
    """
    Load the approved requirements snapshot.

    Returns None if no snapshot exists OR if it is unreadable.
    For callers that need to distinguish missing from corrupt, use
    _snapshot_status() instead.
    """
    _status, data, _err = _snapshot_status(repo_path)
    return data  # None for both "missing" and "corrupt"


# ---------------------------------------------------------------------------
# Integrity check (lower-level; used in tests and check_integrity callers)
# ---------------------------------------------------------------------------

def check_integrity(repo_path: str, disk_reqs: list[dict]) -> IntegrityReport:
    """
    Compare on-disk requirements against the approved snapshot.

    Returns an IntegrityReport describing any discrepancies. The caller
    should use the APPROVED requirements for verification, not the disk
    version, when tampering is detected.
    """
    snap_status, approved, snap_error = _snapshot_status(repo_path)

    if snap_status == "missing":
        return IntegrityReport(
            tampered=False, missing=True,
            changes=["No approved snapshot — run `credence approve` to establish a baseline."],
            severity="low",
        )

    if snap_status == "corrupt":
        return IntegrityReport(
            tampered=True, missing=False,
            changes=[f"Approved snapshot corrupt: {snap_error}"],
            severity="high",
        )

    disk_active = [r for r in disk_reqs if not r.get("retired", False)]
    added, removed, modified = _diff_requirements(approved, disk_active)

    if not added and not removed and not modified:
        return IntegrityReport(tampered=False, missing=False, changes=[], severity="none")

    changes = _format_diff_changes(added, removed, modified)
    return IntegrityReport(tampered=True, missing=False, changes=changes, severity="high")


# ---------------------------------------------------------------------------
# Trusted requirements loader — reads disk ONCE, returns TrustState
# ---------------------------------------------------------------------------

def _load_requirements_trusted(repo_path: str) -> TrustedRequirements:
    """
    Read requirements exactly once, check integrity, return TrustState.

    Callers MUST branch on trust_state before proceeding:
    - INTEGRITY_ERROR → abort with error; never fall through to "No requirements"
    - RECOVERED       → warn user; use returned requirements (approved, not disk)
    - UNAPPROVED      → advisory; use returned requirements (disk)
    - APPROVED        → proceed normally

    The snapshot is loaded exactly once to avoid TOCTOU and double-read issues.
    """
    p_local = Path(repo_path) / ".credence" / "requirements.json"

    # Load snapshot once up front
    snap_status, approved, snap_error = _snapshot_status(repo_path)

    # Case 1: requirements.json absent from project directory
    if not p_local.exists():
        if snap_status == "missing":
            return TrustedRequirements(
                requirements=[], trust_state=TrustState.UNAPPROVED, changes=[],
            )
        if snap_status == "corrupt":
            return TrustedRequirements(
                requirements=[], trust_state=TrustState.INTEGRITY_ERROR,
                changes=[f"Approved snapshot corrupt: {snap_error}"],
            )
        # Snapshot exists but disk file gone → tampering
        active_approved = [r for r in approved if not r.get("retired", False)]  # type: ignore[union-attr]
        return TrustedRequirements(
            requirements=active_approved,
            trust_state=TrustState.RECOVERED,
            changes=["requirements.json deleted from project; using approved snapshot"],
        )

    # Case 2: requirements.json exists on disk — read once
    try:
        with open(p_local, "rb") as f:
            disk_bytes = f.read()
        disk_data = json.loads(disk_bytes)
    except (json.JSONDecodeError, OSError, ValueError) as e:
        return TrustedRequirements(
            requirements=[], trust_state=TrustState.INTEGRITY_ERROR,
            changes=[f"Cannot read requirements.json: {e}"],
        )

    # Validate shape
    if not isinstance(disk_data, list):
        return TrustedRequirements(
            requirements=[], trust_state=TrustState.INTEGRITY_ERROR,
            changes=["requirements.json is not a JSON array"],
        )
    for entry in disk_data:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            return TrustedRequirements(
                requirements=[], trust_state=TrustState.INTEGRITY_ERROR,
                changes=["requirements.json contains entries without a string 'id'"],
            )

    disk_active = [r for r in disk_data if not r.get("retired", False)]

    # No snapshot yet → UNAPPROVED (first use — not an error)
    if snap_status == "missing":
        return TrustedRequirements(
            requirements=disk_active, trust_state=TrustState.UNAPPROVED,
            changes=["No approved snapshot — run `credence approve` to establish a baseline."],
        )

    # Corrupt snapshot → INTEGRITY_ERROR
    if snap_status == "corrupt":
        return TrustedRequirements(
            requirements=[], trust_state=TrustState.INTEGRITY_ERROR,
            changes=[f"Approved snapshot corrupt: {snap_error}"],
        )

    # Compare disk vs approved (snapshot already loaded above, no second read)
    added, removed, modified = _diff_requirements(approved, disk_active)  # type: ignore[arg-type]

    if not added and not removed and not modified:
        return TrustedRequirements(
            requirements=disk_active, trust_state=TrustState.APPROVED, changes=[],
        )

    # Tampering detected → use approved requirements, not tampered disk version
    changes = _format_diff_changes(added, removed, modified)
    active_approved = [r for r in approved if not r.get("retired", False)]  # type: ignore[union-attr]
    return TrustedRequirements(
        requirements=active_approved,
        trust_state=TrustState.RECOVERED,
        changes=changes,
    )


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------

def _write_audit_log(
    repo_path: str,
    prev_snapshot_sha256: Optional[str],
    new_snapshot_sha256: str,
    active_count: int,
) -> None:
    """Append an approval event to the audit log."""
    pid = get_project_id(repo_path)
    log_path = _CREDENCE_DIR / pid / "approve_audit.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prev_snapshot_sha256": prev_snapshot_sha256,
        "new_snapshot_sha256": new_snapshot_sha256,
        "active_count": active_count,
    }
    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# Interactive approve (CLI-only; never exposed via MCP)
# ---------------------------------------------------------------------------

def stream_is_terminal(stream) -> bool:
    """True only for a real interactive terminal.

    On Windows, isatty() is also True for the NUL device (a character device), so an
    automated caller with stdin redirected from NUL would pass a plain isatty() check.
    There, also require that the handle is a console (GetConsoleMode succeeds)."""
    try:
        if not stream.isatty():
            return False
    except Exception:
        return False
    if os.name != "nt":
        return True
    try:
        import ctypes
        import msvcrt
        handle = msvcrt.get_osfhandle(stream.fileno())
        mode = ctypes.c_uint32()
        return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
    except Exception:
        return False


def approve_current_state(repo_path: str) -> int:
    """
    Interactively approve the current on-disk requirements as the new reference.

    Protocol:
    1. TTY check — exits 1 if stdin is not a terminal (prevents agent invocation)
    2. Read requirements.json bytes ONCE and hash them immediately (h_shown)
    3. Show diff vs current approved snapshot
    4. Require exact "yes" to proceed
    5. Re-read requirements.json and re-hash — abort if hash differs (race guard)
    6. Write approved snapshot from the shown data using atomic rename
    7. Append audit record with prev/new snapshot hashes

    Returns the number of active requirements now approved.
    Calls sys.exit(1) on refusal, non-TTY, or I/O error.
    """
    # 1. TTY guard
    if not stream_is_terminal(sys.stdin):
        print("  credence approve: requires interactive terminal (stdin is not a TTY).")
        print("  This prevents automated/agent invocation of the approval command.")
        sys.exit(1)

    # 2. Read disk file ONCE; hash the bytes immediately
    p_local = Path(repo_path) / ".credence" / "requirements.json"
    if p_local.exists():
        try:
            with open(p_local, "rb") as f:
                b_shown = f.read()
        except OSError as e:
            print(f"  credence approve: cannot read requirements.json: {e}")
            sys.exit(1)
        h_shown = hashlib.sha256(b_shown).hexdigest()
        try:
            disk_data = json.loads(b_shown)
        except json.JSONDecodeError as e:
            print(f"  credence approve: requirements.json is not valid JSON: {e}")
            sys.exit(1)
        if not isinstance(disk_data, list):
            print("  credence approve: requirements.json must be a JSON array.")
            sys.exit(1)
    else:
        b_shown = b"[]"  # sentinel for absent file
        h_shown = hashlib.sha256(b_shown).hexdigest()
        disk_data = []

    active = [r for r in disk_data if not r.get("retired", False)]

    # 3. Load snapshot and show diff
    snap_status, current_approved, snap_error = _snapshot_status(repo_path)

    if snap_status == "corrupt":
        print(f"  WARNING: Approved snapshot is corrupt ({snap_error}).")
        print("  Approving now will replace the corrupt snapshot.")
        print()

    if snap_status in ("missing", "corrupt") or current_approved is None:
        if not active:
            print("  No requirements to approve.")
            return 0
        print(f"  No approved snapshot. This will approve {len(active)} requirement(s):")
        for req in active:
            print(f"    + {req.get('text', req.get('id', '?'))}")
        added_shown: list[dict] = active
        removed_shown: list[dict] = []
        modified_shown: list[tuple[dict, dict]] = []
    else:
        added_shown, removed_shown, modified_shown = _diff_requirements(current_approved, active)

        if not added_shown and not removed_shown and not modified_shown:
            print("  Requirements are unchanged from approved snapshot. Nothing to approve.")
            return len(active)

        print("  Changes since last approval:")
        for req in removed_shown:
            print(f"    - {req.get('text', req.get('id', '?'))}")
        for req in added_shown:
            print(f"    + {req.get('text', req.get('id', '?'))}")
        for disk_req, appr_req in modified_shown:
            can_disk = _canonical(disk_req)
            can_appr = _canonical(appr_req)
            all_keys = sorted(set(can_disk.keys()) | set(can_appr.keys()))
            label = disk_req.get("text", disk_req.get("id", "?"))
            for fname in all_keys:
                if can_disk.get(fname) != can_appr.get(fname):
                    print(f"    ~ {label}: {fname} {can_appr.get(fname)!r} → {can_disk.get(fname)!r}")

    # 4. Require exact "yes"
    print()
    try:
        answer = input("  Approve these requirements? [type 'yes' to confirm] ")
    except (KeyboardInterrupt, EOFError):
        print()
        print("  Approval cancelled.")
        sys.exit(1)

    if answer.strip() != "yes":
        print("  Approval cancelled (requires exact 'yes').")
        sys.exit(1)

    # 5. Re-read and compare hash — race guard: file must not have changed
    #    between the diff display (step 2) and confirmation (step 4)
    if p_local.exists():
        try:
            with open(p_local, "rb") as f:
                b_check = f.read()
        except OSError as e:
            print(f"  credence approve: cannot re-read requirements.json: {e}")
            sys.exit(1)
    else:
        b_check = b"[]"  # consistent sentinel for absent file

    h_check = hashlib.sha256(b_check).hexdigest()
    if h_check != h_shown:
        print("  Approval cancelled: requirements.json changed after the diff was shown.")
        print("  Run `credence approve` again to review the current state.")
        sys.exit(1)

    # 6. Atomic write of `active` (the data we showed, whose hash is h_shown)
    new_snapshot_bytes = json.dumps(active, indent=2, sort_keys=True).encode()
    new_sha = hashlib.sha256(new_snapshot_bytes).hexdigest()

    p_approved = approved_path(repo_path)
    p_approved.parent.mkdir(parents=True, exist_ok=True)

    try:
        fd, tmp_path = tempfile.mkstemp(dir=str(p_approved.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(active, indent=2, sort_keys=True))
                f.flush()
                os.fsync(f.fileno())
        except Exception:
            os.unlink(tmp_path)
            raise
        os.replace(tmp_path, str(p_approved))
    except OSError as e:
        print(f"  credence approve: failed to write approved snapshot: {e}")
        sys.exit(1)

    # 7. Audit log — hash what we actually wrote (the filtered active list),
    #    not the raw requirements.json bytes which include volatile fields.
    prev_sha: Optional[str] = None
    if snap_status == "ok" and current_approved is not None:
        prev_snap_bytes = json.dumps(current_approved, indent=2, sort_keys=True).encode()
        prev_sha = hashlib.sha256(prev_snap_bytes).hexdigest()

    _write_audit_log(repo_path, prev_sha, new_sha, len(active))

    print(f"\n  Approved {len(active)} requirement(s).")
    return len(active)
