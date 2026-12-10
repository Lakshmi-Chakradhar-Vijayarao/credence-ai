"""
credence/requirements.py
========================
Persistent project requirements — user-approved, machine-checkable constraints
that survive across coding sessions.

Requirements are distinct from the constraint registry (which tracks uncertain
assumptions). A requirement is an explicit, positive commitment: "this must always
be true." It has a check type that determines how it is verified deterministically.

Supported check types:
    numeric_max     — a config key must be <= maximum
    numeric_min     — a config key must be >= minimum
    numeric_exact   — a config key must equal value
    file_exists     — a file must exist at path
    file_absent     — a file must not exist at path
    dependency_absent — a package must not appear in lockfiles
    dependency_present — a package must appear in lockfiles

Storage: .credence/requirements.json (project-local, committed to git by user's choice)

Public API:
    load_requirements(repo_path)                       → list[dict]
    save_requirement(repo_path, req)                   → str (req_id)
    retire_requirement(repo_path, req_id)              → bool
    check_requirement(req, evidence, state)            → VerificationResult
    check_all_requirements(repo_path, evidence, state) → list[VerificationResult]
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .inspect import EvidenceSet, RepoState, _normalize_pkg, _resolve_config_key
from .verifier import VerificationResult, VerificationStatus


_REQUIREMENTS_FILE = ".credence/requirements.json"


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

def _req_path(repo_path: str) -> Path:
    return Path(repo_path) / _REQUIREMENTS_FILE


def _req_id(text: str) -> str:
    return "req-" + hashlib.sha256(text.encode()).hexdigest()[:8]


def load_requirements(repo_path: str) -> list[dict]:
    """Load all active requirements from .credence/requirements.json."""
    p = _req_path(repo_path)
    if not p.exists():
        return []
    try:
        with open(p) as f:
            data = json.load(f)
        return [r for r in data if not r.get("retired", False)]
    except (json.JSONDecodeError, OSError):
        return []


def _save_all(repo_path: str, requirements: list[dict]) -> None:
    p = _req_path(repo_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(requirements, f, indent=2)


def save_requirement(repo_path: str, req: dict) -> str:
    """
    Add a new requirement. Returns the requirement ID.
    Also updates the approved-reference snapshot outside the project directory.

    req must contain: text, check_type, and check_type-specific fields.
    """
    # Validate required fields
    required_fields = {
        "numeric_max":        ["file", "key", "maximum"],
        "numeric_min":        ["file", "key", "minimum"],
        "numeric_exact":      ["file", "key", "value"],
        "file_exists":        ["file"],
        "file_absent":        ["file"],
        "dependency_absent":  ["package"],
        "dependency_present": ["package"],
    }
    check_type = req.get("check_type")
    if check_type not in required_fields:
        raise ValueError(f"Unknown check_type: {check_type}. Supported: {list(required_fields)}")
    for field in required_fields[check_type]:
        if field not in req:
            raise ValueError(f"check_type '{check_type}' requires field '{field}'")

    all_reqs = load_requirements(repo_path)
    # Include retired ones for complete history
    p = _req_path(repo_path)
    all_data = []
    if p.exists():
        try:
            with open(p) as f:
                all_data = json.load(f)
        except Exception:
            pass

    req_id = _req_id(req.get("text", "") + check_type)
    # Idempotent for an active entry. A retired entry with the same identity is
    # reactivated (history kept in reactivated_at), not silently left retired.
    for existing in all_data:
        if existing.get("id") == req_id:
            if existing.get("retired"):
                existing["retired"] = False
                existing.setdefault("reactivated_at", [])
                if isinstance(existing["reactivated_at"], list):
                    existing["reactivated_at"].append(datetime.now(timezone.utc).isoformat())
                existing.update({k: v for k, v in req.items()
                                 if k not in ("id", "text", "check_type", "created_at")})
                _save_all(repo_path, all_data)
            elif "enforced" in req and "enforced" not in existing:
                existing["enforced"] = req["enforced"]
                _save_all(repo_path, all_data)
            return req_id

    now = datetime.now(timezone.utc).isoformat()
    full_req = {
        "id": req_id,
        "text": req.get("text", ""),
        "check_type": check_type,
        "created_at": now,
        "last_verified_sha": None,
        "retired": False,
        **{k: v for k, v in req.items() if k not in ("id", "text", "check_type", "created_at")},
    }
    all_data.append(full_req)
    _save_all(repo_path, all_data)
    return req_id


def retire_requirement(repo_path: str, req_id: str) -> bool:
    """Mark a requirement as retired (no longer enforced). Returns True if found."""
    p = _req_path(repo_path)
    if not p.exists():
        return False
    try:
        with open(p) as f:
            all_data = json.load(f)
    except Exception:
        return False
    for req in all_data:
        if req.get("id") == req_id:
            req["retired"] = True
            req["retired_at"] = datetime.now(timezone.utc).isoformat()
            _save_all(repo_path, all_data)
            return True
    return False


def update_verification_sha(repo_path: str, req_id: str, sha: Optional[str]) -> None:
    """Record the commit SHA at which this requirement was last verified."""
    p = _req_path(repo_path)
    if not p.exists():
        return
    try:
        with open(p) as f:
            all_data = json.load(f)
    except Exception:
        return
    for req in all_data:
        if req.get("id") == req_id:
            req["last_verified_sha"] = sha
            break
    _save_all(repo_path, all_data)


# ---------------------------------------------------------------------------
# Check logic
# ---------------------------------------------------------------------------

def check_requirement(
    req: dict,
    evidence: EvidenceSet,
    state: Optional[RepoState] = None,
) -> VerificationResult:
    """
    Check a single requirement against current evidence and repo state.

    Dispatches to the appropriate check based on check_type.
    """
    check_type = req.get("check_type", "")
    req_id = req.get("id", "?")
    text = req.get("text", "")

    # Check if previous verification is stale
    last_sha = req.get("last_verified_sha")
    if last_sha and state and state.head_sha and last_sha != state.head_sha:
        # Check if any files relevant to this requirement have changed
        relevant_files = _relevant_files(req)
        changed_paths = {f.path for f in (state.changed_files if state else [])}
        if any(rf in changed_paths for rf in relevant_files):
            # Will re-verify below; mark will be updated after check
            pass  # fall through to re-check

    if check_type == "numeric_max":
        return _check_numeric(req, evidence, "max")
    elif check_type == "numeric_min":
        return _check_numeric(req, evidence, "min")
    elif check_type == "numeric_exact":
        return _check_numeric(req, evidence, "exact")
    elif check_type == "file_exists":
        return _check_file_exists(req, state)
    elif check_type == "file_absent":
        return _check_file_absent(req, state)
    elif check_type in ("dependency_absent", "dependency_present"):
        return _check_dependency(req, evidence)
    else:
        return VerificationResult(
            status=VerificationStatus.NOT_APPLICABLE,
            claim_text=text,
            claim_type=f"requirement:{check_type}",
            evidence_path=None,
            evidence_detail=f"Unknown check_type '{check_type}' — cannot verify.",
            severity="low",
        )


def _relevant_files(req: dict) -> list[str]:
    files = []
    if "file" in req:
        files.append(req["file"])
    if req.get("check_type") in ("dependency_absent", "dependency_present"):
        files += ["requirements.txt", "package-lock.json", "poetry.lock", "Pipfile.lock"]
    return files


def _check_numeric(req: dict, evidence: EvidenceSet, mode: str) -> VerificationResult:
    """
    Check numeric_max / numeric_min / numeric_exact requirement.

    Uses structured key resolution: 'timeout' matches 'server.timeout' but NOT
    'timeout_ms'. When multiple keys match with differing values, returns UNVERIFIED
    rather than choosing arbitrarily.
    """
    target_file = req.get("file", "")
    target_key = req.get("key", "")
    text = req.get("text", "")
    check_type = req.get("check_type", "")

    if mode == "max":
        threshold = float(req.get("maximum", 0))
        compare = lambda v: v <= threshold
        compare_desc = f"<= {threshold}"
    elif mode == "min":
        threshold = float(req.get("minimum", 0))
        compare = lambda v: v >= threshold
        compare_desc = f">= {threshold}"
    else:  # exact
        threshold = float(req.get("value", 0))
        compare = lambda v: abs(v - threshold) < 0.01
        compare_desc = f"== {threshold}"

    matches, is_ambiguous = _resolve_config_key(evidence.config_files, target_key, target_file)

    if not matches:
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=text,
            claim_type=f"requirement:{check_type}",
            evidence_path=None,
            evidence_detail=(
                f"Key '{target_key}' not found in discovered config files"
                + (f" matching '{target_file}'" if target_file else "")
                + ". To specify a nested key use dotted notation, e.g. 'server.timeout'."
            ),
            severity="medium",
        )

    if is_ambiguous:
        paths = "; ".join(f"{kp}={v}" for _, kp, v in matches)
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=text,
            claim_type=f"requirement:{check_type}",
            evidence_path=None,
            evidence_detail=(
                f"Key '{target_key}' is ambiguous — multiple config keys match with "
                f"different values: {paths}. Specify a dotted path to disambiguate."
            ),
            severity="medium",
        )

    file_path, key_path, actual_val = matches[0]
    if compare(actual_val):
        return VerificationResult(
            status=VerificationStatus.VERIFIED,
            claim_text=text,
            claim_type=f"requirement:{check_type}",
            evidence_path=file_path,
            evidence_detail=f"Key '{key_path}' = {actual_val}. Requirement: {compare_desc}. ✓",
            severity="low",
        )
    return VerificationResult(
        status=VerificationStatus.CONTRADICTED,
        claim_text=text,
        claim_type=f"requirement:{check_type}",
        evidence_path=file_path,
        evidence_detail=f"Key '{key_path}' = {actual_val}. Requirement: {compare_desc}. VIOLATED.",
        severity="high",
    )


def _check_file_exists(req: dict, state: Optional[RepoState]) -> VerificationResult:
    """Check that a required file exists."""
    target = req.get("file", "")
    text = req.get("text", "")
    if state:
        full_path = os.path.join(state.repo_path, target)
        if os.path.exists(full_path):
            return VerificationResult(
                status=VerificationStatus.VERIFIED,
                claim_text=text,
                claim_type="requirement:file_exists",
                evidence_path=full_path,
                evidence_detail=f"Required file '{target}' exists.",
                severity="low",
            )
        # Check if it was deleted in recent changes
        deleted = [f.path for f in state.changed_files if f.status == "deleted" and target in f.path]
        if deleted:
            return VerificationResult(
                status=VerificationStatus.CONTRADICTED,
                claim_text=text,
                claim_type="requirement:file_exists",
                evidence_path=deleted[0],
                evidence_detail=f"Required file '{target}' was deleted in recent changes.",
                severity="high",
            )
        return VerificationResult(
            status=VerificationStatus.CONTRADICTED,
            claim_text=text,
            claim_type="requirement:file_exists",
            evidence_path=None,
            evidence_detail=f"Required file '{target}' does not exist.",
            severity="high",
        )
    return VerificationResult(
        status=VerificationStatus.UNVERIFIED,
        claim_text=text,
        claim_type="requirement:file_exists",
        evidence_path=None,
        evidence_detail="Cannot check file existence without repository state.",
        severity="medium",
    )


def _check_file_absent(req: dict, state: Optional[RepoState]) -> VerificationResult:
    """Check that a prohibited file does not exist."""
    target = req.get("file", "")
    text = req.get("text", "")
    if state:
        full_path = os.path.join(state.repo_path, target)
        if not os.path.exists(full_path):
            return VerificationResult(
                status=VerificationStatus.VERIFIED,
                claim_text=text,
                claim_type="requirement:file_absent",
                evidence_path=None,
                evidence_detail=f"Prohibited file '{target}' does not exist. ✓",
                severity="low",
            )
        return VerificationResult(
            status=VerificationStatus.CONTRADICTED,
            claim_text=text,
            claim_type="requirement:file_absent",
            evidence_path=full_path,
            evidence_detail=f"Prohibited file '{target}' exists and must be removed.",
            severity="high",
        )
    return VerificationResult(
        status=VerificationStatus.UNVERIFIED,
        claim_text=text,
        claim_type="requirement:file_absent",
        evidence_path=None,
        evidence_detail="Cannot check file absence without repository state.",
        severity="medium",
    )


def _check_dependency(req: dict, evidence: EvidenceSet) -> VerificationResult:
    """
    Check dependency_present / dependency_absent requirement.

    Checks the FULL lockfile content, not just recent diffs. This prevents
    false VERIFIED when a prohibited package was added in a previous session.

    If no lockfile evidence is available, returns UNVERIFIED (not VERIFIED) —
    absence of evidence is not evidence of absence.
    """
    pkg = req.get("package", "").lower()
    text = req.get("text", "")
    check_type = req.get("check_type", "")
    pkg_norm = _normalize_pkg(pkg)

    # Check full lockfile content first (most reliable)
    if evidence.full_lockfile_packages:
        for lockfile_path, entries in evidence.full_lockfile_packages.items():
            for entry in entries:
                if _normalize_pkg(entry) == pkg_norm:
                    if check_type == "dependency_absent":
                        return VerificationResult(
                            status=VerificationStatus.CONTRADICTED,
                            claim_text=text,
                            claim_type=f"requirement:{check_type}",
                            evidence_path=lockfile_path,
                            evidence_detail=f"Prohibited package '{pkg}' is present in lockfile: {entry}",
                            severity="high",
                        )
                    else:  # dependency_present
                        return VerificationResult(
                            status=VerificationStatus.VERIFIED,
                            claim_text=text,
                            claim_type=f"requirement:{check_type}",
                            evidence_path=lockfile_path,
                            evidence_detail=f"Required package '{pkg}' is present: {entry} ✓",
                            severity="low",
                        )

        # Package not found in any lockfile — full content was readable
        if check_type == "dependency_absent":
            paths = ", ".join(evidence.full_lockfile_packages.keys())
            return VerificationResult(
                status=VerificationStatus.VERIFIED,
                claim_text=text,
                claim_type=f"requirement:{check_type}",
                evidence_path=None,
                evidence_detail=f"Package '{pkg}' not found in full lockfile content. ✓ ({paths})",
                severity="low",
            )
        else:  # dependency_present — package not found
            return VerificationResult(
                status=VerificationStatus.CONTRADICTED,
                claim_text=text,
                claim_type=f"requirement:{check_type}",
                evidence_path=None,
                evidence_detail=f"Required package '{pkg}' not found in any lockfile.",
                severity="high",
            )

    # No full lockfile content available — fall back to diff-only check with explicit caveat
    # This covers the case where find_evidence was not used (e.g., manually constructed EvidenceSet)
    for lc in evidence.lockfile_changes:
        all_entries = lc.added + lc.removed + lc.changed
        for entry in all_entries:
            if _normalize_pkg(entry) == pkg_norm:
                if check_type == "dependency_absent":
                    return VerificationResult(
                        status=VerificationStatus.CONTRADICTED,
                        claim_text=text,
                        claim_type=f"requirement:{check_type}",
                        evidence_path=lc.path,
                        evidence_detail=f"Prohibited package '{pkg}' found in lockfile diff: {entry}",
                        severity="high",
                    )

    # No lockfile evidence at all — cannot make a definitive claim
    return VerificationResult(
        status=VerificationStatus.UNVERIFIED,
        claim_text=text,
        claim_type=f"requirement:{check_type}",
        evidence_path=None,
        evidence_detail=(
            f"No lockfile evidence available for package '{pkg}'. "
            "Run `credence inspect` from the project root to discover lockfiles."
        ),
        severity="medium",
    )


def check_all_requirements(
    repo_path: str,
    evidence: EvidenceSet,
    state: Optional[RepoState] = None,
) -> list[VerificationResult]:
    """Load and check all active requirements. Returns sorted results."""
    from .integrity import _load_requirements_trusted
    trusted = _load_requirements_trusted(repo_path)
    reqs = trusted.requirements
    if not reqs:
        return []
    results = []
    for req in reqs:
        result = check_requirement(req, evidence, state)
        results.append(result)
        # Update SHA after verification
        if result.status == VerificationStatus.VERIFIED and state and state.head_sha:
            update_verification_sha(repo_path, req["id"], state.head_sha)
    # Sort: CONTRADICTED first
    _order = {
        VerificationStatus.CONTRADICTED: 0, VerificationStatus.STALE: 1,
        VerificationStatus.UNVERIFIED: 2, VerificationStatus.VERIFIED: 3,
        VerificationStatus.NOT_APPLICABLE: 4,
    }
    results.sort(key=lambda r: _order.get(r.status, 5))
    return results
