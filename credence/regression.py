"""
credence/regression.py
=======================
Regression detection: watches saved requirements and flags them STALE when
files relevant to that requirement change between commits.

The key insight: a requirement verified at commit A may be violated at commit B
if the files that implement or configure that requirement changed in between.
Regression detection makes this visible without re-running the AI.

Public API:
    relevant_files_for(req)                           → list[str]
    detect_stale(requirements, state)                 → list[dict]  (stale req records)
    regression_report(repo_path, evidence, state)     → RegressionReport
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from .inspect import EvidenceSet, RepoState
from .requirements import load_requirements, check_requirement
from .verifier import VerificationResult, VerificationStatus


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class RegressionReport:
    """Full staleness report for all active requirements in a repo."""
    still_verified: list[VerificationResult] = field(default_factory=list)
    newly_stale: list[tuple[dict, VerificationResult]] = field(default_factory=list)
    still_unverified: list[VerificationResult] = field(default_factory=list)
    contradicted: list[VerificationResult] = field(default_factory=list)
    not_applicable: list[VerificationResult] = field(default_factory=list)

    @property
    def has_violations(self) -> bool:
        return bool(self.contradicted or self.newly_stale)

    @property
    def total(self) -> int:
        return (
            len(self.still_verified)
            + len(self.newly_stale)
            + len(self.still_unverified)
            + len(self.contradicted)
            + len(self.not_applicable)
        )


# ---------------------------------------------------------------------------
# File relevance heuristics
# ---------------------------------------------------------------------------

_CONFIG_EXTENSIONS = {".yaml", ".yml", ".toml", ".json", ".ini", ".env", ".cfg", ".conf"}
_LOCKFILE_NAMES = {"requirements.txt", "package-lock.json", "poetry.lock", "Pipfile.lock", "yarn.lock"}
_TEST_DIRS = {"tests", "test", "__tests__", "spec"}


def relevant_files_for(req: dict) -> list[str]:
    """
    Return the list of file paths that, if changed, should trigger re-verification
    of this requirement. These are the files Credence watches for regression.
    """
    check_type = req.get("check_type", "")
    files: list[str] = []

    if "file" in req:
        files.append(req["file"])

    if check_type in ("numeric_max", "numeric_min", "numeric_exact"):
        # Config files are the evidence; watch the specific file
        config_file = req.get("file", "")
        if config_file:
            files.append(config_file)
        # Also watch common config file patterns in the same directory
        if config_file:
            d = os.path.dirname(config_file)
            for ext in _CONFIG_EXTENSIONS:
                candidate = os.path.join(d, f"config{ext}") if d else f"config{ext}"
                if candidate != config_file:
                    files.append(candidate)

    elif check_type in ("dependency_absent", "dependency_present"):
        files.extend(_LOCKFILE_NAMES)

    elif check_type == "file_exists":
        # Watch the file itself; also watch its parent directory for deletions
        pass  # file already added above

    elif check_type == "file_absent":
        # Watch the file; it shouldn't exist
        pass  # file already added above

    return list(dict.fromkeys(files))  # deduplicate, preserve order


# ---------------------------------------------------------------------------
# Staleness detection
# ---------------------------------------------------------------------------

def detect_stale(requirements: list[dict], state: Optional[RepoState]) -> list[dict]:
    """
    Return requirements that were verified at a previous commit but have
    relevant files that changed since then.

    A requirement is stale when ALL of:
    1. It has last_verified_sha set (was verified before)
    2. The current HEAD SHA differs from last_verified_sha
    3. At least one of its relevant files appears in the changed_files list
    """
    if not state or not state.head_sha:
        return []

    changed_paths = {f.path for f in state.changed_files}
    stale = []

    for req in requirements:
        last_sha = req.get("last_verified_sha")
        if not last_sha:
            continue  # never verified — not regression, just unverified
        if last_sha == state.head_sha:
            continue  # still at same commit

        relevant = set(relevant_files_for(req))
        if relevant & changed_paths:
            stale.append(req)

    return stale


# ---------------------------------------------------------------------------
# Full regression report
# ---------------------------------------------------------------------------

def regression_report(
    repo_path: str,
    evidence: EvidenceSet,
    state: Optional[RepoState] = None,
    requirements: Optional[list[dict]] = None,
) -> RegressionReport:
    """
    Check requirements against current evidence and classify into buckets.

    When `requirements` is supplied (e.g. from _load_requirements_trusted),
    it is used directly instead of loading from disk. Pass it to avoid loading
    an untrusted disk copy after the caller has already applied TrustState logic.
    """
    if requirements is None:
        requirements = load_requirements(repo_path)
    if not requirements:
        return RegressionReport()

    stale_ids = {r["id"] for r in detect_stale(requirements, state)}
    report = RegressionReport()

    for req in requirements:
        result = check_requirement(req, evidence, state)

        if result.status == VerificationStatus.CONTRADICTED:
            report.contradicted.append(result)

        elif result.status == VerificationStatus.VERIFIED:
            if req["id"] in stale_ids:
                # Was verified before, files changed, re-verified now — still good
                # Mark it as STALE in the report to show it was re-checked
                stale_result = VerificationResult(
                    status=VerificationStatus.STALE,
                    claim_text=result.claim_text,
                    claim_type=result.claim_type,
                    evidence_path=result.evidence_path,
                    evidence_detail=(
                        f"[Re-verified after file changes] {result.evidence_detail}"
                    ),
                    severity="low",
                )
                report.newly_stale.append((req, stale_result))
            else:
                report.still_verified.append(result)

        elif result.status == VerificationStatus.UNVERIFIED:
            if req["id"] in stale_ids:
                stale_result = VerificationResult(
                    status=VerificationStatus.STALE,
                    claim_text=result.claim_text,
                    claim_type=result.claim_type,
                    evidence_path=result.evidence_path,
                    evidence_detail=(
                        f"[Files changed since last verification — re-verify] "
                        f"{result.evidence_detail}"
                    ),
                    severity="medium",
                )
                report.newly_stale.append((req, stale_result))
            else:
                report.still_unverified.append(result)

        elif result.status == VerificationStatus.STALE:
            report.newly_stale.append((req, result))

        else:  # NOT_APPLICABLE
            report.not_applicable.append(result)

    return report


# ---------------------------------------------------------------------------
# CLI-friendly summary printer
# ---------------------------------------------------------------------------

def print_regression_report(report: RegressionReport, verbose: bool = False) -> None:
    """Print a human-readable regression report to stdout."""
    total = report.total
    if total == 0:
        print("  No active requirements found.")
        print("  Add requirements with: credence remember")
        return

    # Header
    if report.has_violations:
        print(f"  {len(report.contradicted)} CONTRADICTED  "
              f"{len(report.newly_stale)} STALE  "
              f"{len(report.still_verified)} verified  "
              f"{len(report.still_unverified)} unverified  "
              f"({total} total)")
    else:
        print(f"  {len(report.still_verified)} verified  "
              f"{len(report.newly_stale)} re-checked (stale)  "
              f"{len(report.still_unverified)} unverified  "
              f"({total} total)")

    # Contradicted — always show
    if report.contradicted:
        print()
        print("  CONTRADICTED (must fix before shipping):")
        for r in report.contradicted:
            print(f"    ✗  {r.claim_text}")
            print(f"       {r.evidence_detail}")

    # Stale — always show
    if report.newly_stale:
        print()
        print("  STALE (file changes since last verification):")
        for req, r in report.newly_stale:
            print(f"    ⚠  {r.claim_text}")
            if verbose:
                print(f"       {r.evidence_detail}")

    # Verified — show if verbose
    if report.still_verified and verbose:
        print()
        print("  VERIFIED:")
        for r in report.still_verified:
            print(f"    ✓  {r.claim_text}")

    # Unverified — always show
    if report.still_unverified:
        print()
        print("  UNVERIFIED (no evidence found):")
        for r in report.still_unverified:
            print(f"    ?  {r.claim_text}")


def evaluate_requirements(repo_path: str, requirements: list[dict]) -> RegressionReport:
    """Run the canonical requirement check against the repository's current files."""
    if not requirements:
        return RegressionReport()
    from .inspect import inspect_repo, find_evidence
    state = inspect_repo(repo_path)
    evidence = find_evidence(repo_path, state.changed_files)
    return regression_report(repo_path, evidence, state, requirements=requirements)


def violation_items(report: RegressionReport, requirements: list[dict]) -> list[dict]:
    """Contradicted requirements as plain dicts (id, text, detail) for display."""
    by_text = {r.get("text"): r for r in requirements}
    out = []
    for res in report.contradicted:
        req = by_text.get(res.claim_text, {})
        out.append({"id": req.get("id", "?"), "text": res.claim_text, "detail": res.evidence_detail})
    return out
