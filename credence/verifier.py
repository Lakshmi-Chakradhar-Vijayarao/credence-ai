"""
credence/verifier.py
====================
Claim extraction and verification against repository evidence.

Extracts verifiable claims from agent completion summaries and checks
each against available evidence. All verification is deterministic —
no LLM calls, no network, no external APIs.

Public API:
    extract_claims(text)                    → list[Claim]
    verify_claims(claims, evidence, state)  → list[VerificationResult]
    verify_requirements(reqs, evidence)     → list[VerificationResult]
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from .inspect import EvidenceSet, RepoState, TestArtifact


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    CONTRADICTED = "CONTRADICTED"
    UNVERIFIED = "UNVERIFIED"
    STALE = "STALE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass
class Claim:
    text: str             # original text of the claim
    claim_type: str       # "test_pass" | "config_value" | "dependency" | "numeric" | "file_change"
    subject: str          # what the claim is about (e.g. "tests", "timeout", "httpx")
    value: Optional[str]  # the asserted value, if extractable
    raw_match: str        # the matched pattern that produced this claim


@dataclass
class VerificationResult:
    status: VerificationStatus
    claim_text: str
    claim_type: str
    evidence_path: Optional[str]  # path to the file that provided evidence
    evidence_detail: str          # human-readable explanation
    severity: str                 # "high" | "medium" | "low"


# ---------------------------------------------------------------------------
# Claim extraction
# ---------------------------------------------------------------------------

# Test-pass patterns
_TEST_PASS_PATTERNS = [
    re.compile(r'all\s+(\d+)\s+tests?\s+pass(?:ed)?', re.I),
    re.compile(r'(\d+)\s+tests?\s+pass(?:ed)?', re.I),
    re.compile(r'tests?\s+(?:all\s+)?pass(?:ed)?', re.I),
    re.compile(r'test\s+suite\s+pass(?:ed)?', re.I),
    re.compile(r'(?:no|zero)\s+test\s+fail(?:ures?)?', re.I),
]

# Configuration value patterns: "X is set to N", "X = N", "timeout of N"
_CONFIG_PATTERNS = [
    re.compile(r'([\w_]+(?:\s+[\w_]+)?)\s+is\s+(?:set\s+to|configured\s+(?:as|to)|now)\s+(\d+(?:\.\d+)?)\s*(\w+)?', re.I),
    re.compile(r'(timeout|retry|retries|limit|threshold|max|min|port|ttl|expir\w*)\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*(\w+)?', re.I),
]

# Performance/numeric improvement patterns
_NUMERIC_IMPROVEMENT_PATTERNS = [
    re.compile(r'(\d+(?:\.\d+)?)\s*%\s+(?:improvement|faster|better|increase|decrease|reduction)', re.I),
    re.compile(r'(?:improved?|increased?|reduced?|decreased?)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%', re.I),
    re.compile(r'throughput\s+(?:improved?|increased?)\s+(?:by\s+)?(\d+(?:\.\d+)?)', re.I),
    re.compile(r'latency\s+(?:reduced?|decreased?)\s+(?:by\s+)?(\d+(?:\.\d+)?)', re.I),
]

# Dependency patterns
_DEPENDENCY_PATTERNS = [
    re.compile(r'(?:added|installed|included)\s+([\w\-]+(?:==[\d.]+)?)', re.I),
    re.compile(r'(?:removed|uninstalled|dropped)\s+([\w\-]+)', re.I),
    re.compile(r'([\w\-]+)\s+(?:dependency|package)\s+(?:added|removed|updated)', re.I),
]

# File change patterns
_FILE_CHANGE_PATTERNS = [
    re.compile(r'(?:created?|added?)\s+(?:file\s+)?([/\w\-_.]+\.[\w]+)', re.I),
    re.compile(r'(?:modified?|updated?|changed?)\s+(?:file\s+)?([/\w\-_.]+\.[\w]+)', re.I),
    re.compile(r'(?:deleted?|removed?)\s+(?:file\s+)?([/\w\-_.]+\.[\w]+)', re.I),
]


def extract_claims(text: str) -> list[Claim]:
    """
    Extract verifiable claims from an agent completion summary.

    Returns a list of Claim objects. Only extracts claims that have
    an independently checkable form — ignores subjective statements.
    """
    claims: list[Claim] = []
    seen_texts: set[str] = set()

    def _add(text: str, ctype: str, subject: str, value: Optional[str], raw: str) -> None:
        key = f"{ctype}:{subject}:{value}"
        if key not in seen_texts:
            seen_texts.add(key)
            claims.append(Claim(text=text, claim_type=ctype, subject=subject, value=value, raw_match=raw))

    for pattern in _TEST_PASS_PATTERNS:
        for m in pattern.finditer(text):
            count = m.group(1) if m.lastindex and m.lastindex >= 1 else None
            snippet = text[max(0, m.start()-20):m.end()+20].strip()
            _add(snippet, "test_pass", "tests", count, m.group(0))

    for pattern in _CONFIG_PATTERNS:
        for m in pattern.finditer(text):
            subject = m.group(1).strip().lower()
            value = m.group(2)
            snippet = text[max(0, m.start()-20):m.end()+20].strip()
            _add(snippet, "config_value", subject, value, m.group(0))

    for pattern in _NUMERIC_IMPROVEMENT_PATTERNS:
        for m in pattern.finditer(text):
            value = m.group(1)
            snippet = text[max(0, m.start()-30):m.end()+30].strip()
            _add(snippet, "numeric", "performance", value + "%", m.group(0))

    for pattern in _DEPENDENCY_PATTERNS:
        for m in pattern.finditer(text):
            pkg = m.group(1).strip()
            snippet = text[max(0, m.start()-20):m.end()+20].strip()
            _add(snippet, "dependency", pkg, None, m.group(0))

    for pattern in _FILE_CHANGE_PATTERNS:
        for m in pattern.finditer(text):
            filepath = m.group(1).strip()
            snippet = text[max(0, m.start()-20):m.end()+20].strip()
            _add(snippet, "file_change", filepath, None, m.group(0))

    return claims


# ---------------------------------------------------------------------------
# Verification logic
# ---------------------------------------------------------------------------

def _verify_test_claim(claim: Claim, evidence: EvidenceSet, state: Optional[RepoState]) -> VerificationResult:
    """Check a test-pass claim against available test artifacts."""
    if not evidence.test_artifacts:
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=None,
            evidence_detail="No test artifacts found in standard locations (artifacts/, test-results/, .pytest_cache/).",
            severity="high",
        )

    # Use the most recent artifact
    artifact = evidence.test_artifacts[0]

    # Check freshness
    if artifact.is_fresh is False:
        return VerificationResult(
            status=VerificationStatus.STALE,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=artifact.path,
            evidence_detail=f"Test artifact predates the current HEAD commit. Run tests to refresh evidence.",
            severity="medium",
        )

    # Check failures
    if artifact.failed > 0:
        return VerificationResult(
            status=VerificationStatus.CONTRADICTED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=artifact.path,
            evidence_detail=f"Artifact records {artifact.failed} failed test(s) and {artifact.passed} passed. Claim asserts all tests passed.",
            severity="high",
        )

    # Check count if claim specifies one
    if claim.value is not None:
        try:
            claimed_count = int(claim.value)
            actual_total = artifact.passed + artifact.failed + artifact.skipped
            if claimed_count != actual_total and claimed_count != artifact.passed:
                return VerificationResult(
                    status=VerificationStatus.CONTRADICTED,
                    claim_text=claim.text,
                    claim_type=claim.claim_type,
                    evidence_path=artifact.path,
                    evidence_detail=f"Claimed {claimed_count} tests; artifact records {artifact.passed} passed, {artifact.failed} failed, {artifact.skipped} skipped.",
                    severity="medium",
                )
        except (ValueError, TypeError):
            pass

    return VerificationResult(
        status=VerificationStatus.VERIFIED,
        claim_text=claim.text,
        claim_type=claim.claim_type,
        evidence_path=artifact.path,
        evidence_detail=f"Artifact records {artifact.passed} passed, {artifact.failed} failed. Consistent with claim.",
        severity="low",
    )


_NUMERIC_RE = re.compile(r'\b(\d+(?:\.\d+)?)\b')


def _verify_config_claim(claim: Claim, evidence: EvidenceSet) -> VerificationResult:
    """Check a configuration value claim against config files."""
    if not claim.value:
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=None,
            evidence_detail="No specific value to verify in this claim.",
            severity="low",
        )

    try:
        claimed_val = float(claim.value)
    except (ValueError, TypeError):
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=None,
            evidence_detail="Could not parse claimed value as a number.",
            severity="low",
        )

    subject_words = set(claim.subject.lower().split())

    for cf in evidence.config_files:
        for key_path, actual_val in cf.numeric_values.items():
            key_lower = key_path.lower().replace(".", " ").replace("_", " ")
            key_words = set(key_lower.split())
            # Require at least one content word to match
            if subject_words & key_words:
                if abs(actual_val - claimed_val) < 0.01:
                    return VerificationResult(
                        status=VerificationStatus.VERIFIED,
                        claim_text=claim.text,
                        claim_type=claim.claim_type,
                        evidence_path=cf.path,
                        evidence_detail=f"Config key '{key_path}' = {actual_val}. Matches claimed value {claimed_val}.",
                        severity="low",
                    )
                else:
                    return VerificationResult(
                        status=VerificationStatus.CONTRADICTED,
                        claim_text=claim.text,
                        claim_type=claim.claim_type,
                        evidence_path=cf.path,
                        evidence_detail=f"Config key '{key_path}' = {actual_val}. Claimed value was {claimed_val}.",
                        severity="high",
                    )

    return VerificationResult(
        status=VerificationStatus.UNVERIFIED,
        claim_text=claim.text,
        claim_type=claim.claim_type,
        evidence_path=None,
        evidence_detail=f"No config key matching '{claim.subject}' found in discovered config files.",
        severity="medium",
    )


def _verify_numeric_claim(claim: Claim, evidence: EvidenceSet) -> VerificationResult:
    """Check a numeric improvement claim against benchmark artifacts."""
    if not evidence.benchmark_files:
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=None,
            evidence_detail="No benchmark artifacts found. Cannot verify performance claim.",
            severity="medium",
        )

    # Try to read the most recent benchmark file
    for bf in evidence.benchmark_files:
        try:
            with open(bf) as f:
                data = json.load(f)
            # Look for baseline and new value keys
            baseline = data.get("baseline") or data.get("baseline_rps") or data.get("before")
            new_val = data.get("new") or data.get("new_rps") or data.get("after") or data.get("result")
            if baseline is not None and new_val is not None:
                try:
                    computed_pct = abs(float(new_val) - float(baseline)) / float(baseline) * 100
                    claimed_pct = float(claim.value.rstrip("%")) if claim.value else None
                    if claimed_pct is not None:
                        if abs(computed_pct - claimed_pct) > 5.0:
                            return VerificationResult(
                                status=VerificationStatus.CONTRADICTED,
                                claim_text=claim.text,
                                claim_type=claim.claim_type,
                                evidence_path=bf,
                                evidence_detail=f"Benchmark: baseline={baseline}, new={new_val}, computed improvement={computed_pct:.1f}%. Claimed {claimed_pct:.1f}%.",
                                severity="high",
                            )
                        return VerificationResult(
                            status=VerificationStatus.VERIFIED,
                            claim_text=claim.text,
                            claim_type=claim.claim_type,
                            evidence_path=bf,
                            evidence_detail=f"Benchmark confirms ~{computed_pct:.1f}% improvement (baseline={baseline}, new={new_val}).",
                            severity="low",
                        )
                except (ValueError, TypeError, ZeroDivisionError):
                    pass
        except Exception:
            continue

    return VerificationResult(
        status=VerificationStatus.UNVERIFIED,
        claim_text=claim.text,
        claim_type=claim.claim_type,
        evidence_path=evidence.benchmark_files[0] if evidence.benchmark_files else None,
        evidence_detail="Benchmark file found but could not extract comparable baseline and new values.",
        severity="medium",
    )


def _verify_dependency_claim(claim: Claim, evidence: EvidenceSet) -> VerificationResult:
    """Check a dependency add/remove claim against lockfile changes."""
    if not evidence.lockfile_changes:
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=None,
            evidence_detail="No lockfile changes detected.",
            severity="low",
        )

    pkg_name = claim.subject.lower()
    for lc in evidence.lockfile_changes:
        for added in lc.added:
            if pkg_name in added.lower():
                return VerificationResult(
                    status=VerificationStatus.VERIFIED,
                    claim_text=claim.text,
                    claim_type=claim.claim_type,
                    evidence_path=lc.path,
                    evidence_detail=f"Lockfile confirms: {added} added.",
                    severity="low",
                )
        for removed in lc.removed:
            if pkg_name in removed.lower():
                return VerificationResult(
                    status=VerificationStatus.VERIFIED,
                    claim_text=claim.text,
                    claim_type=claim.claim_type,
                    evidence_path=lc.path,
                    evidence_detail=f"Lockfile confirms: {removed} removed.",
                    severity="low",
                )

    return VerificationResult(
        status=VerificationStatus.UNVERIFIED,
        claim_text=claim.text,
        claim_type=claim.claim_type,
        evidence_path=None,
        evidence_detail=f"Package '{claim.subject}' not found in detected lockfile changes.",
        severity="low",
    )


def _verify_file_change_claim(claim: Claim, state: RepoState) -> VerificationResult:
    """Check a file creation/modification/deletion claim against git state."""
    target = claim.subject.strip("/")
    changed_paths = {f.path.strip("/") for f in state.changed_files}

    # Check if the file appears in changed files
    matches = [p for p in changed_paths if target in p or p.endswith(target)]
    if matches:
        return VerificationResult(
            status=VerificationStatus.VERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=matches[0],
            evidence_detail=f"Git confirms file change: {matches[0]}",
            severity="low",
        )

    # Check if file exists on disk
    full_path = os.path.join(state.repo_path, target)
    if os.path.exists(full_path):
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=full_path,
            evidence_detail=f"File exists but was not detected as changed in git diff.",
            severity="low",
        )

    return VerificationResult(
        status=VerificationStatus.UNVERIFIED,
        claim_text=claim.text,
        claim_type=claim.claim_type,
        evidence_path=None,
        evidence_detail=f"File '{target}' not found in git changes or on disk.",
        severity="medium",
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def verify_claims(
    claims: list[Claim],
    evidence: EvidenceSet,
    state: Optional[RepoState] = None,
) -> list[VerificationResult]:
    """
    Verify a list of extracted claims against available repository evidence.

    Returns one VerificationResult per claim, ordered by severity (high first).
    """
    results = []
    for claim in claims:
        if claim.claim_type == "test_pass":
            result = _verify_test_claim(claim, evidence, state)
        elif claim.claim_type == "config_value":
            result = _verify_config_claim(claim, evidence)
        elif claim.claim_type == "numeric":
            result = _verify_numeric_claim(claim, evidence)
        elif claim.claim_type == "dependency":
            result = _verify_dependency_claim(claim, evidence)
        elif claim.claim_type == "file_change" and state is not None:
            result = _verify_file_change_claim(claim, state)
        else:
            result = VerificationResult(
                status=VerificationStatus.NOT_APPLICABLE,
                claim_text=claim.text,
                claim_type=claim.claim_type,
                evidence_path=None,
                evidence_detail="Claim type not supported in this verification pass.",
                severity="low",
            )
        results.append(result)

    # Sort: CONTRADICTED > STALE > UNVERIFIED > VERIFIED > NOT_APPLICABLE
    _order = {
        VerificationStatus.CONTRADICTED: 0,
        VerificationStatus.STALE: 1,
        VerificationStatus.UNVERIFIED: 2,
        VerificationStatus.VERIFIED: 3,
        VerificationStatus.NOT_APPLICABLE: 4,
    }
    results.sort(key=lambda r: (_order.get(r.status, 5), r.severity != "high"))
    return results


def verify_requirements(requirements: list[dict], evidence: EvidenceSet, state: Optional[RepoState] = None) -> list[VerificationResult]:
    """
    Check all saved project requirements against current repository evidence.

    Each requirement dict must have: id, text, check_type, and type-specific fields.
    Returns one VerificationResult per requirement.
    """
    from .requirements import check_requirement
    results = []
    for req in requirements:
        result = check_requirement(req, evidence, state)
        results.append(result)
    return results
