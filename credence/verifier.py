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
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .inspect import EvidenceSet, RepoState, _resolve_config_key


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    CONTRADICTED = "CONTRADICTED"
    UNVERIFIED = "UNVERIFIED"
    STALE = "STALE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    # Stage 2 additions (VERIFICATION_CONTRACT.md §3)
    ABSTAIN = "ABSTAIN"                                   # provisional claim; allow + record
    EXTERNALLY_UNVERIFIABLE = "EXTERNALLY_UNVERIFIABLE"   # vendor/behavioral; no local evidence
    INTEGRITY_ERROR = "INTEGRITY_ERROR"                   # trusted snapshot unreadable


@dataclass
class Claim:
    text: str             # original text of the claim
    claim_type: str       # "test_pass" | "config_value" | "dependency" | "numeric" | "file_change"
    subject: str          # what the claim is about (e.g. "tests", "timeout", "httpx")
    value: Optional[str]  # the asserted value, if extractable
    raw_match: str        # the matched pattern that produced this claim
    # Two-dimensional classification (Stage 2)
    statement_role: str = "unknown"  # "factual"|"provisional"|"requirement"|"observed"|"unknown"
    property_type: str = "unknown"   # "vendor"|"config"|"behavioral"|"dependency"|"test"|"unknown"


@dataclass
class VerificationResult:
    status: VerificationStatus
    claim_text: str
    claim_type: str
    evidence_path: Optional[str]  # path to the file that provided evidence
    evidence_detail: str          # human-readable explanation
    severity: str                 # "high" | "medium" | "low"
    # Stage 2 additions — all have defaults for backward compatibility
    scope_note: str = ""           # what the verdict does and does not establish
    statement_role: str = "unknown"
    property_type: str = "unknown"


# ---------------------------------------------------------------------------
# Stage 2: VerificationRequest, classification, and enforcement
# ---------------------------------------------------------------------------

@dataclass
class VerificationRequest:
    """
    Canonical verification request (VERIFICATION_CONTRACT.md §1).
    Callers populate this to get a typed VerificationResult.
    """
    claim_text: str
    statement_role: str             # "factual"|"provisional"|"requirement"|"observed"|"unknown"
    property_type: str              # "vendor"|"config"|"behavioral"|"dependency"|"test"|"unknown"
    file_path: Optional[str]        # file the claim is scoped to, or None
    claim_key: Optional[str]        # specific key within that file, or None
    claim_value: Optional[float]    # numeric value being claimed, or None
    claim_operator: Optional[str]   # "eq"|"le"|"ge"|"lt"|"gt"|"ne", or None
    evidence: "EvidenceSet"
    trust_state: str                # TrustState value as string


# Patterns for statement_role classification
_PROVISIONAL_RE = re.compile(
    r'\b(I think|probably|roughly|might|maybe|believe|assum\w+|seems?|perhaps|'
    r'approximately|around\b|should be|estimat\w+|not sure|uncertain|unclear|'
    # Prospective / intent cues
    r'expect\w*|plan\s+to|aim\s+to|target\b|projected?|intend\w*|'
    # Conditional cues
    r'if\s+we|if\s+enabled?|assuming\s+\w+|when\s+enabled?|conditional|could)\b',
    re.I,
)
_REQUIREMENT_RE = re.compile(
    r'\b(must|shall|required?|ensure|mandate|enforce|never|always|guaranteed?)\b',
    re.I,
)
_OBSERVATION_RE = re.compile(
    r'\b(shows?|showed?|logs? showed?|artifact|measured?|observed?|detected|found|confirmed?|'
    r'recorded?|report(?:ed|s)?)\b',
    re.I,
)

# Map claim_type → property_type
_CLAIM_TYPE_TO_PROPERTY: dict[str, str] = {
    "test_pass":    "test",
    "config_value": "config",
    "dependency":   "dependency",
    "numeric":      "behavioral",
    "file_change":  "unknown",
}


def _sentence_containing(text: str, start: int, end: int) -> str:
    """Return the sentence that contains the span [start, end)."""
    sent_start = 0
    for sep in ('.', '!', '?', '\n'):
        pos = text.rfind(sep, 0, start)
        if pos >= 0:
            sent_start = max(sent_start, pos + 1)
    sent_end = len(text)
    for sep in ('.', '!', '?', '\n'):
        pos = text.find(sep, end)
        if 0 <= pos < sent_end:
            sent_end = pos + 1
    return text[sent_start:sent_end].strip()


def _classify_statement(source_text: str, claim_type: str) -> tuple[str, str]:
    """
    Infer (statement_role, property_type) from source text and claim_type.

    statement_role: derived from hedging/obligation/observation cues in source_text.
    property_type:  mapped deterministically from claim_type.
    """
    if _PROVISIONAL_RE.search(source_text):
        role = "provisional"
    elif _REQUIREMENT_RE.search(source_text):
        role = "requirement"
    elif _OBSERVATION_RE.search(source_text):
        role = "observed"
    else:
        role = "factual"
    ptype = _CLAIM_TYPE_TO_PROPERTY.get(claim_type, "unknown")
    return role, ptype


def enforcement_action(
    verdict: str,
    statement_role: str,
    is_enforced_requirement: bool,
) -> str:
    """
    Map a verification verdict to an enforcement action (VERIFICATION_CONTRACT.md §4).

    Returns one of: "BLOCK" | "WARN" | "ALLOW" | "RECORD"
    BLOCK: prevent action.  WARN: allow with visible warning.
    ALLOW: proceed (also records).  RECORD: proceed silently, log only.
    """
    if verdict == VerificationStatus.INTEGRITY_ERROR:
        return "BLOCK"
    if verdict == VerificationStatus.VERIFIED:
        return "ALLOW"
    if verdict == VerificationStatus.CONTRADICTED:
        return "BLOCK" if is_enforced_requirement else "WARN"
    if verdict in (VerificationStatus.UNVERIFIED, VerificationStatus.EXTERNALLY_UNVERIFIABLE):
        return "WARN" if is_enforced_requirement else "ALLOW"
    if verdict == VerificationStatus.ABSTAIN:
        return "ALLOW"
    if verdict == VerificationStatus.STALE:
        return "WARN" if is_enforced_requirement else "RECORD"
    return "RECORD"  # NOT_APPLICABLE or unknown


# ---------------------------------------------------------------------------
# Claim extraction
# ---------------------------------------------------------------------------

# Test-pass patterns
_TEST_PASS_PATTERNS = [
    re.compile(r'all\s+(\d+)\s+tests?\s+pass(?:ed)?', re.I),
    re.compile(r'(\d+)\s+tests?\s+pass(?:ed)?', re.I),
    re.compile(r'tests?\s+(?:(?:all|still|now|all\s+still)\s+)?pass(?:ed|es|ing)?', re.I),
    re.compile(r'test\s+suite\s+pass(?:ed)?', re.I),
    re.compile(r'(?:no|zero)\s+test\s+fail(?:ures?)?', re.I),
]

# Configuration value patterns
# Original patterns
_CONFIG_PATTERNS = [
    re.compile(r'([\w_]+(?:\s+[\w_]+)?)\s+is\s+(?:set\s+to|configured\s+(?:as|to)|now)\s+(\d+(?:\.\d+)?)\s*(\w+)?', re.I),
    re.compile(r'(timeout|retry|retries|limit|threshold|max|min|port|ttl|expir\w*)\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*(\w+)?', re.I),
    # "set [the] X to N" / "set X=N"
    re.compile(r'set\s+(?:the\s+)?([\w_]+(?:\s+[\w_]+)?)\s+to\s+(\d+(?:\.\d+)?)', re.I),
    re.compile(r'set\s+([A-Z_]{2,})\s*=\s*(\d+(?:\.\d+)?)', re.I),
    # "X set to N" / "X changed to N" / "X updated to N"
    re.compile(r'([\w_]+(?:\s+[\w_]+)?)\s+(?:set|changed|updated)\s+to\s+(\d+(?:\.\d+)?)', re.I),
    # "max retries is 3" / "max retries = 3" / "retry limit: 5"
    re.compile(r'([\w_]+(?:\s+[\w_]+){0,3})\s+is\s+(\d+(?:\.\d+)?)\s*(?:seconds?|ms|minutes?|hours?|req\w*|per\s+\w+)?(?=[,.\s]|$)', re.I),
    re.compile(r'([\w_\s]+?(?:limit|timeout|retries?|interval|count|size|max|min))\s*[:=]\s*(\d+(?:\.\d+)?)', re.I),
    # "configured X as N" / "configured X to N"
    re.compile(r'configured?\s+(?:the\s+)?([\w_]+(?:\s+[\w_]+)?)\s+(?:as|to)\s+(\d+(?:\.\d+)?)', re.I),
    # "X: N" or "X=N" (notation styles, anchored to avoid false matches)
    re.compile(r'(?:^|[,;\s])([\w_]+)\s*=\s*(\d+(?:\.\d+)?)\s*(?:seconds?|ms|s|$)', re.I),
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


# A sentence: runs of text up to . ! ? or newline; a period followed by a
# non-space character (1.5, v2.0, config.yaml) does not end the sentence.
_SENTENCE_RE = re.compile(r'(?:[^.!?\n]|[.!?](?=[^\s.!?]))+[.!?]*')


def extract_claims(text: str) -> list[Claim]:
    """
    Extract verifiable claims from an agent completion summary.

    Returns a list of Claim objects. Only extracts claims that have
    an independently checkable form — ignores subjective statements.
    Each Claim is annotated with statement_role and property_type.
    """
    claims: list[Claim] = []
    seen_texts: set[str] = set()
    seen_spans: list[tuple[int, int]] = []  # track source spans to deduplicate overlaps

    def _spans_overlap(a_start: int, a_end: int) -> bool:
        """True when the new span overlaps >50% with any registered span."""
        new_len = a_end - a_start
        if new_len <= 0:
            return False
        for s, e in seen_spans:
            overlap = max(0, min(a_end, e) - max(a_start, s))
            if overlap / new_len > 0.5:
                return True
        return False

    def _add(
        snippet: str,
        ctype: str,
        subject: str,
        value: Optional[str],
        raw: str,
        classify_text: Optional[str] = None,
        match_start: int = -1,
        match_end: int = -1,
    ) -> None:
        key = f"{ctype}:{subject}:{value}"
        if key in seen_texts:
            return
        # Skip when the new match span overlaps significantly with an already-registered one
        if match_start >= 0 and match_end > match_start and _spans_overlap(match_start, match_end):
            return
        seen_texts.add(key)
        if match_start >= 0 and match_end > match_start:
            seen_spans.append((match_start, match_end))
        # Classify using classify_text (sentence-bounded) when provided,
        # otherwise fall back to snippet so standalone callers still work.
        role, ptype = _classify_statement(classify_text if classify_text is not None else snippet, ctype)
        claims.append(Claim(
            text=snippet,
            claim_type=ctype,
            subject=subject,
            value=value,
            raw_match=raw,
            statement_role=role,
            property_type=ptype,
        ))

    # Test-pass and config claims are matched within one sentence at a time so a
    # config pattern cannot absorb a preceding sentence (e.g. "All tests still
    # pass. rate_limit is 60.") and then hide the test claim through span dedup.
    sentences = [(m.start(), m.group(0)) for m in _SENTENCE_RE.finditer(text) if m.group(0).strip()]

    for pattern in _TEST_PASS_PATTERNS:
        for off, sent in sentences:
            for m in pattern.finditer(sent):
                count = m.group(1) if m.lastindex and m.lastindex >= 1 else None
                _add(sent.strip(), "test_pass", "tests", count, m.group(0),
                     classify_text=sent.strip(),
                     match_start=off + m.start(), match_end=off + m.end())

    for pattern in _CONFIG_PATTERNS:
        for off, sent in sentences:
            for m in pattern.finditer(sent):
                subject = m.group(1).strip().lower()
                value = m.group(2)
                _add(sent.strip(), "config_value", subject, value, m.group(0),
                     classify_text=sent.strip(),
                     match_start=off + m.start(), match_end=off + m.end())

    _NEGATION_RE = re.compile(
        r"\b(not|never|no longer|failed to|did not|does not|do not|cannot|will not|\w+n't)\b",
        re.I,
    )
    for pattern in _NUMERIC_IMPROVEMENT_PATTERNS:
        for m in pattern.finditer(text):
            # Negation cue in the same sentence, before the match → skip (inverted meaning).
            # Sentence-bounded to prevent "did not fail. Latency reduced by 40%." suppression.
            _sent_start = 0
            for _sep in ('.', '!', '?', '\n'):
                _pos = text.rfind(_sep, 0, m.start())
                if _pos >= 0:
                    _sent_start = max(_sent_start, _pos + 1)
            pre_in_sentence = text[_sent_start: m.start()]
            if _NEGATION_RE.search(pre_in_sentence):
                continue
            value = m.group(1)
            # Negate value for decrease/reduction phrases so the verifier compares signed values
            if re.search(r'\b(reduc|decreas)', m.group(0), re.I):
                value = "-" + value
            snippet = text[max(0, m.start()-30):m.end()+30].strip()
            _add(snippet, "numeric", "performance", value + "%", m.group(0),
                 classify_text=_sentence_containing(text, m.start(), m.end()))

    for pattern in _DEPENDENCY_PATTERNS:
        for m in pattern.finditer(text):
            pkg = m.group(1).strip()
            snippet = text[max(0, m.start()-20):m.end()+20].strip()
            _add(snippet, "dependency", pkg, None, m.group(0),
                 classify_text=_sentence_containing(text, m.start(), m.end()))

    for pattern in _FILE_CHANGE_PATTERNS:
        for m in pattern.finditer(text):
            filepath = m.group(1).strip()
            snippet = text[max(0, m.start()-20):m.end()+20].strip()
            _add(snippet, "file_change", filepath, None, m.group(0),
                 classify_text=_sentence_containing(text, m.start(), m.end()))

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

    # Check freshness — None means freshness cannot be established (e.g. Jest, no-git)
    if artifact.is_fresh is None:
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=artifact.path,
            evidence_detail="Test artifact found but freshness cannot be established without source binding.",
            severity="medium",
        )
    if artifact.is_fresh is False:
        return VerificationResult(
            status=VerificationStatus.STALE,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=artifact.path,
            evidence_detail=("Test artifact's modification time is earlier than the HEAD commit time "
                             "(timestamp signal; the artifact is not source-bound). Run tests to refresh evidence."),
            severity="medium",
        )

    # Working-tree freshness: timestamps are diagnostic signals only (VERIFICATION_CONTRACT §7,
    # KNOWN_LIMITATIONS L23). Only uncommitted changes are checked.
    if state is not None and os.path.exists(artifact.path) and state.uncommitted_files:
        artifact_mtime = os.path.getmtime(artifact.path)
        try:
            artifact_relpath = os.path.relpath(artifact.path, state.repo_path)
        except ValueError:   # Windows: artifact on a different drive from the repository
            artifact_relpath = artifact.path
        _SRC_EXTS = {".py", ".js", ".ts", ".go", ".rs", ".java", ".cs", ".cpp", ".c", ".rb",
                     ".kt", ".swift", ".toml", ".cfg", ".ini", ".json", ".yaml", ".yml"}
        _SKIP_PREFIXES = (".credence/", "artifacts/", "test-results/", ".pytest_cache/", "__pycache__/")
        for filepath in state.uncommitted_files:
            if any(filepath.startswith(p) for p in _SKIP_PREFIXES):
                continue
            if os.path.splitext(filepath)[1] not in _SRC_EXTS:
                continue
            # Never compare the artifact against itself
            if os.path.normpath(filepath) == os.path.normpath(artifact_relpath):
                continue
            full = os.path.join(state.repo_path, filepath)
            if not os.path.exists(full):
                continue
            source_mtime = os.path.getmtime(full)
            if source_mtime > artifact_mtime:
                # Definitive: source was modified after the artifact was written.
                return VerificationResult(
                    status=VerificationStatus.STALE,
                    claim_text=claim.text,
                    claim_type=claim.claim_type,
                    evidence_path=artifact.path,
                    evidence_detail=(
                        f"Source file '{filepath}' was modified after the test artifact was written "
                        f"(source mtime={source_mtime:.0f}, artifact mtime={artifact_mtime:.0f}). "
                        f"Run tests again."
                    ),
                    severity="medium",
                )
            else:
                # Inconclusive: source has uncommitted changes but artifact appears newer.
                # The artifact mtime could have been updated without re-running tests (e.g. 'touch').
                return VerificationResult(
                    status=VerificationStatus.UNVERIFIED,
                    claim_text=claim.text,
                    claim_type=claim.claim_type,
                    evidence_path=artifact.path,
                    evidence_detail=(
                        f"Source file '{filepath}' has uncommitted changes but the artifact appears "
                        f"newer (source mtime={source_mtime:.0f}, artifact mtime={artifact_mtime:.0f}). "
                        f"Timestamp ordering cannot establish freshness — the artifact may have been "
                        f"touched without re-running tests. Run tests to establish source binding."
                    ),
                    severity="medium",
                )

    # Check failures
    if artifact.failed > 0 or artifact.errors > 0:
        return VerificationResult(
            status=VerificationStatus.CONTRADICTED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=artifact.path,
            evidence_detail=(f"Artifact records {artifact.failed} failed test(s), {artifact.errors} error(s) and "
                             f"{artifact.passed} passed. Claim asserts all tests passed."),
            severity="high",
        )

    # Check count if claim specifies one
    if claim.value is not None:
        try:
            claimed_count = int(claim.value)
            actual_total = artifact.passed + artifact.failed + artifact.errors + artifact.skipped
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

    # SHA binding: VERIFIED requires the artifact to be bound to the current HEAD SHA.
    # Modification times alone are insufficient evidence for a definitive freshness verdict
    # (VERIFICATION_CONTRACT §7, KNOWN_LIMITATIONS L23). Without SHA binding, return UNVERIFIED
    # with mtime diagnostic detail. SHA binding requires a `credence test` wrapper (not yet
    # implemented) that embeds commit_sha into the artifact.
    head_sha = state.head_sha if state is not None else None
    if artifact.commit_sha is not None and head_sha is not None and artifact.commit_sha == head_sha:
        return VerificationResult(
            status=VerificationStatus.VERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=artifact.path,
            evidence_detail=(
                f"Artifact records {artifact.passed} passed, {artifact.failed} failed, "
                f"bound to HEAD SHA {head_sha[:8]}. Consistent with claim."
            ),
            severity="low",
        )
    else:
        artifact_mtime = os.path.getmtime(artifact.path) if os.path.exists(artifact.path) else None
        mtime_detail = f"artifact mtime={artifact_mtime:.0f}" if artifact_mtime else "artifact mtime unknown"
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=artifact.path,
            evidence_detail=(
                f"Artifact records {artifact.passed} passed, {artifact.failed} failed. "
                f"No SHA binding — {mtime_detail} is a diagnostic signal only, not proof of freshness. "
                f"Use `credence test -- <cmd>` to bind results to HEAD SHA."
            ),
            severity="medium",
        )


_NUMERIC_RE = re.compile(r'\b(\d+(?:\.\d+)?)\b')


def _verify_config_claim(claim: Claim, evidence: EvidenceSet) -> VerificationResult:
    """Check a configuration value claim against config files using structured key resolution."""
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

    target_key = claim.subject.lower().strip()
    matches, is_ambiguous = _resolve_config_key(evidence.config_files, target_key)

    if not matches:
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=None,
            evidence_detail=f"No config key matching '{claim.subject}' found. Use dotted notation (e.g. 'server.timeout') if the key is nested.",
            severity="medium",
        )

    if is_ambiguous:
        conflict_summary = "; ".join(f"{kp}={v}" for _, kp, v in matches)
        return VerificationResult(
            status=VerificationStatus.UNVERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=matches[0][0],
            evidence_detail=f"Ambiguous key '{claim.subject}' — multiple paths disagree: {conflict_summary}. Specify a dotted path to disambiguate.",
            severity="medium",
        )

    file_path, key_path, actual_val = matches[0]
    if abs(actual_val - claimed_val) < 0.01:
        return VerificationResult(
            status=VerificationStatus.VERIFIED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=file_path,
            evidence_detail=f"Config key '{key_path}' = {actual_val}. Matches claimed value {claimed_val}.",
            severity="low",
        )
    else:
        return VerificationResult(
            status=VerificationStatus.CONTRADICTED,
            claim_text=claim.text,
            claim_type=claim.claim_type,
            evidence_path=file_path,
            evidence_detail=f"Config key '{key_path}' = {actual_val}. Claimed value was {claimed_val}.",
            severity="high",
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
                    computed_pct = (float(new_val) - float(baseline)) / float(baseline) * 100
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

    # Precise path matching: avoid "api.py" matching "tests/test_api.py"
    # - exact path match, OR filename-only match (when target has no directory component),
    #   OR path-suffix match (when target has a directory component)
    target_has_dir = "/" in target
    target_basename = os.path.basename(target)

    matches = [
        p for p in changed_paths
        if p == target
        or (not target_has_dir and os.path.basename(p) == target_basename)
        or (target_has_dir and (p.endswith("/" + target) or p == target))
    ]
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
            evidence_detail="File exists but was not detected as changed in git diff.",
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
    Provisional claims (statement_role="provisional") always produce ABSTAIN.
    Vendor/unknown claims where no local evidence applies produce EXTERNALLY_UNVERIFIABLE.
    """
    results = []
    for claim in claims:
        # Provisional statement role → ABSTAIN regardless of property type
        if claim.statement_role == "provisional":
            result = VerificationResult(
                status=VerificationStatus.ABSTAIN,
                claim_text=claim.text,
                claim_type=claim.claim_type,
                evidence_path=None,
                evidence_detail="Provisional claim — verification deferred (allow and record).",
                severity="low",
                scope_note="Provisional statements are not checked; use `credence remember` for enforced requirements.",
                statement_role=claim.statement_role,
                property_type=claim.property_type,
            )
        # Vendor property type → EXTERNALLY_UNVERIFIABLE
        elif claim.property_type == "vendor":
            result = VerificationResult(
                status=VerificationStatus.EXTERNALLY_UNVERIFIABLE,
                claim_text=claim.text,
                claim_type=claim.claim_type,
                evidence_path=None,
                evidence_detail="Vendor-side claim — no local evidence can verify this.",
                severity="low",
                scope_note="Verification requires external documentation or vendor confirmation.",
                statement_role=claim.statement_role,
                property_type=claim.property_type,
            )
        elif claim.claim_type == "test_pass":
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

        # Stamp classification onto every result dispatched to inner verifiers
        result.statement_role = claim.statement_role
        result.property_type = claim.property_type
        # Add default scope notes for verified config/dependency results
        if not result.scope_note:
            if claim.claim_type == "dependency" and result.status == VerificationStatus.VERIFIED:
                result.scope_note = "Lockfile scope; direct declaration not checked."
            elif claim.claim_type == "config_value" and result.status == VerificationStatus.VERIFIED:
                result.scope_note = "Static config verified. Runtime enforcement not established."

        results.append(result)

    # Sort: CONTRADICTED > INTEGRITY_ERROR > STALE > UNVERIFIED > EXTERNALLY_UNVERIFIABLE
    #        > VERIFIED > ABSTAIN > NOT_APPLICABLE
    _order = {
        VerificationStatus.CONTRADICTED: 0,
        VerificationStatus.INTEGRITY_ERROR: 1,
        VerificationStatus.STALE: 2,
        VerificationStatus.UNVERIFIED: 3,
        VerificationStatus.EXTERNALLY_UNVERIFIABLE: 4,
        VerificationStatus.VERIFIED: 5,
        VerificationStatus.ABSTAIN: 6,
        VerificationStatus.NOT_APPLICABLE: 7,
    }
    results.sort(key=lambda r: (_order.get(r.status, 8), r.severity != "high"))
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
