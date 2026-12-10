# Credence — Verification Contract

**Status:** Phase 1 design document  
**Purpose:** Define the canonical verification interface shared by all Credence enforcement paths  
**Constraint:** Any enforcement path that emits a typed verdict must use this interface

---

## Why this document exists

Credence has three enforcement paths:

1. **Rust hook** (`credence_gate/src/main.rs`) — **DEPRECATED 2026-12-09**, not a supported path; it does not implement this contract (see `credence_gate/DEPRECATED.md`). The supported automatic path is the Python hook `credence/hooks.py`.
2. **Python MCP gate** (`credence/mcp_server.py:479`) — called manually in-session
3. **CLI** (`credence/__main__.py`) — called by developer

Currently these paths share token-overlap logic but no verification contract. When the Python gate is extended with evidence-based typed verification, the contract must be explicit so that (a) the CLI and MCP gate produce identical verdicts for identical evidence, and (b) the Rust hook's output never contradicts the Python verdict.

---

## 1. The verification request

```python
@dataclass
class VerificationRequest:
    claim_text:      str           # original claim as stated
    statement_role:  str           # "factual" | "provisional" | "requirement" | "observed"
    property_type:   str           # "vendor" | "config" | "behavioral" | "dependency" | "test" | "unknown"
    file_path:       str | None    # specific file the claim is scoped to (or None)
    claim_key:       str | None    # specific key within that file (or None)
    claim_value:     float | None  # numeric value being claimed (or None)
    claim_operator:  str | None    # "eq" | "le" | "ge" | "lt" | "gt" | "ne" (or None)
    evidence:        EvidenceSet   # pre-collected evidence from find_evidence()
    trust_state:     TrustState    # from _load_requirements_trusted()
```

---

## 2. The verification result

```python
@dataclass
class VerificationResult:
    verdict:          str           # one of the verdicts listed below
    stage:            str           # "pre-action" | "post-action" | "manual"
    claim_text:       str           # echoed from request
    evidence_path:    str | None    # file:key where evidence was found
    found_value:      float | None  # value found in evidence (if applicable)
    claimed_value:    float | None  # value from the claim (if applicable)
    scope_note:       str | None    # explains what the verdict does and does not establish
    constraint_id:    str | None    # originating constraint ID (if applicable)
    requirement_id:   str | None    # originating requirement ID (if applicable)
    session_id:       str | None    # session that produced this result
    timestamp:        str           # ISO 8601 UTC
```

---

## 3. Valid verdicts

| Verdict | Meaning | Applies when |
|---|---|---|
| `VERIFIED` | Evidence found and matches claim | `property_type` in {config, dependency, test} and evidence matches |
| `CONTRADICTED` | Evidence found and contradicts claim | Evidence found and value/presence conflicts with claim |
| `UNVERIFIED` | No evidence found locally | Evidence not present; may exist elsewhere |
| `EXTERNALLY_UNVERIFIABLE` | Claim requires external evidence | `property_type` in {vendor, behavioral} |
| `ABSTAIN` | Verification not attempted | `property_type == "unknown"` or `statement_role == "provisional"` |
| `STALE` | Previously VERIFIED; evidence is now outdated | Evidence existed but HEAD SHA or mtime indicates it has changed |
| `INTEGRITY_ERROR` | Trusted requirements could not be loaded | `trust_state == INTEGRITY_ERROR` |

**Verdict constraints:**
- `VERIFIED` must only be emitted by the Python canonical verifier, never by the Rust hook.
- `ABSTAIN` must be emitted for all `unknown` property types.
- `INTEGRITY_ERROR` takes precedence over all other verdicts.
- A `provisional` statement role produces `ABSTAIN` regardless of property type (allow and record).

---

## 4. Enforcement policy (separate from verdict)

The policy engine maps a verdict to an action. It is distinct from the verifier.

```python
def enforcement_action(
    verdict: str,
    statement_role: str,
    is_enforced_requirement: bool,
) -> str:  # "BLOCK" | "WARN" | "ALLOW" | "RECORD"
```

| Verdict | Enforced requirement | Default action |
|---|---|---|
| VERIFIED | — | ALLOW |
| CONTRADICTED | Yes | BLOCK |
| CONTRADICTED | No | WARN |
| UNVERIFIED | Yes | WARN |
| UNVERIFIED | No | ALLOW + RECORD |
| EXTERNALLY_UNVERIFIABLE | Yes | WARN |
| EXTERNALLY_UNVERIFIABLE | No | ALLOW + RECORD |
| ABSTAIN | — | ALLOW + RECORD |
| STALE | Yes | WARN |
| STALE | No | RECORD |
| INTEGRITY_ERROR | — | ERROR (never produce VERIFIED) |

The `BLOCK` action is only triggered by `CONTRADICTED` on an explicitly enforced requirement.

---

## 5. Evidence scope rule

Evidence must be scoped to the specific file and key named in the claim. Finding a matching numeric value in an unrelated file must never produce `VERIFIED`.

```python
# Correct: scoped evidence lookup
evidence = find_evidence(repo_path, file_paths=[claim.file_path])
value = evidence.numeric_values.get(claim.file_path, {}).get(claim.claim_key)

# Wrong: repo-wide number search
value = any value in repo that matches claim.claim_value
```

---

## 6. Dependency verification scope

A `VERIFIED` verdict on a dependency claim means: "package appears in the top-level lockfile." The scope note in the VerificationResult must state:

```
"Package 'flask' found in requirements.txt (lockfile scope; direct declaration not verified)"
```

Transitively-included packages are out of scope. If the lockfile is unavailable: `UNVERIFIED`.

---

## 7. Test artifact freshness

**Strict contract (target):** An artifact is considered fresh only if its recorded HEAD SHA matches the current repo HEAD SHA.

**Stage 2 implementation (heuristic):** Because pytest XML files do not embed a commit SHA natively, freshness is assessed by comparing the artifact's mtime against the HEAD commit timestamp. `is_fresh=True` when `mtime >= commit_time`.

Consequences:
- `is_fresh=None` (Jest artifacts, no-git repos, mtime unavailable) → `UNVERIFIED` with note "freshness cannot be established without source binding." *(fixed Stage 2; was incorrectly reaching VERIFIED)*
- `is_fresh=False` → `STALE`
- `is_fresh=True` → proceed to pass/fail check

The mtime heuristic is acknowledged as weaker than SHA binding: an agent that edits source files between a test run and a commit would not be caught. SHA-bound freshness is recorded as KNOWN_LIMITATIONS L18 and is a Stage 3 target.

---

## 8. Interface shared across enforcement paths

All three paths must produce a `VerificationResult` or use a compatibility wrapper:

| Path | Required behavior |
|---|---|
| Python MCP gate | Calls canonical verifier; returns `VerificationResult` |
| Python CLI | Calls canonical verifier; prints structured output |
| Rust hook | May ALLOW or initiate a delegate call; must NEVER emit `VERIFIED` directly |

The Rust hook's current output (allow/block based on token overlap) is a preliminary filter, not a typed verdict. When the Rust hook blocks, it must emit a message that makes clear the decision is heuristic: "Unverified constraint may affect this action — verify before proceeding."

---

## 9. Output format requirements

Every enforcement output that the developer sees must include:
1. The verdict (from the enum above)
2. The stage (`[pre-action]` / `[post-action]` / `[manual]`)
3. The original claim text
4. The evidence path (if evidence was found)
5. The scope note (what the verdict does and does not establish)

Example (compliant):
```
[pre-action] CONTRADICTED
  Claim:    "timeout must not exceed 30" (req-a1b2, enforced)
  Found:    config/api.yaml:timeout = 60
  Action:   BLOCK
  Scope:    Static configuration verified. Runtime enforcement not established.
```

Example (non-compliant — must not appear):
```
Violation detected.
```

---

## 10. What the contract does not cover

- How claims are extracted from text (extraction is a separate concern from verification)
- How constraints are registered (registration is a separate concern)
- How enforcement actions are presented to the user (UI is a separate concern)
- Thompson sampling or adaptive policy tuning (research-only)
- Cross-session constraint propagation (ELM bridge graduation, Phase 2)

---

## 11. Evidence receipt lifecycle (Stage 4)

Stage 4 adds `KnowledgeStore` — a persistent SQLite record of verification outcomes that survives session boundaries. The contract for receipts is:

**Receipt creation:** `save_receipt(session_id, verdict, method, scope, dependencies?)` returns a stable `receipt_id`. Receipts are immutable after creation.

**Staleness:** A receipt's `status` changes from `CURRENT` to `STALE` when any file in its `dependencies` list changes (SHA-256 comparison). The `verdict` field is NOT changed. `STALE` means "source changed; verdict may no longer reflect current state" — not "verdict was wrong."

**Supersession:** When a new receipt is saved for the same `claim_id`, prior CURRENT receipts are set to `SUPERSEDED`. Superseded receipts are retained as an audit trail.

**accept-provisional invariant:** Calling `accept-provisional` on a constraint appends a resolution event but does NOT change the receipt's `verdict` from `UNVERIFIED` to `VERIFIED`. An unverified claim remains UNVERIFIED until a verified receipt is recorded.

**Test receipts:** Source-bound test execution records a `_tree_fingerprint` (SHA-256 of sorted git-tracked file paths and their content hashes) before and after the test run. `parse_success=False` is recorded when pytest output cannot be parsed; `passed=None` in that case. Exit code 0 alone does NOT produce a pass count.

**Cross-session recall:** `recall_summary()` output is bounded at ~8,000 characters (~2,000 tokens proxy). UNVERIFIED constraints appear as UNVERIFIED; they are never promoted by repeated mention.

---

## Stage 6 additions (2026-12-09)

**Verification basis.** A claim is verified only with basis `canonical` (deterministic check of inspectable evidence) or `human_attested` (the user confirmed: interactive terminal, or the user's own captured sentence). Evidence submitted by an agent is `agent_proposed`: it is recorded and displayed but never sets `verified`. See TRUST_BOUNDARY.md.

**Test-pass claims in `credence verify --claims`.** When a `credence test` receipt exists, the newest non-superseded receipt decides:

- CURRENT, 0 failed, 0 errors (and the same pass count if the claim gives one) → VERIFIED;
- STALE or INAPPLICABLE → STALE;
- failures, or a different count → CONTRADICTED.

Without any receipt, the artifact-based rules above apply.

**Claim extraction is sentence-bounded.** A config claim cannot absorb a neighbouring sentence, so it cannot hide a test-pass claim through span de-duplication.

**Source fingerprint.** It covers tracked *and* untracked, non-ignored files (`git ls-files --cached --others --exclude-standard`), excluding caches, virtual envs, build output and database files.

**Requirement enforcement.** A requirement blocks only if it is `enforced` (default for `credence remember`; `--advisory` opts out) and the requirement set is APPROVED or RECOVERED.
