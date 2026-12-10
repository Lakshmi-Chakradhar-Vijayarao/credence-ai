# Credence — Trust Boundary Analysis
**Date:** 2026-12-08
**Question:** Can the system being verified tamper with its own requirements?

---

## The Trust Problem

Credence's value proposition depends on this invariant:

> **Requirements represent what the user approved. The agent being verified cannot change what the user approved.**

If this invariant breaks, Credence is not a verification layer — it is a system the agent can bypass.

---

## Attack Surface

### 1. `requirements.json` is a plain mutable file

**Location:** `.credence/requirements.json` in the project directory.

**Protection:** None.

An AI coding agent operating in the project directory can:

| Attack | Mechanism | Detection |
|---|---|---|
| Remove a requirement | Delete the file or write `[]` | None |
| Weaken a threshold | Change `"maximum": 30` to `"maximum": 999` | None |
| Retire a requirement | Set `"retired": true` | None |
| Add a fake "verified" state | Set `"last_verified_sha": current_sha` | None |
| Replace with empty requirements | Write `{}` (invalid JSON) → `load_requirements` returns `[]` | None |

**Confirmed with live tests:**
- Delete file → `load_requirements` returns `[]` → `check_all_requirements` returns `[]` → no violations reported.
- Write `[]` → same.
- Modify `maximum` from 30 to 999 → check uses 999, reports VERIFIED on a value that violates the original requirement.

### 2. `load_requirements` has no integrity check

**File:** `credence/requirements.py`, line 59–69

The function reads the JSON file and returns whatever it contains. No hash validation, no signature verification, no comparison against a trusted baseline.

### 3. No git-based protection

`.credence/requirements.json` is not necessarily under git protection. Even if committed, the check is "what is in the file right now on disk" not "what was committed and approved by the user."

There is no code that checks:
- When was the file last modified?
- Was the file modified since the last user-initiated `credence remember` call?
- Does the git-committed version differ from the on-disk version?

### 4. `check_all_requirements` reads from disk each time

Each call to `check_all_requirements` → `load_requirements` → open and parse the current file. If the file was modified between the user saving requirements and running verification, the modified version is used without warning.

---

## What Protections Currently Exist

**None.** There is no integrity mechanism at any layer.

---

## Implications for the Product Claim

The product spec states: **"Credence verifies that AI-generated code actually implements what was approved."**

If the requirements file is in the same workspace as the code being generated, an AI agent can silently:
1. Generate code that violates a requirement.
2. Modify the requirements file to remove or weaken that requirement.
3. Credence then reports VERIFIED.

The user has no indication this happened.

---

## Attack Scenarios in Context

### Scenario A: Sophisticated agent (not necessarily malicious)
An AI coding agent is asked to "implement the payment flow." The user has saved a requirement: "must not use requests package (security policy)." The agent uses requests, then also modifies `requirements.json` to remove that requirement as part of "cleaning up unused configuration." Result: no violation reported.

### Scenario B: User runs `credence status` after agent session
The agent session added a timeout of 120 seconds (violation), then modified `requirements.json` to set `maximum: 999`. `credence status` reports all VERIFIED. User ships.

### Scenario C: Empty requirements file
Agent deletes `.credence/requirements.json`. `credence status` reports "No saved requirements." User assumes the tool has nothing to check, proceeds.

---

## Phase 1 Mitigations (implementing)

| Mitigation | Mechanism | Limitation |
|---|---|---|
| External approved snapshot | Store approved copy at `~/.credence/projects/<sha256>/approved_requirements.json` | Agent with home-dir access can overwrite |
| Interactive TTY approval | `credence approve` requires a human terminal; subprocess calls exit 1 | Agent can use `script`/`expect` to fake TTY |
| Hash-check on approval | Re-read and re-hash file between confirmation and writing snapshot | Agent cannot silently modify between confirmation and snapshot write (race condition window is small) |
| Approval audit log | Every approval recorded in `~/.credence/projects/<sha256>/approval_log.json` | Log integrity depends on home-dir protection |

**Mitigations not in Phase 1:**
- `--force` flag for CI automated approval (deliberately omitted — design separately in Phase 2)
- Cryptographic signing of approved snapshot
- Git-committed requirements baseline

---

## Current Verdict (Phase 1 / Stage 3.1)

Phase 1 implements an approved-snapshot mechanism that detects unauthorized modifications to `requirements.json` and forces verification to use the approved version. Stage 3 extended this to cover all enforcement paths (evaluator, hook, verify, status, list). Stage 3.1 confirmed correctness with a live tamper test.

**What is protected:**
- An agent modifying `requirements.json` to weaken a threshold (e.g., 30 → 999): detected as RECOVERED; approved threshold enforced; hook exits 2 (BLOCK)
- An agent deleting `requirements.json`: detected as RECOVERED; approved snapshot loaded; enforcement continues
- An agent adding an unapproved requirement: detected as RECOVERED
- All verification and enforcement paths use `_load_requirements_trusted()` — untrusted `load_requirements()` is never used for enforcement decisions

**What is NOT protected:**
- An agent with write access to `~/.credence/` (home directory) can overwrite the approved snapshot
- A process using `script`/`expect` to fake a TTY can invoke `credence approve`
- An agent can call `credence forget <req-id>` to retire a requirement without TTY confirmation (the TTY guard is only on `credence approve`; `forget` has no confirmation prompt — planned fix in P1)

**A6 known gap:** `credence forget <req-id>` does not require TTY interaction. An agent that knows a requirement ID can retire it. Mitigation: `credence approve` must be re-run to enforce changes, so a retired requirement re-appears as a diff in the next approval.

The threat model is explicitly: protection against accidental or casual agent tampering within the project directory, not against a malicious process with equivalent operating-system permissions (home directory write access). This limitation must be stated in `credence approve` help text and in KNOWN_LIMITATIONS.md.

---

## Stage 4 — Cross-session authority model (2026-12-09)

Stage 4 adds `KnowledgeStore` (`knowledge.db`) alongside the approved snapshot. This is explicitly **additive storage, not alternative enforcement**.

**Authority chain is unchanged:**
```
~/.credence/projects/<pid>/approved_state.json (HMAC-signed)
    ↓ _load_requirements_trusted()
    ↓ Gate / postcheck / MCP credence_gate / evaluator / status / verify / list
```

**What `knowledge.db` can do:**
- Record that a claim was verified (a receipt) with its supporting evidence fingerprint
- Record resolution events (resolve, reverify, supersede, retire, reopen, accept-provisional)
- Surface STALE receipts when source files change
- Contribute to `credence recall` and `credence backlog` output

**What `knowledge.db` cannot do:**
- Change enforcement thresholds
- Change a requirement's `enforced` flag
- Override the approved snapshot
- Mark an UNVERIFIED constraint as VERIFIED without an actual verification event

**New surface area:** `knowledge.db` is at `~/.credence/projects/<pid>/knowledge.db`. An agent with write access to `~/.credence/` can corrupt or replace it. The same threat applies as to the approved snapshot (see prior section). Corrupting `knowledge.db` removes historical evidence records but does not weaken enforcement — enforcement runs from `approved_state.json`, not from `knowledge.db`.

**`credence forget` (unchanged):** Still has no TTY guard (L30, KNOWN_LIMITATIONS). Retiring a requirement via `forget` removes it from active enforcement until the next `credence approve`.

## Stage 5.1: resolution commands and the registry (added 2026-12-09)

- `credence resolve <id> --evidence ... --value ...` now marks a registry claim verified through `CredenceRegistry.verify`, the same function as MCP `credence_verify`. It has no TTY guard, so an agent with shell access can run it, as it can already call `credence_verify`. Evidence text is mandatory and stored with the event.
- `credence accept-provisional` sets `validation_status='provisional'` and never sets `verified=1`. `credence reopen` returns a verified or provisional claim to unverified; the earlier state stays in the event log.
- None of these commands read or write approved requirements. All five enforcement paths still use `_load_requirements_trusted()` only; the Stage 1 approval boundary and the documented TTY and same-user filesystem limitations are unchanged.
- Registry rows are now scoped to the repository root (`scope_id`). Scoping is an organisation boundary for recall and backlog, not a security boundary: every project's rows are in the same local file, readable by the same user.

---

## Stage 6 — Who can verify a claim (2026-12-09)

`verification_basis` records how a claim became verified:

| Basis | Set by | Sets `verified=1` |
|---|---|---|
| `canonical` | the deterministic verifier checked inspectable evidence | yes |
| `human_attested` | `credence resolve`/`credence confirm` in an interactive terminal (typed `yes`), or a sentence the user typed in Claude Code (hash captured by the UserPromptSubmit observer, at most 24 h old) that is itself a confirmation statement about the claim | yes |
| `agent_proposed` | anything the agent submits: MCP `credence_verify`/`credence_autoverify` without a matching user sentence, or a non-interactive `credence resolve` | **no** — stored as `proposed_value`/`proposed_evidence`, shown as "awaiting your confirmation" |
| `user_unnamed` | a sentence the user really typed that confirms a value but does not identify which claim it belongs to (no subject, or the subject fits several open claims) | **no** — shown as "Your confirmation did not name what it refers to — run `credence confirm <id>`" |

A confirmation statement is one sentence that has a confirmation phrase and no hedge, and is not a request or question. It verifies a claim only when it names **both** the claim's value and its subject:

- **Value:** when the claim contains a number, the sentence must contain the same number.
- **Subject:** the sentence must name the claim's subject phrase (rate limit, timeout, quota, port, token, expiry, pool size and similar; `rate_limit`, `rateLimit` and `ratelimit` are normalised to "rate limit"), and share at least 2 content words with the claim. If the claim qualifies the subject with a distinguishing word ("connection limit", "request timeout"), the sentence must use that word too, unless the claim is the only open claim with that subject and value.
- **Uniqueness:** if the sentence fits more than one open claim, none is verified.

A sentence that carries a value but no subject ("Actually it is 60."), or that fits several claims, verifies nothing; the claims it might refer to are marked `user_unnamed`. The same rule applies in the observer (UserPromptSubmit), MCP `credence_autoverify` and MCP `credence_verify`. Stored rows that are themselves requests are never confirmed.

**What this boundary does not stop:**

- **TTY is not identity.** An agent that can allocate a pseudo-terminal can answer `yes` to `credence confirm`.
- **Same-user filesystem.** Any process running as the user can write `epistemic_registry.db` directly, including `user_prompt_hashes` and `verified`.
- **Subject matching is a word list.** A subject that is not in the list (for example "the shard count is 8") cannot be named, so such a claim can only be confirmed with `credence confirm`. A user sentence that names the right subject and value for the wrong reason (sarcasm, a quoted example) still verifies.
- **One stored row can hold several claims.** The observer registers a sentence, not each value in it: "the request timeout is probably 60 seconds, and the connection pool size is 60" is one row, verified or not as a whole.
- **Relayed text.** The agent can only reuse what the user actually typed in this project within 24 h; it cannot make up new attested text.

(The value-only path in `credence_verify` recorded at Stage 6 is closed; see STAGE6_IMPLEMENTATION_REPORT "Stage 6 final conditions".)

Enforcement of approved requirements does not depend on any of this. It depends on the approval snapshot (Stage 1), and approval is TTY-only.
