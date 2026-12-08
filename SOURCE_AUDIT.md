# Credence — Source Audit
**Date:** 2026-12-08
**Audited by:** Complete read of all Python modules

---

## Existing modules — classification

### credence/registry.py — IMPLEMENTED AND TESTED ✓
**What it does:** SQLite-backed persistent constraint store
- `register()` — idempotent, per-session cap, type-decay rates
- `verify()` / `mark_contradiction()` — verification write-back with audit trail
- `list_uncertain()` / `list_verified()` / `get_all()` — query API
- `snapshot_to_project()` / `recall_project_memories()` / `inject_memories_into_session()` — cross-session memory
- `flag_ghost_constraints()` — ghost constraint detection (vendor claims without hedging)
- `get_effective_confidence()` — per-type confidence decay
- `extract_and_register_claims()` — Haiku-based auto-extraction (requires API key)
- Verification states: `validation_status` column (unverified / verified / disputed)

**Reusable for new product:** YES — the `constraints` table, verification states, and
cross-session memory are exactly the foundation needed for Credence Memory Lite.

**Gap for new product:** No concept of "project requirement" vs "uncertain constraint" —
both are stored as constraints. Need a new `requirement_type` or separate table for
user-approved project requirements.

---

### credence/mcp_server.py — IMPLEMENTED AND TESTED ✓
**What it does:** FastMCP server exposing 17 tools + 2 resources
- All existing tools (credence_register, credence_verify, credence_gate, etc.)
- Requires `fastmcp` package

**Reusable for new product:** YES — the registry it wraps is the foundation.
The MCP interface is the LLM-facing API. The new product needs a human-facing CLI.

---

### credence/observer.py — IMPLEMENTED AND TESTED ✓
**What it does:** UserPromptSubmit hook — passive claim detection from user messages
- Strong and weak uncertainty markers (comprehensive list)
- Domain keyword + number pattern detection (ghost constraint heuristic)
- Writes to registry, never blocks

**Reusable for new product:** YES — the marker lists and detection logic are reusable
for claim extraction from agent completion summaries.

---

### credence/hooks.py — IMPLEMENTED AND TESTED ✓
**What it does:** PreToolUse gate hook
- Reads pending constraints from registry
- Blocks tool execution if unverified constraints match the action
- Token/secret redaction before logging
- Exit code 2 = block, 0 = proceed

**Reusable for new product:** The blocking logic is MCP-specific.
For new CLI product, `credence verify` replaces the gate pattern.

---

### credence/context_manager.py — IMPLEMENTED
**What it does:** Truth Buffer (injects unverified constraints into system prompt)
- Ghost Truth Scrubber (removes false certainty language from model outputs)
- Contradiction detector (Opus-based, requires API key)
- J-proxy confidence scoring (heuristic, no API calls)

**Gap for new product:** This module is entirely LLM-session-oriented.
Not needed for the new repository inspection product.

---

### credence/memory.py — IMPLEMENTED AND TESTED ✓
**What it does:** Cross-session project memory (wraps registry snapshot/recall)
- `CredenceMemory` class with `snapshot()`, `recall()`, `inject()`
- Persistence across sessions via SQLite + project_id tagging

**Reusable for new product:** YES — this is the persistence layer for Credence Memory Lite.

---

### credence/temporal_patterns.py — IMPLEMENTED AND TESTED ✓
**What it does:** Temporal staleness detection
- API version patterns (v1, v2, /api/v3)
- Semver strings (1.2.3)
- Auth lifetime magic numbers (3600, 86400, 604800)
- Pricing patterns ($X.XX/unit)
- Variable assignment patterns (RATE_LIMIT=, TOKEN_EXPIRY=)

**Reusable for new product:** YES — the regex patterns are valuable for
detecting potentially stale configuration values in code diffs.

---

### credence/confidence_proxy.py — IMPLEMENTED
**What it does:** J-proxy heuristic (keyword-based confidence scoring, no LLM)
- Counts hedging markers, domain keywords, number patterns
- Returns j_score in [0, 1]

**Reusable for new product:** Partially — the domain keyword lists are valuable.
The j_score concept (epistemic uncertainty) doesn't directly map to new product.

---

### credence/wrap.py — IMPLEMENTED AND TESTED ✓
**What it does:** Wraps any compression function with faithfulness guard
- Measures qualifier conservation ratio (QCR)
- Used for evaluating compression/summarization faithfulness

**Reusable for new product:** LOW — this is research-facing, not product-facing.

---

### credence/envelope.py — IMPLEMENTED
**What it does:** EQL envelope (uncertainty zone classification: HIGH/MEDIUM/LOW)
- Thresholds: HIGH >= 0.75, MEDIUM >= 0.45, LOW < 0.45

**Reusable for new product:** LOW — the zone concept doesn't directly apply.

---

### credence/__main__.py — IMPLEMENTED
**What it does:** Minimal CLI (demo, stats, feedback subcommands)
- `credence demo` — 30-second smoke test
- `credence stats` — false-positive rate from usage
- `credence feedback 1|2|3` — tag gate block as TP/FP/skip

**Gap for new product:** Missing: `credence inspect`, `credence verify`, `credence remember`
These are the three new commands that constitute the product.

---

## What needs to be built (gaps for v1)

### 1. credence/inspect.py — MISSING
Repository inspection module:
- `git_state()` — committed, staged, unstaged changes via subprocess
- `find_evidence()` — locate test artifacts, config files, lockfiles
- `diff_summary()` — changed files with classification
- `check_evidence_freshness()` — associate artifact with git commit SHA

### 2. credence/verifier.py — MISSING
Claim verification engine:
- `extract_claims(text)` — parse completion summaries for verifiable claims
- `verify_test_claim(claim, artifacts)` → VerificationResult
- `verify_config_claim(claim, files)` → VerificationResult
- `verify_dependency_claim(claim, lockfiles)` → VerificationResult
- `verify_numeric_claim(claim, artifacts)` → VerificationResult
- `VerificationResult` dataclass: status, claim, evidence_path, detail

### 3. credence/requirements.py — MISSING
Project requirement registry:
- Separate from constraint registry — these are user-approved, machine-checkable
- `Requirement` dataclass: id, text, check_type, file, key, value, created_at, last_verified_sha
- CRUD: add, list, get, retire
- `check_requirement(req, repo_path)` → VerificationResult

### 4. credence/regression.py — MISSING
Regression detection:
- `files_affecting_requirement(req)` — which files a requirement depends on
- `mark_stale_on_change(changed_files, requirements)` — STALE state management
- `recheck_stale(requirements, repo_path)` → list[VerificationResult]

### 5. CLI expansion — PARTIAL
Need to add to `credence/__main__.py`:
- `credence inspect` — calls inspect.py
- `credence verify [--claims FILE]` — calls verifier.py + regression.py
- `credence remember` — interactive requirement capture
- `credence status` — lists saved requirements and their last state

### 6. Test fixtures — MISSING
Reproducible git repository fixtures for B01–B20 benchmark scenarios.

---

## What exists in Numtrace that is reusable

From audit of `/Users/chakrivijayarao/Desktop/numtrace/src/numtrace/`:
- `core/extract.py` — number extraction with context (reusable for numeric claim verification)
- `core/match.py` — numerical matching with tolerance handling (reusable)
- `core/provenance.py` — source-to-claim linking (reusable)
- Version: 0.2.0 (fixed today)

For v1 Credence: use Numtrace's number extraction to verify numeric configuration claims
(e.g. "timeout is set to 30 seconds" → find numeric literal in config file).

---

## What is NOT being brought into v1

- context_manager.py Truth Buffer (LLM-session-specific)
- confidence decay / j_score / zone system (not relevant for repository verification)
- Thompson sampling bandit (requires 100+ sessions of data)
- Marker weight learning (requires 200+ sessions)
- GatedRAG integration (evaluator failures not yet root-caused)
- wrap.py faithfulness measurement (research tool)

---

## Current test coverage

- Unit tests: 792 passed, 1 skipped — registry, observer, gate, hooks, wrap, probe
- Integration tests: mock LLM, session mock
- Security tests: present
- Missing: tests for inspect, verifier, requirements, regression (not yet built)
