# Credence — Known Limitations

This document records verification gaps that are known, understood, and not yet addressed.
It exists so users know the boundaries of what Credence can and cannot guarantee.

---

## Verification coverage

### L1: Claim extraction covers ~8-10/10 common agent phrases (precision not fully measured)

Extraction uses regex patterns. Stage 2 added 7 new `_CONFIG_PATTERNS`. Coverage for the 10-phrase
benchmark set is now ~8-10/10. Precision is not fully measured: some patterns (e.g. `{0,3} words is N`)
may match non-domain sentences like "Python version is 3". Vague or unusual phrasing may still not
match. When 0 claims are extracted from substantial text, Credence warns explicitly rather than
implying all claims were verified. Use `credence remember` to register explicit requirements that
survive across sessions and don't depend on extraction.

### L2: No semantic understanding of natural language claims

Credence matches patterns, not meaning. "The timeout won't be a problem" does not register
as a claim about the timeout value. "latency is fine" does not produce a numeric claim.

### L3: Config extraction covers YAML, TOML, .env, JSON files

Binary configs, proprietary formats, and deeply nested structures may produce incomplete
`numeric_values`. Use `--file` with dotted key paths (e.g. `server.timeout`) in requirements
to target specific keys explicitly.

---

## Integrity protection boundary

### L4: Tamper detection requires the agent to be confined to the project directory

The approved-reference mechanism stores the trusted snapshot at
`~/.credence/projects/<project-id>/approved_requirements.json`. An agent that can write to
the user's home directory can bypass this protection. Credence is designed for agents
operating within a single project directory.

### L5: No cryptographic signing

The approved snapshot is a plain JSON file. It is not signed or hash-linked to a chain of
custody. A sufficiently privileged process can modify it. Cryptographic signing is a future
enhancement.

---

## Test verification

### L6: Test artifacts must exist and be fresh

`credence verify --claims "all tests passed"` only returns `VERIFIED` if a test artifact
(pytest XML or similar) exists and was written after the most recent commit. If tests have
not been run, the result is `UNVERIFIED`, not `VERIFIED`.

### L7: Weakened tests are caught only with a test lock

Without a lock, Credence does not analyze test contents: a loosened assertion or an added skip
followed by a passing run gives a valid receipt. It does refuse "all tests pass" when, compared
with the commit the run started from, test files are missing or renamed out of pytest's default
collection, or pytest configuration changed (pytest section of pytest.ini / pyproject.toml /
setup.cfg / tox.ini, or any conftest.py), or the run used `PYTEST_ADDOPTS`, `-c` / `--config-file`,
or `-o` overrides of collection settings. Limit: a change committed before the run is the new
baseline and is not seen.

With `credence approve --tests` (1.3.4), the user-approved lock is the baseline instead of the
commit: any change to a locked test file, conftest.py or pytest section, and any added conftest.py
or pytest configuration, leaves "all tests pass" UNVERIFIED until the user approves again. Credence
reports *that* a locked file changed; it does not judge whether the change is acceptable. New test
files are allowed.

### L7a: Self-protection is a pattern check, warn-first (1.3.4)

The PreToolUse hook flags agent writes to `.credence/` and the Credence home. Write/Edit are judged
by target path; Bash by command text (redirection, tee, `sed -i`, rm, mv, cp destination, truncate,
`git clean -x`, deleting a directory that contains the state). Default mode warns the agent and logs
`selfguard_would_block`; `CREDENCE_SELFGUARD=block` denies; `off` (or
`CREDENCE_ALLOW_STATE_WRITES=1`) disables. `.claude/` is left to Claude Code, which protects it.
OS-level enforcement: Claude Code permission deny rules and the Bash sandbox (`credence doctor`).

### Non-goals (closed, not planned)

Credence's threat model is accidental or casual agent shortcuts inside one project
(TRUST_BOUNDARY.md). The following matter only against a deliberately adversarial process and are
not planned; use the Claude Code sandbox, managed settings or CI for that:
- following `cd` earlier in a command, or paths built from variables at run time;
- writes by scripts, interpreter one-liners (`python -c`) or unusual tools;
- semantic analysis of whether a test change weakens the test;
- pytest settings written as dotted keys under a plain `[tool]` table.

New checks are added only for failures observed in real use.

---

## Configuration verification

### L8: Ambiguous keys require dotted paths

If multiple config keys share the same terminal segment (e.g. `server.timeout` and
`client.timeout` both end in `timeout`), the verifier returns `UNVERIFIED` and asks for
a dotted path. Use `credence remember numeric_max --file config.yaml --key server.timeout`
to specify precisely.

---

## Dependency verification

### L9: No transitive dependency tracking

Credence checks whether a package name appears in the top-level lockfile. It does not analyze
transitive dependencies. A package required only transitively will not be detected by
`dependency_present`.

---

## Credential redaction

### L10: Redaction is best-effort, not exhaustive

The `_SECRET_RE` pattern matches common secret patterns (api_key, token, password, etc.)
but cannot guarantee that all sensitive values are redacted from diffs. Do not rely on
Credence as a secret scanning tool. Use a dedicated tool (e.g. git-secrets, truffleHog)
for secret detection.

---

## Phase 1 scope limits (added 2026-12-08)

### L11: Completion claim verification requires explicit invocation

The `PostToolUse` hook fires after file writes, not after assistant messages. An agent saying "all 48 tests passed" produces a completion claim that is not automatically checked by any hook. Use `credence verify --claims "all 48 tests passed"` to check manually. Automatic completion claim verification is deferred pending confirmation that a suitable hook event exists in Claude Code.

### L12: Rust hook remains a heuristic pre-filter in Phase 1 — SUPERSEDED by R11 (Rust gate deprecated 2026-12-09)

The Rust `credence-gate` hook uses token overlap and synonym expansion to block writes. It does not call `find_evidence()` or produce typed verdicts. Latency must be measured before deciding whether to add evidence-based checking. Until measured, the Rust hook is a first-pass filter only; the Python MCP gate is the semantic verification path.

### L13: `--force` flag not available for `credence approve` in Phase 1

Automated CI approval is deferred. Only interactive terminal approval is supported. This means CI pipelines cannot call `credence approve` automatically. A Phase 2 mechanism will address authorized CI approval separately.

### L14: Approval TTY check is not a cryptographic boundary

`sys.stdin.isatty()` prevents casual subprocess invocation but does not prevent a process using `script` or `expect` to fake a TTY. The threat model is accidental/casual agent approval, not a malicious process with equivalent OS permissions.

### L15: ELM graduation flow (session constraint → project requirement) is Phase 2

In Phase 1, project requirements persist via the JSON file and approved snapshot. Session constraints persist in SQLite. Automatic graduation (verified constraint → requirement) requires the ELM bridge, which is deferred. Use `credence remember` manually to promote a verified value to a project requirement.

### L16: Ghost constraints (auto-registered via CLAUDE.md heuristic) are ABSTAIN only

The ghost constraint heuristic registers numeric + domain keyword statements. Under Stage 2 classification, these register as `statement_role=unknown, property_type=unknown`, which produces `ABSTAIN` (allow and record) rather than a block or warning. This prevents ghost constraints from causing false interruptions on legitimate provisional engineering choices.

---

## Stage 2 scope limits (added 2026-12-08)

### L18: Test artifact freshness is mtime-based (not SHA-bound)

VERIFICATION_CONTRACT.md §7 specifies SHA-based freshness. The current implementation compares artifact mtime against the HEAD commit timestamp. `is_fresh=None` (Jest artifacts, no-git repos) now returns UNVERIFIED rather than reaching VERIFIED. Full SHA-bound freshness would require embedding a commit SHA in the artifact or a sidecar file, which pytest does not do natively. This is a heuristic approximation, not the strict contract.

### L19: Config evidence is not scoped to a single file unless a file is specified

VERIFICATION_CONTRACT.md §5 requires evidence to be scoped to `file_path + claim_key`. When a claim does not specify a file (e.g., `"timeout is 30"` with no file context), the verifier searches all discovered config files and returns VERIFIED on the first unique key match. This can produce a VERIFIED result from a fixture or unrelated config file. Use `credence remember numeric_max --file config.yaml --key timeout --max 30` for deterministic scoping.

### L20: `numeric` claims (benchmark improvements) remain property_type="behavioral"

Claims extracted from improvement phrases (e.g., "throughput improved by 40%") are classified as `property_type="behavioral"`. EXTERNALLY_UNVERIFIABLE applies only when property_type="vendor" is explicitly set. Behavioral claims against local benchmark files reach VERIFIED/CONTRADICTED normally. The classification reflects that "behavioral" claims are checkable against local benchmarks, not external systems.

### L21: Unparseable lockfile formats do not prevent false VERIFIED on dependency_absent

If a repo has both a parseable lockfile (e.g., `requirements.txt`) and an unparseable one (e.g., `Cargo.lock`), `full_lockfile_packages` only contains the parseable lockfile. A `dependency_absent` VERIFIED result names the lockfiles actually checked in its evidence_detail. Users should verify the scope_note to confirm all relevant lockfiles were covered.

### L17: Evidence scope requires explicit file path in claim

Evidence lookup is scoped to the specific file named in the claim. If a claim does not specify a file (e.g., "timeout is 30" with no file context), the verifier cannot scope the evidence search and returns `UNVERIFIED`. Use `credence remember numeric_max --file config.yaml --key timeout --max 30` to establish a file-scoped requirement that can be deterministically checked.

### L23: SHA binding is required for VERIFIED; mtime evidence alone produces UNVERIFIED

`VERIFIED` on a test-pass claim requires the artifact to carry `commit_sha == state.head_sha`.
Modification times are supplementary diagnostic signals only (VERIFICATION_CONTRACT §7):
- `source_mtime > artifact_mtime` with uncommitted source → STALE (definitive)
- uncommitted changes with artifact appearing newer → UNVERIFIED (inconclusive — may have been touched)
- `is_fresh=True` (mtime ≥ commit_time) with no SHA → UNVERIFIED (mtime is not proof of freshness)

The path to test VERIFIED today is `credence test -- <cmd>`, which embeds the source-state
fingerprint (`_tree_fingerprint`) in the test receipt. Test-pass claims against arbitrary artifact
files (without `credence test`) remain UNVERIFIED.

---

## Stage 3.1 clarifications (added 2026-12-09)

### L24: `credence forget` has no TTY guard

`credence forget <req-id>` retires a requirement without requiring interactive terminal confirmation. An agent that knows a requirement ID can call it. The TTY guard applies only to `credence approve`. Mitigation: the approved snapshot records what was approved; a retired requirement shows up as a diff in the next `credence approve` session, flagging the change to the user. A TTY guard on `credence forget` is planned for a future sprint.

### L25: `credence doctor` integration status check is based on static config inspection

`credence doctor` reads `.claude/settings.json` at the time of invocation. It does not verify that hooks are actually firing or producing the correct responses. A settings.json entry that is misconfigured (wrong command path, wrong event name) will show as "configured" in doctor output but fail silently at runtime. Use `credence stats` to verify real firing from actual usage.

### L26: Duplicate claim extraction from overlapping regex spans (fixed in Stage 3.1)

Earlier versions could produce multiple claims from the same text span when multiple `_CONFIG_PATTERNS` matched overlapping positions (e.g., "timeout is set to 30" matched by both pattern 1 and pattern 5 with different subjects). Fixed in Stage 3.1 via span-overlap deduplication. Semantically distinct claims at non-overlapping positions are still extracted separately.

---

## Stage 4 scope limits (added 2026-12-09)

### L27: `knowledge.db` corruption is not auto-recovered

If `~/.credence/projects/<pid>/knowledge.db` is corrupted (not valid SQLite), `KnowledgeStore.__init__` raises `sqlite3.DatabaseError`. No automatic reinitialisation is attempted. Recovery requires manually removing the corrupted file: `rm ~/.credence/projects/<pid>/knowledge.db`. Evidence receipts and test receipts stored before corruption are lost.

### L28: Schema migration not yet implemented

`knowledge.db` schema version is 1. If a future Credence version changes the schema, upgrading requires a migration tool that is not yet implemented. Users who have an existing `knowledge.db` from version 1 will need to either keep the old schema or manually migrate.

### L29: `credence test` requires a git repository

`_tree_fingerprint` calls `git ls-files` to enumerate tracked files. In a non-git repository the fingerprint degrades to an empty hash, causing all test receipts to be STALE on the next run. Use `git init` and commit files before using `credence test`.

### L30: `credence forget` has no TTY guard

`credence forget <req-id>` does not check `sys.stdin.isatty()`. An automated agent can retire a requirement without terminal interaction. This is intentional for scripted use cases but means the TTY guard applied to `credence approve` is not present here.

### L31: `_parse_pytest_output` matches one format

The parser expects `"N passed[, M failed][, K skipped] in X.Xs"`. Custom pytest output plugins, verbose mode, or non-English locales may not match. When parsing fails, `parse_success=False` is recorded; the CLI shows a warning and reports the raw exit code. The receipt is preserved but counts are absent.

### L32: `accept-provisional` does not set a re-verification deadline

`credence accept-provisional <id> --reason "..."` records the resolution event but does not create a time-bounded obligation to re-verify. The constraint remains UNVERIFIED indefinitely. No calendar or deadline integration is planned for Phase 1.

---

## Stage 5 findings (added 2026-12-09)

### L33: Registry not project-scoped (P1-1)

**RESOLVED (Stage 5.1):** new rows carry `scope_id` (hash of repo root); backlog, recall and MCP recall filter by it. Legacy rows stay unscoped and hidden, with a count line.

`epistemic_registry.db` stores all constraints with `project_id = NULL`. All projects on the same machine share one registry. Cross-session recall and backlog commands cannot isolate project-relevant claims. Resolution: populate `project_id` on `register`, filter on query. Required before public release.

### L34: Assurance backlog is 100% noise in current state (P1-2)

**RESOLVED (Stage 5.1) by scoping:** credence-ai's backlog went from 16 + 481 to 2 + 2 items, 506 legacy rows hidden. The remaining items come from `tests/tests.py` writing into the real registry (see L44).

505 of 505 unverified constraints are non-domain content (ML training logs, IDE context blocks, task notification JSON, agent synthesis text). The root cause is `credence_autoverify(text=user_message)` storing full message text rather than extracted claims. The backlog cannot be used as intended until either (a) extract-before-store is implemented or (b) project-scoping (L33) is in place to filter to relevant claims. Required before public release.

### L35: `modified_during` display is a false positive (P1-3)

**RESOLVED (Stage 5.1):** display reads the actual flag; a run with `modified_during=1` or unparsed output is stored as `INAPPLICABLE`, not CURRENT (P1-6).

`__main__.py:910` checks `hasattr(result, 'stdout')` which is always True. Every test receipt display shows "YES — WARNING: source changed during test run" regardless of the actual `modified_during` DB value. The DB correctly records `0` when source is unchanged. One-line fix: check `result.modified_during` (or equivalent attribute). Required before public release.

### L36: `resolve` and `accept-provisional` do not close the verified loop (P1-5)

**RESOLVED (Stage 5.1):** `resolve` requires `--evidence` and `--value` and marks the claim verified via `CredenceRegistry.verify`; `accept-provisional` sets `validation_status='provisional'` and never `verified=1`; `reopen` returns either to unverified.

`credence resolve <id>` records a resolution event in `knowledge.db` but leaves `verified=0` in the registry. The constraint remains UNVERIFIED in `credence backlog` and `credence_constraints` after resolution. The only path to `verified=1` is MCP `credence_verify`. Required before public release.

### L37: Hooks require manual configuration; not configured by default (P1-4 related)

**PARTLY RESOLVED (Stage 5.1):** hook failures now print `Credence enforcement inactive: ...` to stderr and log an event (exit 0). Hooks still need manual configuration.

The core enforcement path (PreToolUse hook → requirement check → block) is inactive until a developer manually adds hook entries to `settings.json`. `credence doctor` shows the missing configuration and the config snippet to add, but does not apply it automatically. If hooks are misconfigured, `except Exception: pass` in `hooks.py:257` silently degrades enforcement with no warning. The developer cannot distinguish "no violations" from "enforcement inactive." Fix: emit a stderr warning on evaluator import failure.

### L38: 181 orphan test knowledge.db files (P2-2)

Each `credence test` invocation or unit test run that uses `KnowledgeStore` creates a 57KB `knowledge.db` in `~/.credence/projects/{id}/`. No cleanup mechanism exists. After running the test suite, 181 orphan DBs totalling 9.9 MB were found. These are persistent and not removed between runs.

### L39: Extraction recall at 0.38 on 20-example eval set (P2-3)

Claim extraction misses approximately 62% of genuine domain claims. Categories missed include pricing, dependency, version, SLA, and approximation phrases. The 20-example eval set is small; the true recall rate on production agent output may differ. Use `credence remember` to register explicit requirements that do not depend on extraction.

### L40: Untracked file changes not detected in source fingerprint

`_tree_fingerprint` calls `git ls-files`, which only enumerates tracked files. A source change consisting entirely of new untracked files (not yet staged) will not change the fingerprint. Test receipts will appear CURRENT when the source contains new untracked files that affect test behavior.

## Stage 5.1 findings (added 2026-12-09)

### L41: Legacy registry rows are hidden, not attributed

Rows written before repository scoping have `scope_id = NULL`. They are excluded from every project's backlog and recall, with a one-line count. There is no command to attribute them to a project.

### L42: Registry stores raw text; redaction is at display time

Backlog and recall redact credential patterns before printing. The registry database itself still holds what the user or agent stated, unredacted.

### L43: `credence resolve` is agent-invocable

`credence resolve` has no TTY guard; any process with shell access can mark a registry claim verified, provided it supplies evidence text. This matches MCP `credence_verify`. It cannot change approved requirements.

### L44: ~~Running the test suite writes into the repository's registry~~ — RESOLVED 2026-12-09 (integrity repair)

`tests/tests.py` (S27–S30) called MCP tools with the default `epistemic_registry.db` in the repository. Now: the script sandboxes itself when run directly, and while `CREDENCE_TEST_ROOT` is set `CredenceRegistry`/`KnowledgeStore` refuse any database outside the sandbox or the system temp dir (`credence/_resolve.py:assert_test_isolation`). `tests/conftest.py` fingerprints the live registry and `~/.credence` before and after each pytest session and fails the run on any change. The 5 rows and 3 prompt hashes written on 2026-12-09T09:10:40Z (sessions s27–s30, scope `ab43af9d49cb`) are still in the live file; deleting them needs the owner's approval.

### L45: Disputed registry claims are not shown as contradictions in recall

Recall's "Active contradictions" section checks `validation_status == "CONTRADICTED"`; the registry writes `disputed`. Disputed claims therefore do not appear in that section.


---

## Stage 6 (2026-12-09)

- **S1 — ~~Final build has no real-agent run.~~** Resolved in the Stage 6 final conditions: three headless Claude Code sessions ran on the final build (STAGE6_IMPLEMENTATION_REPORT).
- **S2 — ~~Value-only attestation path~~** closed: a confirmation must name the claim's subject and value, and fit exactly one open claim (TRUST_BOUNDARY). Remaining limits: the subject vocabulary is a fixed word list; a sentence holding several claims is stored and verified as one row.
- **S3 — Interactive terminal is not identity;** same-user processes can write the local database.
- **S4 — Observer heuristics are pattern-based.** Requests and questions are no longer registered by the number + keyword rule. That means "Set the timeout to 30 seconds." is no longer recorded, while "we set MAX_RETRIES to 5" still is. Uncertainty phrased without hedges, vendor attribution or numbers is missed.
- **S5 — Whole-message fallback** registers at most 300 characters.
- **S6 — "Modified during" detection** compares fingerprints before and after a test run; a change reverted mid-run is not detected.
- **S7 — Redaction is pattern-based.** Unusual credential formats can pass. Opaque strings are redacted only at 40+ characters with mixed case and digits.
- **S8 — `init`/`remove` leftovers.** Backups (`*.credence-backup-*`) stay in `.claude/` and `.git/info/`. `remove` on a repository that had no settings leaves `{}` and `{"mcpServers": {}}` behind.
- **S9 — `--delete-knowledge`** does not delete `.credence/requirements.json` (it is part of the repository).
- **S10 — Store directory permissions** are reset to 0700 by the owner's process; only a read-only store *file* is reported as inaccessible.
- **S11 — MCP recall is voluntary;** `doctor` always reports it as unconfirmed.
- **S12 — ~~`tests/tests.py` failures do not fail pytest~~** — resolved 2026-12-09: pytest no longer imports the script; `tests/unit/test_legacy_suite.py` runs it in a sandboxed subprocess and fails on a nonzero exit. S32-D1 still fails: it asserts the label "AI-generated" in scan annotations, which commit 928154a strips by design (see integrity repair section).
- **S13 — Resolved 2026-12-09 (see L44):** direct runs of `tests/tests.py` no longer touch the real registry. The 5 legacy rows from sessions s27–s30 remain in this repository's `epistemic_registry.db` until the owner approves deleting them.
- **S14 — `credence` with no arguments prints usage;** the demo is now `credence demo`.
- **S15 — RESOLVED 2026-12-09 (closure pass).** The system Python now has `credence-guard 1.2.5+maint.20261209`, built from this working tree (it replaced 1.2.2). `credence init` still writes the absolute interpreter path into hook commands, so hooks use whichever environment ran `init`.

---

## Integrity repair pass (2026-12-09)

Enforcement boundary after the repair (full matrix: `research/audit/INTEGRITY_REPAIR_2026-12-09.md`). A *protected file* is one named by an enforced numeric requirement in an approved snapshot.

- **R1 — Bash and NotebookEdit are not interpreted.** They are blocked whenever the command / notebook path names a protected file (full path or basename), including read-only and git commands (`cat config.yaml`, `git diff config.yaml`, `git add config.yaml`): use Read, or let the user run them. A script that writes the file, a variable or glob that expands to it, or a different spelling of the path is not detected.
- **R2 — Unit-suffixed values are not converted.** `timeout: 60s` on an enforced key is blocked as unevaluable, even when it complies. Write a plain number, or change the requirement.
- **R3 — Removing the enforced key is not evaluated.** A change with the key absent produces no receipt.
- **R4 — A requirement is tied to its file name.** `config.yml` is not protected by a requirement on `config.yaml`.
- **R5 — The approved snapshot can still be overwritten by the agent** (unchanged; TRUST_BOUNDARY).
- **R6 — Requirements without a `file`** are evaluated when content parses, but do not make unparseable content fail closed.
- **R7 — In an opted-in repository (approved snapshot file exists), INTEGRITY_ERROR blocks every Write/Edit/MultiEdit/NotebookEdit/Bash** until `credence approve` is rerun. Without a snapshot, an unreadable `requirements.json` is advisory: a WARN for file writes plus a user-visible message, nothing for Bash (previously Write/Edit were blocked in that case).
- **R15 — An unreadable Credence home reads as "not opted in".** Enforcement is then inactive (reported), not fail-closed.
- **R8 — The MCP gate's Bash check reads the agent-written `arguments_summary`.** A summary that omits the file name is not checked.
- **R9 — Authority boundary (closure pass).** Third-person confirmations no longer attest: "The vendor confirmed the limit is 50", "Stripe verified it", "Bob said…", "according to…", "as per…", and quoted text do not verify anything. A confirmation verb counts only when the user is its subject: sentence-initial ("Confirmed: 50"), first person ("I checked, it's 50"), or a sentence-final affirmation after a first-person subject or a value ("…3600 seconds confirmed."). Anything ambiguous stays unverified until `credence confirm <id>`. Rule-based only (no NLP model): unusual phrasings can still fall either side.
- **R10 — Visibility is repository-wide.** The gate, `credence_constraints`, scan and autoverify see open claims from every session in the repository (needed so hooks and MCP tools agree). `credence_reset(session_id)` clears only that session's rows; `credence_session_summary` stays session-scoped and reports `repository_unverified_count` separately.
- **R11 — The Rust `credence-gate` is DEPRECATED (2026-12-09)** as an enforcement mechanism. It does no requirement evaluation and blocks on registry word overlap, contrary to the WARN-only policy. `credence-install-gate` refuses unless `--force-deprecated` is given; the source is preserved unchanged (`credence_gate/DEPRECATED.md`). `credence init` installs the supported Python hook.
- **R12 — Hook exceptions outside the evaluator** (payload resolution, output) still exit 1, which Claude Code treats as non-blocking (audit M5; not changed).
- **R13 — `tests/stress_full.py` is RETIRED.** It targets APIs removed in May 2026 (last run 65 passed / 75 failed / 5 skipped, `research/audit/stress_full_results_2026-12-09.log`). Still-relevant assertions moved to `tests/unit/test_stress_migrated.py`; its two active defects (ST-4 shared-connection concurrency, ST-14-C one-sided diff values) are fixed. Inventory: `research/audit/STRESS_SUITE_INVENTORY_2026-12-09.md`.
- **R14 — Installed package vs checkout.** The live install is the closure-pass wheel (`research/audit/install_2026-12-09/`). Three things can still differ:
  - `credence-server` processes started before 2026-12-09T10:18:44Z run old code until the MCP connection is restarted.
  - `python3 -m credence…` run with this repository as cwd imports the working tree, not site-packages.
  - Three stale editable installs (`credence-ai 2.0.0`, `credence-runtime 0.2.0`, `epistemic-stack 0.2.0`) point at this checkout. Their RECORD files also list `bin/credence-server` and `bin/credence`, so uninstalling them would delete the launchers.
- **R18 — Large open-claim backlog (possible usability concern).** The live registry for this repository holds 500 open, unverified claims in one session (`5e7eaea5_auto`). `credence_constraints` and the gate's overlap check see all of them, which may make warnings noisy. This is recorded only. It is not an authorization for bulk cleanup or a new feature. The 33 event-log rows of the 8 removed test records are kept as historical audit evidence.
- **R17 — Dependency range (updated 2026-12-10).** `fastmcp>=1.0.0` stays unbounded. The full suite and a stdio MCP test pass on four selected versions: fastmcp 1.0, 2.14.7, 3.4.13 and 4.2.8 (with mcp 1.27–2.3). That is evidence for those versions only. Other releases, including later ones, are untested. Tests call tools through `tests/_mcp_compat.py`, because fastmcp 2.x wraps decorated tools in a `FunctionTool`.
- **R19 — `credence/providers.py` is an internal evaluation helper.** It ships in the wheel, but it is not a supported interface. It needs `requests`, which only the `dev` extra installs, so `import credence.providers` fails on a plain install. Nothing in the supported runtime imports it.
- **R20 — Which code the hooks run.** `python3 -m credence.hooks` puts the working directory first on `sys.path`. A command run from the repository root therefore loads the working tree. Run from inside `credence/`, its imports fail, because `credence/inspect.py` shadows the standard library's `inspect`. `python3 -I -m credence.hooks` loads the installed package from any directory. Since 2026-12-10 the pre-action hook exits 1 when it cannot evaluate a call: the evaluator fails to import or raises, the input is not a JSON object, or an unexpected error occurs. Claude Code proceeds by default and blocks under `"onFailure": "block"`. Failures that happen before the hook's own code runs (the interpreter is missing, or `credence.hooks` itself fails to import) already exit non-zero. Still exit 0: the advisory registry-overlap check, when it fails, and the observer and post-action hooks, whose failure policy is unchanged.
- **R16 — CONTRADICTED is not UNEVALUABLE.** A block shows which applies. CONTRADICTED means the proposed value was read and violates an enforced requirement. UNEVALUABLE means the action touches a protected file but Credence could not read the value: Bash, NotebookEdit, unit suffixes, unparseable or duplicate-key content. An UNEVALUABLE block is fail-closed, not evidence of a violation. The post-hook and `credence postcheck` report it as "could not be evaluated; compliance is not established". Indirect writes (scripts, generated files, other tools) and unit conversion remain out of scope (R1, R2).
- **R21 — Advisory warning scope (Unreleased).** The registry-overlap WARN covers only claims that state a checkable value (number, version, duration, identifier). A hedge without a value is not registered and never warns. A claim from another session older than 7 days (`CREDENCE_WARN_MAX_AGE_DAYS`) warns only if it names a file the action names; a claim shown once in a session is not repeated unless the action names all its values (for a claim with one number this means it repeats whenever that number matches). If the registry cannot be read within `CREDENCE_ADVISORY_BUDGET_S` (default 3 s) the advisory check is skipped silently and logged as `advisory_skipped`. No false-alarm rate is measured in production: the 30-action offline benchmark described in the change is a small, hand-labelled sample.
