# Changelog

All notable changes to credence-guard are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Changed
- **The advisory `[credence WARN] N unverified value(s) overlap` is now rare and relevant.** Observed on 26 Dec 2026: every warning in a session listed old user instructions registered as claims.
  - The observer registers only sentences that assert a checkable value (a number, version, duration or identifier). Requests, plans, to-dos, questions, harness markup and pasted logs are not registered. Hedged statements with no value ("probably a race condition") are no longer registered.
  - Overlap needs the claim's own number or identifier plus a shared content word. Shell, git and GitHub boilerplate (`gh`, `api`, `repos`, `comments`, `body`, `jq`, `echo`, `tmp`, `users`...) never counts. A claim with no number or identifier needs two shared words, one a domain keyword.
  - A claim warns only if it is from this session, was registered or touched within 7 days (`CREDENCE_WARN_MAX_AGE_DAYS`), or names a file the action names. Rows registered before this filter that are not checkable claims never warn.
  - Each claim is shown once per session unless the action names every value it states.
  - Warnings show the claim id and a short form cut at a word boundary.
- **Time budget.** The advisory registry check runs under a budget (`CREDENCE_ADVISORY_BUDGET_S`, default 3 s) and opens SQLite with a 1 s timeout. If the registry stalls, the advisory check is skipped and an `advisory_skipped` event is logged; the call is not failed. Formal requirement checks are unchanged and keep blocking.

### Added
- `credence doctor` reports the registry location and warns when it lives in a cloud-synced folder (iCloud Desktop/Documents, Dropbox, OneDrive, Google Drive).

## [1.3.4] — 2026-12-17

### Added
- **`credence approve --tests`**: locks the test files (`test_*.py`, `*_test.py`), every `conftest.py` and the pytest section of pytest.ini / pyproject.toml / setup.cfg / tox.ini, in the approved snapshot outside the repository. Interactive terminal only. While a lock exists, any change to a locked file (a weakened assertion or an added skip included), a removed file, or an added conftest.py / pytest configuration leaves "all tests pass" UNVERIFIED until you approve again. New test files are allowed.
- **`credence doctor`** reports the test lock, and whether Claude Code's own enforcement for Credence's state is configured (permission deny rule; Bash sandbox `denyWrite`), with the settings to add.
- **Self-guard (warn-first)**: the pre-action hook tells the agent when a tool call would write `.credence/` or the Credence home (Write/Edit by path; Bash by a pattern check on redirects, tee, `sed -i`, rm/mv including parent directories, cp destination, truncate, `git clean -x`) and logs `selfguard_would_block`. `CREDENCE_SELFGUARD=block` denies such calls; `off` disables the check.

### Changed
- "All tests pass" no longer verifies when the run used `PYTEST_ADDOPTS` (now recorded in the receipt), `-c` / `--config-file`, or `-o` / `--override-ini` on a collection setting; or, without a test lock, when test files were removed or renamed out of collection, or pytest configuration (including any conftest.py) changed, since the commit the run started from.

### Fixed
- The self-guard splits Windows paths correctly and compares paths case-insensitively on Windows.

## [1.3.3] — 2026-12-11

### Fixed (Windows, found by the new Windows CI job)
- Commands no longer fail with `UnicodeEncodeError` when their output is piped or redirected. The CLI now writes UTF-8.
- `credence approve` and other interactive prompts no longer treat stdin redirected from `NUL` as a terminal; they now also require a real console.
- `credence postcheck`, artifact checks and `credence init` diffs no longer crash when a file is on a different drive from the repository.

## [1.3.2] — 2026-12-11

### Added
- **The agent's own pytest runs now count against a "tests pass" claim.**
  - The post-action hook now also runs after Bash commands. When a command runs pytest, it reads pytest's summary line from the command's output.
  - If that line reports failures or errors, the run is recorded. `credence verify` then reports "All tests pass." as CONTRADICTED until the source changes or `credence test` records a passing run.
  - This covers `pytest | tail`, where the pipe makes the command exit 0 although tests failed. The hook also tells the agent at once that the summary shows failures.
  - A passing run the agent made itself is not recorded and never verifies a claim; only `credence test` can.

### Fixed
- Running the same `credence test` command twice within one second no longer drops the second receipt. Before, both runs got the same receipt id and the newer one was silently discarded, so `verify` could keep reporting the older (possibly STALE) result. Receipts recorded in the same second are now also listed in the order they were recorded.

### Upgrading
- Run `credence init` again in each repository. It updates the post-action hook's matcher from `Write|Edit|MultiEdit` to `Write|Edit|MultiEdit|Bash`. If you put that hook in a group shared with your own hooks, `init` leaves it unchanged and tells you.

### Known limitations
- If the output is cut so that pytest's summary line is missing (for example `| head -5` or `| grep -c`), the run cannot be read and is not recorded.
- Only pytest is read. Other runners (`npm test`) are not.
- Exactly when Claude Code delivers a Bash call that exits non-zero to PostToolUse is not documented. Both documented shapes (the output object and an "Exit code N" string) are handled.

---

## [1.3.1] — 2026-12-11

### Fixed
- **A narrowed test run no longer verifies "all tests pass".** Before 1.3.1, a passing `credence test` run limited by `-k`, `-m`, `--lf`, `--sw`, `--deselect`, `--ignore`, a node id, or paths that leave test files out produced VERIFIED for "All tests pass.".
  - Such a run is now reported as a partial run, and the claim is UNVERIFIED.
  - A claim with a count ("3 tests passed") is still checked against the count.
  - A failure in a partial run still contradicts the claim.
  - `credence test` prints `Scope: PARTIAL` when it records such a run.
- `credence verify` output wording:
  - the STALE header no longer says "from an older commit" (the cause is often an uncommitted edit);
  - the UNVERIFIED header no longer says "no matching evidence found" when evidence exists but does not establish the claim;
  - results based on a test receipt now show their one-line reason without `--verbose`.

### Known limitations
- Narrowing is read from the recorded command only. Selection set through `addopts` in config, or through `PYTEST_ADDOPTS`, is not detected.
- Commands that are not recognisably pytest (for example `make test`) are not judged.

---

## [1.3.0] — 2026-12-11

This is the first PyPI release of the requirement-enforcement and test-evidence work, developed from November to December 2026. Version 1.2.6 was skipped: its git tag exists from May 2026 but was never published.

### Added
- `credence init`: installs the hooks (prompt observer, pre-action check, post-action check) and the MCP server entry. It shows a diff, writes backups and can be run twice safely. `credence remove` undoes it.
- `credence doctor`: reports whether each hook has actually run, not just whether it is configured.
- Saved requirements:
  - `credence suggest`, `credence remember`, `credence approve`;
  - numeric bounds and exact values in YAML/TOML/JSON, file presence and absence, and dependency presence and absence in lockfiles.
  - Write, Edit and MultiEdit calls that contradict an approved requirement are blocked before they run.
- Test evidence: `credence test` records a pytest result bound to a fingerprint of the source files. The result is marked stale when the source changes.
- `credence verify --claims`: checks an agent's summary claims against repository evidence.
- `credence status`, `credence recall`, `credence confirm`.

### Changed
- Confirmation requires the user's own words naming both the claim and the value, or `credence confirm`. Third-person statements such as "the vendor confirmed…" verify nothing. Evidence the agent submits is recorded as proposed.
- A Bash command or notebook edit that names a protected file is blocked as UNEVALUABLE (a fail-closed stop). Values Credence cannot read are treated the same way.
- Test results are verified only on a clean pass. Unbound artifacts and rechecks that cannot be evaluated are labelled as such.
- The pre-action hook exits with code 1 when it fails to run, so `"onFailure": "block"` stops the call.
- The Rust `credence-gate` is deprecated. It does not enforce approved rules.
- Packaging:
  - SPDX licence metadata;
  - `requests` moved to dev-only dependencies;
  - MCP tools tested across fastmcp 1–4 and over stdio;
  - package and MCP registry descriptions reworded to match current behaviour.

### Known limitations
- Live Claude Code integration has been tested on macOS only. Linux and Windows have not been established.
- Completion claims are not intercepted automatically.
- Weakened tests are not detected.
- Not a security boundary.
- See KNOWN_LIMITATIONS.md.

---

## [1.2.5] — 2026-05-06

### Changed
- **`fastmcp` is now a hard dependency** — install command is `pip install credence-guard` (no `[mcp]` extra required). The MCP server is the primary interface; the extra was unnecessary friction.
- **MCP registry**: fixed `server.json` name casing (`io.github.Lakshmi-Chakradhar-Vijayarao/credence`) to match GitHub username.

---

## [1.2.4] — 2026-05-06

### Added
- `credence --version` / `credence -V` flag — prints installed package version.
- 6 missing tools added to CLAUDE.md quick reference: `credence_session_summary`, `credence_project_status`, `credence_scan_ghosts`, `credence_audit`, `credence_diff`, `credence_reset`.

### Fixed
- SECURITY.md: corrected "no per-session rate limit" claim — cap was already implemented at 500/session (`CREDENCE_MAX_CONSTRAINTS`).
- README: documented `CREDENCE_MAX_CONSTRAINTS` env var and `credence stats` / `credence feedback` CLI commands.

---

## [1.2.3] — 2026-05-06

### Fixed
- Added `anthropic` to `[dev]` extras so `test_mock_llm.py` integration tests can instantiate `ContextManager` without requiring a separate `pip install anthropic`.
- Added MCP registry ownership token to README for `registry.modelcontextprotocol.io` submission.

---

## [1.2.2] — 2026-05-06

### Fixed
- PyPI publish pipeline: removed broken OIDC trusted-publishing config (`environment: pypi`), switched to `PYPI_API_TOKEN` secret. v1.1.0 and v1.2.0 were published to PyPI for the first time.
- `CREDENCE_NO_LOG=1` opt-out added to `hooks.py` gate event log.
- Data storage documented in README and SECURITY.md (`epistemic_registry.db` + `~/.credence/events.jsonl`).

---

## [1.2.0] — 2026-05-06

### Changed
- **Observer two-tier marker architecture** — strong markers fire unconditionally; weak markers (`around`, `seems like`, `i guess`, `docs say`) now require a co-present numeric value before registering. Eliminates false positives like "wrap around the list" while adding `_NUMERIC_RE` fix (`\b` removed) to catch unit-glued numbers: `30s`, `5MB`, `50ms`.
- **Observer detection coverage**: 59% → 95% on a 22-phrase probe; false positive rate: 50% → 8%.
- **`TEMPORAL_J_SCORES`** extracted to `credence/temporal_patterns.py` — single source of truth, imported by both `mcp_server.py` and `__main__.py`.
- **Gate and scan display**: internal `[stale:…]` and `[AI-generated:…]` DB prefixes stripped at all user-facing output points.

### Fixed
- All 829 tests passing, 1 skipped. (22 tests removed: `test_enforce.py` and `test_manifest.py` covered `credence/enforce.py` and `credence/epistemic_manifest.py`, which were relocated to `experimental/`.)
- `CREDENCE_DB_PATH` → `CREDENCE_DB` in `credence/__main__.py` (canonical env var).
- Ruff: all 20 lint errors resolved (16 auto-fixed, 4 manual E701).

### Removed
- `evals/fcr_downstream_results.json` — v2 scorer (incorrect; contradicted canonical v3 result).
- `evals/compression_faithfulness_results_groq.json`, `_hf.json` — superseded by `compression_faithfulness_n50_results.json`.
- `evals/eqlr_compressor_results.json`, `evals/experiment_results.json` — superseded.
- `evals/data/`, `evals/training/` — DPO training pipeline (dormant; data on HuggingFace).
- `docs/LAUNCH.md`, `docs/MCP_REGISTRY_SUBMISSION.md` — internal process documents.
- `sdk/typescript/` → relocated to `experimental/typescript/` (Phase 2, not yet shipped).
- `credence/enforce.py`, `credence/epistemic_manifest.py` → relocated to `experimental/`.

### Added
- `paper/PAPER_DRAFT.md` — full arXiv-style research paper draft.
- `paper/figures/` — 6 publication-ready figures (PDF + PNG, reproducible generation scripts).
- `experimental/` — home for Phase 2 unshipped work with explicit README.
- `docs/README.md` — navigation index for the docs/ directory.

---

## [1.1.0] — 2026-05-06

### Added
- **Observer hook** (`credence/observer.py`) — passive `UserPromptSubmit` hook. Registers uncertain values before the model generates a single token. Zero API, zero config.
- **`credence_session_summary`** — plain-English digest of all unverified constraints for a session; structured for agent handoffs.
- **`credence_diff`** — detects epistemic contradictions between two texts/agent responses. Returns matched claims, contradictions, divergence score.
- **`credence_project_status`** — project-wide epistemic health across all sessions: `CLEAN / LOW_DEBT / MEDIUM_DEBT / HIGH_DEBT`.
- **`credence_scan_ghosts`** — flags constraints that match ghost heuristics (numeric + domain keyword, no documentation reference).
- **`credence_marker_health`** — diagnostic for marker precision; returns "insufficient data" until usage thresholds are met.
- **`credence_bandit_status`** — shows adaptive threshold learning state; returns "learning" below activation threshold.
- **`credence demo`** CLI entry point — 30-second smoke test, no API key required.

### Fixed
- All 851 tests passing, 0 failures.
- Stale count references corrected across all documentation.

---

## [1.0.0] — 2026-05-02

### Added
- **Faithfulness probe** — deterministic uncertainty-marker detection (0.017ms P50, 0% FCR). Blocks compression when uncertainty qualifiers are present in the segment being compressed.
- **11-tool MCP server** (`credence-server`) — zero API key, zero config. Drop-in Claude Code integration via `.mcp.json`.
- **Rust PreToolUse gate** (`credence-gate`) — 3.4ms native binary, 98× faster than Python hook. Blocks irreversible tool calls when unverified constraints overlap the planned action.
- **Generation-Time Scanner (GTS)** — annotates unverified numeric literals inline in generated code and prose before they ship.
- **Consistency Enforcer** — fires imperative enforcement when a user query keyword-overlaps a registered unverified constraint (≥2 non-stopword terms, synonym-expanded).
- **Truth Buffer** — injects all unverified constraints as epistemic context before every generation turn.
- **CredenceRegistry** — SQLite-backed constraint store with trajectory tracking, confidence decay, per-type decay rates, and cross-session memory.
- **CredenceMemory** — cross-session epistemic memory (`snapshot` → `recall_and_inject`).
- **`wrap()` API** — model-agnostic faithfulness wrapper for any `Callable[[str], str]` compression function.
- **`measure_fcr()`** — offline False Certainty Rate measurement utility.
- **`enforce()` / `CredenceViolation`** — decorator-based enforcement for functions that consume uncertain values.
- **EpistemicManifest** — session-level epistemic health summary.
- **EQL Benchmark** (n=50) — compression faithfulness study with confidence intervals. Haiku: 26% FCR → 0%. LLMLingua-sim: 70% FCR → 0%.
- **Epistemic Transport Protocol** spec (`docs/ETP_SPEC.md`, `etp_schema.json`).
- **Latency report** — all enforcement checkpoints measured. Worst-case P99 overhead: ~5.2ms (~0.10% of a typical Claude Opus API call).

### Architecture
- Zero API key required for all enforcement operations.
- All enforcement layers are deterministic string operations — no model calls at enforcement time.
- `CREDENCE_DB_PATH` / `CREDENCE_REGISTRY_PATH` env vars configure registry location (Rust gate and Python server both respect these).

---

## [Unreleased]

### Planned
- Pre-built `credence-gate` binary as PyPI platform wheel (removes `cargo build` requirement).
- GitHub Actions `credence-check` integration.
- ETP adoption in external agent frameworks.

### Already shipped (not yet tagged)
- Per-session constraint cap: 500 constraints/session default, override with `CREDENCE_MAX_CONSTRAINTS`. Implemented in `registry.py:register()`.
