# credence-gate (Rust) — DEPRECATED as an enforcement mechanism (2026-12-09)

This directory is kept for history and reference. It is **not** a supported enforcement path.

**Why**
- `src/main.rs` does not implement the approved-requirement contract.
- It does not read `.credence/requirements.json` or the approved snapshot. It does not evaluate proposed content against enforced numeric requirements, and it produces no `CONTRADICTED` / `UNEVALUABLE` / `INTEGRITY_ERROR` verdicts.
- It blocks on word overlap with unverified registry claims. That contradicts the supported policy: registry overlap is WARN-only, and only an approved requirement can block.
- Installing it next to (or instead of) the Python hook gives a different and weaker answer for the same action.

**Supported path**

`credence init` installs the Python PreToolUse hook (`python3 -m credence.hooks`, matcher `Write|Edit|MultiEdit|NotebookEdit|Bash`). That hook, together with the MCP `credence_gate` tool, is the only enforcement path. See `KNOWN_LIMITATIONS.md` (R11).

**Installer**

`credence-install-gate` / `python -m credence.install_gate` now print this notice and exit with status 2. Passing `--force-deprecated` still builds the binary for research comparison. It is not a recommended configuration.

**Status of the source**

The source is unchanged. It was not rewritten, and no fixes will be made to it.
