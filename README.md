# Credence

Credence helps AI coding agents remember your decisions, catch supported requirement violations and verify their work against evidence that still applies.

[![PyPI](https://img.shields.io/pypi/v/credence-guard)](https://pypi.org/project/credence-guard/)
[![CI](https://github.com/Lakshmi-Chakradhar-Vijayarao/credence-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Lakshmi-Chakradhar-Vijayarao/credence-ai/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/credence-guard)](https://pypi.org/project/credence-guard/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

It works with Claude Code today. Everything runs locally; nothing is sent anywhere.

---

## What it does, in plain terms

**It remembers what you weren't sure about.** When you tell the agent "I think the vendor rate limit is 100 a minute", Credence records that as an *unverified* statement. In the next session, the agent is told it is still unverified — not a fact.

**It stops edits that break rules you approved.** You save a rule such as "`rate_limit` in `config.yaml` must not exceed 60" and approve it in your terminal. If the agent later tries to write `rate_limit: 100` (Write, Edit or MultiEdit), the edit is blocked before it happens and the agent is told why. If Credence cannot read the value an action would write to a protected file (a Bash command or notebook edit naming the file, `60s`, unparseable content), it blocks as *unevaluable*: a fail-closed stop, not evidence of a violation. The block message says which applies.

**It checks an agent's "all tests pass" against a real run.** `credence test` runs pytest and records the result together with a fingerprint of your source files. If files change afterwards, that result is marked stale, and a later "all tests pass" claim is not accepted on its strength.

**The agent cannot mark its own claims as verified.** Only you can confirm a value — by saying so in your own message (naming both what it is and the value, e.g. "I checked: the rate limit is 100 per minute"), or by running `credence confirm` in your terminal. A message like "Actually it is 60." doesn't say what it refers to, so it confirms nothing. Anything the agent submits as evidence is shown as *proposed by the agent* until you confirm it.

---

## Quickstart

Requires Python 3.11+, git, and Claude Code.

**Compatibility.** Live Claude Code integration has been tested on macOS only. The automated test suite runs in CI on Linux and on Windows (Windows: Git Bash for the agent's Bash commands; a few tests that need a pseudo-terminal or Unix file permissions are skipped).

```bash
pip install credence-guard
cd your-project            # a git repository
credence init              # shows exactly what it will change, then asks
credence doctor            # is it installed, configured, and actually running?
credence suggest           # candidate rules from your config files (nothing is saved)
```

Save a rule and approve it (approval only works in your own terminal):

```bash
credence remember numeric_max --file config.yaml --key rate_limit --max 60
credence approve
```

Record test evidence and see where things stand:

```bash
credence test -- python -m pytest -q
credence status
```

That is five commands from install to an enforced rule. See [QUICKSTART.md](QUICKSTART.md) for a walk-through with real output.

To undo: `credence remove` removes only Credence's own entries from your settings. Stored project knowledge is kept unless you also pass `--delete-knowledge` and confirm by typing `delete`.

---

## What `credence init` changes

| File | Change |
|---|---|
| `.claude/settings.json` | adds three hooks (prompt observer, pre-action check, post-action check); your other settings and hooks are kept |
| `.mcp.json` | adds a `credence` MCP server so the agent can recall project knowledge |
| `.git/info/exclude` | excludes the local `epistemic_registry.db` from git |

It shows a diff first, writes a timestamped backup of every file it changes, refuses to touch a settings file that is not valid JSON, and running it twice changes nothing.

Project knowledge (test receipts, resolution history) lives in `~/.credence/projects/<project-id>/` (override with `CREDENCE_HOME`). Saved rules live in `.credence/requirements.json` in your repository.

---

## Everyday commands

| Command | What it tells you |
|---|---|
| `credence status` | what needs your attention: violations, unverified statements, evidence awaiting your confirmation, stale test results |
| `credence doctor` | whether each hook has actually run recently, not just whether it is configured; whether a test lock exists; and the Claude Code deny rule / sandbox settings that enforce Credence's state at the OS level |
| `credence test -- <pytest command>` | runs your tests and records a receipt bound to the current source |
| `credence approve --tests` | locks the test files, conftest.py and pytest settings you approve; while locked, any change to them stops "all tests pass" verifying until you approve again (interactive only) |
| `credence verify --claims "<agent summary>"` | checks an agent's claims against repository evidence |
| `credence recall` | what a new agent session will be told about this project |
| `credence confirm <id>` | confirm evidence the agent proposed (interactive only) |

`credence --help` lists everything.

---

## Honest limits

- **Only supported checks are enforced.** Rules cover numeric bounds and exact values in YAML/TOML/JSON, file presence/absence, and dependency presence/absence in lockfiles. Anything else is not checked. `credence status` says so on every run: it is not an assessment of whether your project is correct.
- **Unverified statements are reminders, not blocks.** Credence blocks edits only for rules you saved *and* approved. Statements it notices in conversation are carried forward as unverified; they do not stop edits.
- **Detection of uncertain statements is pattern-based.** It catches hedges ("I think", "probably"), vendor attributions and number-plus-setting statements. It misses uncertainty phrased other ways and sometimes records a statement that was not meant as a claim.
- **Bash and notebook edits are not interpreted.** Any Bash command or notebook edit that names a protected file is blocked, including read-only ones such as `cat config.yaml`. A write that does not name the file (a script, a variable, a generated file) is not detected. Unit suffixes are not converted.
- **Third-person confirmations do not count.** "The vendor confirmed it is 50" or "according to the docs…" verifies nothing; you confirm with "I checked: …" or `credence confirm`.
- **The Rust `credence-gate` is deprecated.** It does not enforce approved rules; use the Python hook `credence init` installs.
- **"Only you can confirm" is a local-machine boundary, not strong identity.** A process running as you can write the local database or drive a terminal. See [TRUST_BOUNDARY.md](TRUST_BOUNDARY.md).
- **Test evidence covers pytest only.** Other runners are recorded but never treated as current evidence.
- **The agent's own test runs only count against a claim.** Since 1.3.2, when the agent runs pytest through Bash, for example `pytest | tail`, a failure in the printed summary makes "all tests pass" contradicted. A pass the agent ran itself never verifies the claim; run `credence test` for that. Output cut before the summary line cannot be read.
- **A partial run does not count as the full suite.** A run narrowed with `-k`, `-m`, `--lf`, a node id, a subset of test paths, `-c`, `-o` overrides of collection settings or `PYTEST_ADDOPTS` cannot verify "all tests pass". Without a test lock, neither can a run after test files were removed or pytest configuration (including any `conftest.py`) changed since the commit the run started from; once the change is committed, it is the new baseline.
- **The MCP recall is voluntary.** Hooks run automatically; whether the agent calls the recall tool depends on the agent. `credence doctor` reports it as unconfirmed for that reason.
- **Claude Code only.** Other agents are not integrated.
- **Completion claims are not intercepted automatically.** No hook runs when the agent says it is done. A claim such as "all tests pass" is checked against test evidence only when you run `credence verify --claims "…"`. `credence status` shows whether the stored test record still matches the source.
- **Weakened tests are caught only with a test lock.** Without `credence approve --tests`, a loosened assertion or an added skip followed by a passing run gives a valid record. With a lock, any change to a locked file is reported, but Credence does not judge whether a change is good: you review it and approve again.
- **Credence's own state is guarded by a pattern check, warn-first.** Since 1.3.4 the pre-action hook warns the agent when a tool call would write `.credence/` or `~/.credence` (`CREDENCE_SELFGUARD=block` denies it, `off` disables it). A script or interpreter one-liner can still write there. For OS-level enforcement use Claude Code's permission deny rules and Bash sandbox; `credence doctor` prints the settings. `.claude/` is protected by Claude Code itself.
- **Not a security boundary.** The hooks guard against an agent's mistakes, not against a determined process on your machine. For a tamper-proof "all tests pass", run the suite in CI on a protected branch; Credence's local verdict is the early warning.

Full list: [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md). What each verdict means: [VERIFICATION_CONTRACT.md](VERIFICATION_CONTRACT.md).

---

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q          # at commit 21d6f0e: 1,296 passed, 1 skipped
```

This one command is the validation workflow: it includes the legacy script suite `tests/tests.py` as a single item (`tests/unit/test_legacy_suite.py`), which fails if any legacy check fails. `tests/stress_full.py` is retired (written for APIs removed in May 2026) and is not part of this workflow. Tests run in a temporary home directory, cannot open a registry outside it, and fail the run if the repository registry or your real `~/.credence` changes (see `tests/conftest.py`).

---

## Project status

Maintenance only. Changes are made for concrete, reproducible defects or required compatibility updates.

The maintenance build of commit `21d6f0e` was checked in two ways:
- it was built from a clean checkout and the test suite passed;
- its hooks were exercised in the maintainer's own repository through Claude Code 2.1.340:
  - an approved numeric rule blocked a contradicting edit and allowed a compliant one;
  - a Bash write to the protected file was refused as unevaluable;
  - with `"onFailure": "block"` set, a failing pre-action hook stopped the call.

That check covers one repository on one machine. It is not a guarantee for other setups.

Running hooks and enforced rules are separate things:
- `credence init` installs the hooks, and `credence doctor` reports whether they are actually running.
- Running hooks enforce nothing until you save and approve rules. With zero approved rules, the hooks run but block nothing on the basis of a rule.
- Installing Credence does not, by itself, protect a project.

---

## Research

The research background (EQL / EQLR / FCR) is in `paper/` and [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md). The companion work on confabulation detection lives in a separate repository: **[Detection Without Control](https://github.com/Lakshmi-Chakradhar-Vijayarao/detection-without-control)**.

---

## Built by

**Lakshmi Chakradhar Vijayarao** — [GitHub](https://github.com/Lakshmi-Chakradhar-Vijayarao) · [LinkedIn](https://www.linkedin.com/in/lakshmichakradharvijayarao/) · [X](https://x.com/LChakradharV28)

Apache 2.0 License

<!-- mcp-name: io.github.Lakshmi-Chakradhar-Vijayarao/credence -->
