# Credence Quickstart

About five minutes. You need Python 3.11+, a git repository, and Claude Code. The output below is real, from the Credence maintenance build (`1.2.5+maint`, the source released as 1.3.0) in a fresh repository (paths shortened).

## 1. Install

```bash
pip install credence-guard
```

## 2. Integrate with Claude Code

```bash
cd myapp
credence init
```

`init` shows what it will change and asks first:

```
  Proposed changes (existing settings are preserved; each file is backed up first):
    • Observer hook (assumptions): add UserPromptSubmit hook → credence.observer
    • Pre-action hook (enforcement): add PreToolUse hook → credence.hooks
    • Post-action hook (checks): add PostToolUse hook → credence.post_hook
    • Recall project knowledge: add MCP server "credence" (.mcp.json)
    • Keep the local registry out of git: add /epistemic_registry.db to .git/info/exclude
  (full diff of each file follows)
  Apply these changes? [y/N] y
  Applied.
```

Use `credence init --yes` in scripts. Running it again changes nothing. If `.claude/settings.json` is not valid JSON, `init` stops and changes nothing.

Restart Claude Code in the repository. It may ask you to approve the new MCP server.

## 3. Check that it is really running

```bash
credence doctor
```

Before your first agent session:

```
  ??  Observer hook (assumptions)      execution unconfirmed — no run seen yet — start an agent session in this repo
  ??  Pre-action hook (enforcement)    execution unconfirmed — no run seen yet — start an agent session in this repo
  ??  MCP server (recall)              execution unconfirmed — configured in .mcp.json; the agent calls it voluntarily
  Automatic protection: CONFIGURED — not yet observed
```

After you send one prompt and the agent makes one edit, the hooks show `execution observed`, and the summary changes to `ACTIVE`. If a hook fails, doctor shows `DEGRADED` with the reason, and Claude Code shows a warning in the session.

## 4. Save a rule that matters

```bash
credence suggest
```

```
  config.yaml: rate_limit = 60
    Preserve as a maximum?  credence remember numeric_max --file config.yaml --key rate_limit --max 60
  config.yaml: server.timeout = 30
    Preserve as a maximum?  credence remember numeric_max --file config.yaml --key server.timeout --max 30
```

Nothing is saved until you choose:

```bash
credence remember numeric_max --file config.yaml --key rate_limit --max 60
credence approve        # type 'yes' — only works in your own terminal
```

From now on, an agent edit that sets `rate_limit: 100` is stopped before it happens:

```
credence: BLOCKED Edit — proposed content contradicts an enforced requirement.
  Claim:    "rate_limit must not exceed 60.0" (req-19c76288)
  Found:    config.yaml:rate_limit = 100.0
  Action:   BLOCK
```

The agent receives this message and can explain it to you. Rules saved with `--advisory` are reported but never block. Rules that are saved but not approved do not block either.

## 5. Record test evidence

```bash
credence test -- python -m pytest -q
```

This records a receipt bound to the current source files. If you change a file (tracked or new and untracked), the receipt becomes stale. After that, an agent's "all tests pass" is no longer accepted on its strength:

```bash
credence verify --claims "All tests still pass. rate_limit is 60."
```

## 6. See what needs your attention

```bash
credence status
```

```
  Automatic integration                   ACTIVE
  Approved requirements                   1: 1 satisfied, 0 violated, 0 not assessable
  Current violations                      0
  Unresolved assumptions                  0
  Agent-proposed evidence to confirm      0
  Stale or inapplicable test evidence     1

  Needs your attention
  Test evidence is not current (1 receipt(s)): relevant files changed after the recorded run
  → credence test -- python -m pytest -q

  Only supported requirements and observed evidence are represented.
  This is not a comprehensive assessment of project correctness.
```

## Confirming values

If you tell the agent "I think the vendor limit is 100", Credence records it as unverified. To confirm it, either say so plainly in a later message, for example "I checked the vendor dashboard: the limit is 100 per minute", or run `credence confirm <id>` in your terminal. Requests ("mark it as verified"), questions and hedged sentences never count as confirmation. If the agent submits evidence itself, it appears as *proposed by agent — awaiting your confirmation*.

## Undo

```bash
credence remove                       # removes only Credence's entries; your settings stay
credence remove --delete-knowledge    # also deletes stored project knowledge (type 'delete')
```
