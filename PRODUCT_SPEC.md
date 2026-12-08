# Credence — Product Specification v1.0

**Status:** FROZEN — change only via DECISION_LOG.md entry
**Date:** 2026-12-08
**Tagline:** AI generates. Credence verifies.

---

## Product definition

Credence is a local-first, repository-bound verification layer that connects what
you asked your coding agent to do, what it changed, what evidence exists, and whether
anything contradicts what was previously approved.

It is not a code reviewer, linter, security scanner, or AI assistant.
It consumes findings from those tools and connects them to the agent's specific claims.

---

## Primary user

A developer or small engineering team using AI coding agents (Claude Code, Codex,
Cursor, Copilot) on a persistent software project — meaning a real codebase with
existing constraints, recurring tasks, and changes that need to satisfy requirements
before being accepted.

---

## Five core user requirements

1. **Did the AI actually finish my task?**
   Compare what the agent says it completed against available implementation evidence.

2. **Did it break something that was already working?**
   Identify changes that affect previously established requirements and verification results.

3. **Why do I have to keep repeating the same instructions?**
   Preserve approved project constraints across sessions and coding assistants.

4. **Can I trust what the agent just told me?**
   Independently inspect claims about tests, benchmarks, configurations, and implementation.

5. **Can I spend less time reviewing AI-generated work?**
   Prioritize meaningful discrepancies instead of inspecting every change manually.

---

## First-use experience (zero configuration)

```bash
pip install credence-guard
credence inspect          # examine current repository changes and evidence
credence verify --claims summary.md   # additionally check agent completion claims
```

A developer who has never used Credence before runs these two commands on an existing
repository and receives a prioritized report of findings — no account, no config file,
no cloud calls required.

---

## Returning-user experience

```bash
credence remember         # save an approved project requirement
# ... subsequent coding sessions ...
credence verify           # detects violations of saved requirements automatically
```

After saving requirements, every subsequent `credence verify` run re-checks them
against the current repository state. Credence becomes more useful as the project ages.

---

## Verification states

| State | Meaning |
|---|---|
| VERIFIED | Available evidence supports the specific claim within its established scope |
| CONTRADICTED | Available evidence conflicts with the claim or approved requirement |
| UNVERIFIED | Available evidence is insufficient to establish the claim |
| STALE | Previously supporting evidence may no longer apply to the current state |
| NOT APPLICABLE | The check does not apply to this repository or task |

---

## Supported claim types in v1

| Claim type | Verification mechanism |
|---|---|
| Tests passed | Actual test artifacts (pytest XML, Jest JSON) |
| Dependency added or removed | Lockfile diff (poetry.lock, package-lock.json, requirements.txt) |
| File created or modified | Git diff |
| Numerical configuration matches requirement | Config file + AST inspection |
| Performance improved by X% | Benchmark artifacts |

---

## Explicitly unsupported in v1

- Semantic correctness claims ("the authentication is secure")
- Arbitrary natural-language requirement verification
- Universal hallucination detection
- Cloud-dependent verification
- Autonomous blocking without explicit user authorization

---

## v1 scope (P0 — mandatory for minimum complete product)

- [ ] Git repository inspection (committed, staged, unstaged)
- [ ] Independent completion claim verification
- [ ] Structured test artifact verification
- [ ] Configuration and dependency checks
- [ ] Persistent approved requirements (`credence remember`)
- [ ] Evidence freshness tracking
- [ ] Requirement regression detection
- [ ] Correction and reverification workflow
- [ ] Terminal and JSON reporting
- [ ] Local-first, read-only by default

---

## Explicitly excluded from v1

- Browser extension
- VS Code sidebar
- Hosted cloud platform
- Enterprise dashboard
- Autonomous deployment approval
- Universal hallucination detector
- Custom model training
- Complex adaptive bandit policies

---

## Operating principles

1. **Local-first**: no mandatory cloud calls, no account required
2. **Evidence-backed**: every finding links to inspectable source
3. **Agent-independent**: works on any git repository regardless of which AI generated the code
4. **Read-only by default**: no unauthorized command execution
5. **Privacy**: no transmission of repository content to external services
6. **Deterministic where possible**: LLM used only where deterministic verification is insufficient

---

## Acceptance criteria for v1 release

| Criterion | Target |
|---|---|
| Clean installation on supported platforms | Pass |
| Time to first report | < 60 seconds |
| Precision of CONTRADICTED findings | ≥ 95% |
| Recall on supported violation types (benchmark) | ≥ 80% |
| All findings include inspectable evidence | 100% |
| Mandatory external AI calls in P0 | 0 |
| Unauthorized repository modifications | 0 |
| Independent pilot users | 10–20 |
| Users confirming actionable finding | ≥ 50% |
| Users saving a requirement | ≥ 50% |
| Users returning across multiple coding sessions | ≥ 30% |

---

## What Credence must never claim

- That passing verification means the entire implementation is correct
- That a clean report means the code is secure
- That evidence from a previous commit verifies the current state
- That tests passing proves the requirement is satisfied (only that tests ran and passed)
