"""
credence/post_hook.py
======================
Claude Code PostToolUse hook for advisory post-write verification.

After a Write or Edit completes, reads the actual file content and checks
it against trusted requirements.  Unlike the PreToolUse hook this cannot
prevent the write; it annotates the tool result that the model sees so
the model knows immediately whether the written content satisfies all
approved requirements.

PostToolUse cannot block.  Findings are always advisory:
  - CONTRADICTED: tells the model the write introduced a requirement violation
  - VERIFIED: confirms the written file satisfies the requirement
  - UNEVALUABLE: the written file names a protected key but could not be
    evaluated (unparseable, duplicate keys, a non-numeric value); reported as such
  - Errors: reported as "post-write verification inactive"

Setup (add to your project's .claude/settings.json):
------------------------------------------------------
{
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "Write|Edit",
        "hooks": [
          {
            "type": "command",
            "command": "python3 -m credence.post_hook"
          }
        ]
      }
    ]
  }
}

Exit codes:
  0  — always (PostToolUse hooks cannot block)

The hook emits JSON on stdout:
  {"hookSpecificOutput": {"hookEventName": "PostToolUse",
                          "additionalContext": "..."}}
when findings exist, or nothing when the file is clean / unparseable.
"""

from __future__ import annotations

import json
import os
import sys


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except (json.JSONDecodeError, ValueError):
        payload = {}
    inactive: list[str] = []
    rc = _main(payload, inactive)
    try:
        from credence import heartbeat
        cwd = payload.get("cwd")
        heartbeat.record("post_hook", cwd if isinstance(cwd, str) and cwd else None,
                         status="inactive" if inactive else "ok", detail="; ".join(inactive))
    except Exception:
        pass
    return rc


def _bash_output(resp) -> tuple[str, int | None]:
    """(output text, exit code if known) from a Bash tool_response.

    Documented shape: {"stdout", "stderr", "interrupted", "isImage"}. A failed call may
    arrive as a string whose first line is "Exit code N"."""
    import re
    if isinstance(resp, dict):
        return f"{resp.get('stdout') or ''}\n{resp.get('stderr') or ''}", 0
    if isinstance(resp, str):
        m = re.match(r"\s*Exit code (-?\d+)", resp)
        return resp, (int(m.group(1)) if m else None)
    return "", None


def _observe_bash(payload: dict, inactive: list) -> int:
    """Record the agent's own pytest run when its printed summary shows failures.

    Piping (`pytest | tail`) makes the command exit 0 even when tests fail; the summary
    line still shows the failures, so that line decides. Passing agent runs are not
    recorded: only `credence test` can support a claim that tests pass."""
    tool_input = payload.get("tool_input") or {}
    command = tool_input.get("command", "") if isinstance(tool_input, dict) else ""
    repo_path = payload.get("cwd") or os.getcwd()
    try:
        from credence.knowledge import is_pytest_command, record_agent_test_run
        if not command or not is_pytest_command(command):
            return 0
        output, exit_code = _bash_output(payload.get("tool_response"))
        parsed = record_agent_test_run(command, output, exit_code, repo_path,
                                       str(payload.get("session_id") or ""))
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        print(f"Credence post-action test observation inactive: {msg}", file=sys.stderr)
        inactive.append(msg)
        return 0
    if not parsed:
        return 0
    note = (f"[post-action] credence: this test run's summary reports {parsed.get('failed') or 0} failed "
            f"and {parsed.get('errors') or 0} errors")
    if exit_code == 0:
        note += " although the command exited 0 (a pipe can hide pytest's exit status)"
    note += (". Recorded: `credence verify` will report a claim that all tests pass as contradicted "
             "until the source changes or `credence test` records a passing run.")
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": note}}))
    return 0


def _main(payload: dict, inactive: list) -> int:

    if payload.get("tool_name") == "Bash":
        return _observe_bash(payload, inactive)

    tool_input = payload.get("tool_input", payload.get("input", {}))
    file_path  = tool_input.get("file_path", "")
    repo_path  = payload.get("cwd", os.getcwd())

    if not file_path or not os.path.exists(file_path):
        return 0

    # Only evaluate config files that have parseable structured content
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in (".yaml", ".yml", ".toml", ".json"):
        return 0

    try:
        with open(file_path, encoding="utf-8", errors="replace") as f:
            actual_text = f.read()
    except OSError:
        return 0

    try:
        from credence.evaluator import evaluate_proposed_content
        receipts = evaluate_proposed_content(file_path, actual_text, repo_path)
    except Exception as exc:
        # Must not disrupt the agent, but must not fail silently either.
        msg = f"{type(exc).__name__}: {exc}"
        print(f"Credence post-write verification inactive: {msg}", file=sys.stderr)
        inactive.append(msg)
        print(json.dumps({"systemMessage": f"Credence post-write verification inactive: {msg}"[:300]}))
        return 0

    if not receipts:
        return 0

    unevaluable    = [r for r in receipts if r.action == "BLOCK" and r.verdict == "UNEVALUABLE"]
    block_receipts = [r for r in receipts if r.action == "BLOCK" and r.verdict != "UNEVALUABLE"]
    warn_receipts  = [r for r in receipts if r.action == "WARN"]
    ok_receipts    = [r for r in receipts if r.action == "ALLOW" and r.verdict == "VERIFIED"]

    lines = [f"[post-action] credence verified {os.path.basename(file_path)}:"]
    for r in ok_receipts:
        lines.append(f"  ✓ {r.requirement_id}: {r.scope_note[:80]}")
    for r in warn_receipts:
        lines.append(f"  ⚠ {r.requirement_id}: {r.scope_note[:80]}")
    for r in block_receipts:
        lines.append(f"  ✗ {r.requirement_id}: {r.scope_note[:80]}")
    for r in unevaluable:
        lines.append(f"  ? {r.requirement_id}: {r.scope_note[:160]}")

    if block_receipts:
        lines.append(
            "ACTION REQUIRED: written file contradicts enforced requirement(s). "
            "Correct the value(s) and rewrite the file."
        )
    if unevaluable:
        lines.append(
            "ACTION REQUIRED: written file could not be evaluated against enforced "
            "requirement(s); compliance is not established. Rewrite it with plain values."
        )

    context = "\n".join(lines)
    out = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": context,
        }
    }
    print(json.dumps(out))
    return 0  # PostToolUse hooks never block


if __name__ == "__main__":
    sys.exit(main())
