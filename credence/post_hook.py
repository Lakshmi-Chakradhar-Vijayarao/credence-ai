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


def _main(payload: dict, inactive: list) -> int:

    tool_name  = payload.get("tool_name", payload.get("name", "unknown"))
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
        from credence.evaluator import evaluate_proposed_content, format_receipt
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
