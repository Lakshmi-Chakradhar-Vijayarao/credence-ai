"""
credence/hooks.py
=================
Claude Code PreToolUse hook for automatic epistemic enforcement.

When configured in .claude/settings.json, this script intercepts every
Write/Edit/Bash/NotebookEdit tool call and checks whether its arguments
overlap with any unverified constraint in the Credence registry.

If overlap is found (≥2 non-stopword terms), the hook exits non-zero and
Claude Code blocks the tool call — printing a warning to the user instead.

This converts Credence from advisory to enforcing: the model cannot write
code or run commands that embed unverified values without explicit user
confirmation, regardless of whether the model called credence_gate itself.

Setup (add to your project's .claude/settings.json):
------------------------------------------------------
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Write|Edit|Bash|NotebookEdit",
        "hooks": [
          {
            "type": "command",
            "command": "python3 -m credence.hooks"
          }
        ]
      }
    ]
  }
}

The hook reads the tool call from stdin as JSON (Claude Code hook protocol).
Session id and registry path are resolved by credence._resolve, exactly as the
observer does: CREDENCE_SESSION_ID if set, else Claude Code's payload session_id,
else an id derived from the working directory. A constraint that states a number
blocks only when that number appears in the tool call (value-level match).

Exit codes:
  0  — proceed (no unverified constraint overlap)
  2  — block  (overlapping unverified constraint found; warning printed to stderr)
"""

from __future__ import annotations

import datetime
import json
import os
import re
import sys


# ---------------------------------------------------------------------------
# Event log — ~/.credence/events.jsonl
# Every gate fire is logged so false-positive rate can be measured.
# Run `credence stats` to see signal quality from real usage.
# ---------------------------------------------------------------------------
_EVENTS_DIR  = os.path.expanduser("~/.credence")
_EVENTS_FILE = os.path.join(_EVENTS_DIR, "events.jsonl")


def _log_event(event: dict) -> None:
    """Append one event to the local events log. Never raises.
    Set CREDENCE_NO_LOG=1 to disable entirely."""
    if os.environ.get("CREDENCE_NO_LOG"):
        return
    try:
        os.makedirs(_EVENTS_DIR, exist_ok=True)
        event["ts"] = datetime.datetime.utcnow().isoformat() + "Z"
        with open(_EVENTS_FILE, "a") as fh:
            fh.write(json.dumps(event) + "\n")
    except Exception:
        pass  # logging must never break the gate

# ---------------------------------------------------------------------------
# Stopwords excluded from overlap scoring (same set as credence_gate in MCP)
# ---------------------------------------------------------------------------
_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "was",
    "not", "but", "all", "any", "a", "an", "in", "on", "at", "to", "of",
    "it", "is", "be", "do", "use", "set", "run", "get", "write", "read",
    "file", "path", "code", "function", "class", "return", "value", "true",
    "false", "none", "null", "new", "old", "current", "next", "first",
    "last", "line", "text", "string", "number", "int", "str", "bool",
})

_MIN_OVERLAP = 2   # word overlap needed when the constraint carries no number

# Numbers such as 50, 3600s, 500ms, 1,000, 0.5. Unit suffixes are dropped and
# thousands separators removed, so "1,000" and "1000" compare equal. Digits that
# are part of an identifier (v2, gpt4, sha256) are not treated as values.
_NUMBER_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\d.,]*\d)")


def _tokenise(text: str) -> set[str]:
    """Lower-case word tokens; underscores split (RATE_LIMIT -> rate, limit);
    punctuation stripped; stopwords and tokens shorter than 3 chars removed."""
    words = re.sub(r"[^\w\s]|_", " ", text.lower()).split()
    return {w for w in words if w not in _STOPWORDS and len(w) >= 3}


def _numbers(text: str) -> set[str]:
    """Numeric values in text, normalised ("1,000" -> "1000", "50.0" -> "50")."""
    out = set()
    for m in _NUMBER_RE.finditer(text.replace("_", " ")):
        v = m.group(1).replace(",", "")
        try:
            f = float(v)
        except ValueError:
            continue
        out.add(str(int(f)) if f == int(f) else str(f))
    return out


def _matches(constraint_text: str, action_text: str) -> tuple[bool, list[str]]:
    """Value-level match.

    - Constraint states a number: block only if that number appears in the action
      AND at least one content word is shared (a bare "3" is not enough).
    - Constraint states no number: fall back to >= _MIN_OVERLAP shared words.
    Returns (matched, evidence tokens).
    """
    c_words, a_words = _tokenise(constraint_text), _tokenise(action_text)
    overlap = c_words & a_words
    c_nums = _numbers(constraint_text)
    if c_nums:
        shared_nums = c_nums & _numbers(action_text)
        if shared_nums and overlap:
            return True, sorted(shared_nums) + sorted(overlap)[:5]
        return False, []
    if len(overlap) >= _MIN_OVERLAP:
        return True, sorted(overlap)[:6]
    return False, []


def _flatten(obj, depth: int = 0) -> str:
    """Recursively flatten a JSON object to a single string for scanning."""
    if depth > 4:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return " ".join(_flatten(v, depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return " ".join(_flatten(v, depth + 1) for v in obj)
    return str(obj)


def main() -> int:
    # --- Read hook payload from stdin (Claude Code protocol) ----------------
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except (json.JSONDecodeError, ValueError):
        payload = {}

    tool_name  = payload.get("tool_name", payload.get("name", "unknown"))
    tool_input = payload.get("tool_input", payload.get("input", {}))
    action_text = f"{tool_name} {_flatten(tool_input)}"

    # --- Locate registry ----------------------------------------------------
    from credence._resolve import resolve_db_path, resolve_session_id
    db_path    = resolve_db_path(payload)
    session_id = resolve_session_id(payload)

    if not os.path.exists(db_path):
        # No registry → nothing can be unverified → pass through
        return 0

    try:
        from credence.registry import CredenceRegistry
        registry   = CredenceRegistry(db_path)
        uncertain  = registry.list_uncertain(session_id)
    except Exception:
        # Registry unavailable → pass through silently
        return 0

    if not uncertain:
        return 0

    # --- Overlap check -------------------------------------------------------
    blocking = []

    for c in uncertain:
        matched, evidence = _matches(c.get("content", ""), action_text)
        if matched:
            blocking.append({
                "constraint_id": c["constraint_id"],
                "content":       c["content"][:120],
                "overlap":       evidence,
                "zone":          c.get("zone", "UNKNOWN"),
            })

    if not blocking:
        _log_event({
            "event":       "allow",
            "tool_name":   tool_name,
            "session_id":  session_id,
            "constraints": len(uncertain),
        })
        return 0

    # --- Block and warn ------------------------------------------------------
    def _clean(s: str) -> str:
        import re as _re
        s = _re.sub(r'^\[stale:[^\]]+\]\s*', '', s)
        s = _re.sub(r'^\[AI-generated:[^\]]+\]\s*', '', s)
        return s
    reasons = " | ".join(_clean(b["content"])[:100] for b in blocking[:2])
    lines = [
        f"credence: blocked {tool_name} — {len(blocking)} unverified value(s)",
        f"  → {reasons}",
        "  Verify first, then retry. Use credence_constraints to see all pending.",
    ]
    print("\n".join(lines), file=sys.stderr)

    _log_event({
        "event":      "block",
        "tool_name":  tool_name,
        "session_id": session_id,
        "blocked_by": [
            {"id": b["constraint_id"][:12], "content": b["content"][:80], "overlap": b["overlap"]}
            for b in blocking[:3]
        ],
        "feedback":   None,   # filled in by `credence feedback 1|2|3`
    })
    return 2   # non-zero → Claude Code blocks the tool call


if __name__ == "__main__":
    sys.exit(main())
