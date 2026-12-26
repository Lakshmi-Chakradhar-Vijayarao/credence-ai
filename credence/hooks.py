"""
credence/hooks.py
=================
Claude Code PreToolUse hook for automatic epistemic enforcement.

Enforcement policy (VERIFICATION_CONTRACT.md §4):
  BLOCK   — CONTRADICTED against an enforced requirement (exit 2 + JSON deny)
  BLOCK   — a change to a protected file that cannot be evaluated (verdict UNEVALUABLE)
  WARN    — registry word-overlap with unverified constraints (exit 0 + additionalContext)
  ALLOW   — no overlap and no requirement contradiction (exit 0, silent)

For Write, Edit and MultiEdit the hook reconstructs the resulting file content
and checks it against trusted requirements. Bash and NotebookEdit are not
interpreted: if they name a protected file (one an approved enforced requirement
names) they are blocked as unevaluable; otherwise only the advisory registry
overlap runs. See CURRENT_CAPABILITY_MATRIX / KNOWN_LIMITATIONS for the boundary.

Setup (add to your project's .claude/settings.json):
------------------------------------------------------
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Write|Edit|MultiEdit|NotebookEdit|Bash",
        "hooks": [
          {
            "type": "command",
            "command": "python3 -m credence.hooks",
            "onFailure": "block"
          }
        ]
      }
    ]
  }
}

The hook reads the tool call from stdin as JSON (Claude Code hook protocol).
Session id and registry path are resolved by credence._resolve, exactly as the
observer does: CREDENCE_SESSION_ID if set, else Claude Code's payload session_id,
else an id derived from the working directory.

Exit codes:
  0  — proceed (or warn only; model receives additionalContext when warnings exist)
  1  — execution failure: the hook could not evaluate the call (input that is not
       a JSON object, the evaluator could not run, an unexpected error). A
       diagnostic goes to stderr; the input itself is never echoed. Claude Code
       treats this as a non-blocking error by default and blocks the call when the
       hook has "onFailure": "block".
  2  — block   (requirement contradiction or unevaluable protected change; JSON deny on stdout)
"""

from __future__ import annotations

import datetime
import json
import os
import re
import sys
import threading
import time


# ---------------------------------------------------------------------------
# Event log — ~/.credence/events.jsonl
# Every gate fire is logged so false-positive rate can be measured.
# Run `credence stats` to see signal quality from real usage.
# ---------------------------------------------------------------------------
_EVENTS_DIR  = os.environ.get("CREDENCE_HOME") or os.path.expanduser("~/.credence")
_EVENTS_FILE = os.path.join(_EVENTS_DIR, "events.jsonl")


def _log_event(event: dict) -> None:
    """Append one event to the local events log. Never raises.
    Set CREDENCE_NO_LOG=1 to disable entirely."""
    if os.environ.get("CREDENCE_NO_LOG"):
        return
    try:
        os.makedirs(_EVENTS_DIR, exist_ok=True)
        event["ts"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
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


# Tokens that appear in almost every shell / GitHub / git call. They say nothing
# about what a claim is about, so overlap on them never counts.
_BOILERPLATE = frozenset({
    "bash", "command", "description", "echo", "cat", "sed", "grep", "awk", "jq", "curl",
    "gh", "api", "repos", "repo", "comments", "comment", "body", "issues", "issue", "pulls",
    "pull", "github", "com", "http", "https", "www", "git", "commit", "push", "status",
    "diff", "log", "branch", "main", "master", "origin", "python", "python3", "pytest", "pip",
    "install", "venv", "bin", "usr", "var", "tmp", "private", "users", "user", "home",
    "desktop", "documents", "downloads", "folders", "library", "json", "yaml", "md", "txt",
    "method", "post", "patch", "put", "delete", "field", "input", "header", "accept",
    "application", "content", "message", "type", "name", "args", "arguments", "tool",
    "export", "path", "env", "dev", "null", "head", "tail", "find", "mkdir", "touch",
    "cwd", "stdin", "stdout", "stderr", "tee", "sleep", "then",
    "scratchpad", "claude", "chakrivijayarao", "oss", "work",
})

_DOMAIN_KW = frozenset({
    "rate", "limit", "limits", "timeout", "quota", "ttl", "retry", "retries", "expiry",
    "expire", "expires", "price", "pricing", "cost", "capacity", "concurrency", "latency",
    "sla", "budget", "port", "token", "tokens", "key", "version", "threshold", "lifetime",
    "interval", "max", "maxretries", "batch", "epochs", "seed",
})

# Identifiers: snake_case / CONSTANT_NAME, camelCase, dotted.name, hex ids, versions.
_IDENT_RE = re.compile(
    r"\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\b[A-Za-z_]\w+(?:\.[A-Za-z_]\w+)+\b|\bv\d+(?:\.\d+)*\b|\b\d+\.\d+\.\d+\b")
_PATH_RE = re.compile(
    r"(?:[\w.~-]*/)+[\w.-]+|\b[\w-]+\.(?:py|md|json|ya?ml|toml|tsx?|jsx?|tex|txt|cfg|ini|sh|rs|go|db)\b")


def _tokenise(text: str) -> set[str]:
    """Lower-case word tokens; underscores split (RATE_LIMIT -> rate, limit);
    punctuation stripped; stopwords and tokens shorter than 3 chars removed."""
    words = re.sub(r"[^\w\s]|_", " ", text.lower()).split()
    return {w for w in words if w not in _STOPWORDS and len(w) >= 3}


def _identifiers(text: str) -> set[str]:
    return {m.group(0).lower() for m in _IDENT_RE.finditer(text)}


def _paths(text: str) -> set[str]:
    return {m.group(0).lower() for m in _PATH_RE.finditer(text) if len(m.group(0)) >= 4}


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
    """Subject/value match. Generic and boilerplate words never count.

    - Claim states a number: that number must appear in the action AND at least one
      specific (non-boilerplate) content word is shared. A single-digit number needs
      two shared words or one domain keyword (a bare "3" or "5" is everywhere).
    - Claim names an identifier (RATE_LIMIT, maxRetries, v2): the action must name it.
    - Otherwise: >= _MIN_OVERLAP shared specific words, at least one a domain keyword.
    Returns (matched, evidence tokens).
    """
    c_words = _tokenise(constraint_text) - _BOILERPLATE
    a_words = _tokenise(action_text) - _BOILERPLATE
    overlap = c_words & a_words
    c_nums = _numbers(constraint_text)
    if c_nums:
        shared_nums = c_nums & _numbers(action_text)
        strong = any(len(n) >= 2 for n in shared_nums)
        if shared_nums and overlap and (strong or len(overlap) >= 2 or overlap & _DOMAIN_KW):
            return True, sorted(shared_nums) + sorted(overlap)[:5]
        return False, []
    shared_ids = _identifiers(constraint_text) & _identifiers(action_text)
    if shared_ids and overlap:
        return True, sorted(shared_ids) + sorted(overlap)[:4]
    if len(overlap) >= _MIN_OVERLAP and overlap & _DOMAIN_KW:
        return True, sorted(overlap)[:6]
    return False, []


def _names_exact_value(constraint_text: str, action_text: str) -> bool:
    """The action names every value (number, identifier) the claim states."""
    nums, ids = _numbers(constraint_text), _identifiers(constraint_text)
    if not nums and not ids:
        return False
    return nums <= _numbers(action_text) and ids <= _identifiers(action_text)


def _ts(value) -> float | None:
    try:
        return datetime.datetime.fromisoformat(str(value)).timestamp()
    except (TypeError, ValueError):
        return None


def _max_age_days() -> float:
    try:
        return float(os.environ.get("CREDENCE_WARN_MAX_AGE_DAYS", "7"))
    except ValueError:
        return 7.0


def _is_current(claim: dict, session_id: str, action_text: str, now: float | None = None) -> bool:
    """Warn only for claims from this session, touched within the age window, or
    that name a file the action also names."""
    if claim.get("session_id") == session_id:
        return True
    now = now if now is not None else time.time()
    stamps = [t for t in (_ts(claim.get("updated_at")), _ts(claim.get("created_at"))) if t]
    if stamps and now - max(stamps) <= _max_age_days() * 86400:
        return True
    low = action_text.lower()
    return any(p in low for p in _paths(claim.get("content", "")))


def _short(content: str, limit: int = 80) -> str:
    """Readable short form: markers stripped, whitespace collapsed, cut at a word boundary."""
    s = re.sub(r"^\[(?:stale|AI-generated):[^\]]+\]\s*", "", content or "")
    s = " ".join(s.split())
    if len(s) <= limit:
        return s
    cut = s[:limit].rsplit(" ", 1)[0] or s[:limit]
    return cut.rstrip(",;:.-") + "…"


def _shown_path() -> str:
    return os.path.join(_EVENTS_DIR, "warned.json")


def _load_shown(session_id: str) -> dict:
    if os.environ.get("CREDENCE_NO_LOG"):
        return {}
    try:
        with open(_shown_path()) as fh:
            return dict(json.load(fh).get(session_id, {}))
    except Exception:
        return {}


def _save_shown(session_id: str, ids: list[str]) -> None:
    """Remember which claims were shown in this session (best effort, bounded)."""
    if os.environ.get("CREDENCE_NO_LOG"):
        return
    try:
        try:
            with open(_shown_path()) as fh:
                data = json.load(fh)
        except Exception:
            data = {}
        sess = data.setdefault(session_id, {})
        now = time.time()
        for i in ids:
            sess[i] = now
        for sid in sorted(data, key=lambda k: max(data[k].values(), default=0))[:-20]:
            data.pop(sid, None)    # keep the 20 most recent sessions
        os.makedirs(_EVENTS_DIR, exist_ok=True)
        tmp = _shown_path() + f".{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump(data, fh)
        os.replace(tmp, _shown_path())
    except Exception:
        pass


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


# Degradation messages collected during one hook run. stderr from a hook that
# exits 0 is not reliably shown to the user, so they are also emitted as the
# JSON ``systemMessage`` field, which Claude Code displays.
_INACTIVE: list[str] = []
_EMITTED: list[bool] = [False]
# Execution failures: the call was not evaluated. Reported with exit code 1 so
# that Claude Code's onFailure policy applies (exit 0 would read as success).
_FAILED: list[str] = []
EXIT_EXECUTION_FAILURE = 1


def _fail(reason: str) -> None:
    _FAILED.append(reason[:200])


# Advisory notes added to whatever this hook prints (self-guard in warn mode).
_NOTES: list[str] = []


def _print_json(out: dict) -> None:
    if _NOTES:
        hso = out.setdefault("hookSpecificOutput", {"hookEventName": "PreToolUse"})
        hso["additionalContext"] = (" ".join(_NOTES) + " " + hso.get("additionalContext", "")).strip()
    if _INACTIVE:
        out["systemMessage"] = "Credence enforcement inactive: " + "; ".join(_INACTIVE)[:300]
    print(json.dumps(out))
    _EMITTED[0] = True


def _emit_warn(warnings: list[dict], tool_name: str, session_id: str) -> None:
    """
    Emit a non-blocking WARN to the model via hookSpecificOutput.additionalContext.

    Claude Code hook protocol: exit 0 with JSON on stdout passes additionalContext
    to the model alongside the tool result without blocking the action.
    """
    reasons = "; ".join(
        f'[{str(w.get("constraint_id", ""))[:8]}] "{_short(w["content"])}"' for w in warnings[:3])
    more = f" (+{len(warnings) - 3} more)" if len(warnings) > 3 else ""
    context = (
        f"[credence WARN] {len(warnings)} unverified value(s) overlap this {tool_name} call. "
        f"Values: {reasons}{more}. "
        "Verify before shipping (credence_constraints to see all pending). "
        "This is advisory — the action is proceeding."
    )
    out = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "additionalContext": context,
        }
    }
    _print_json(out)


def _emit_block(receipts: list, tool_name: str, session_id: str) -> None:
    """
    Emit a BLOCK via hookSpecificOutput.permissionDecision = "deny".

    Claude Code hook protocol: stdout JSON with permissionDecision "deny"
    prevents the tool call. The permissionDecisionReason is shown to the model.
    """
    from credence.evaluator import format_receipt
    formatted = "\n".join(format_receipt(r) for r in receipts if r.action == "BLOCK")
    if all(r.verdict == "UNEVALUABLE" for r in receipts):
        head = (f"credence: BLOCKED {tool_name} — this change touches a file protected by an "
                "enforced requirement and could not be evaluated.")
    else:
        head = f"credence: BLOCKED {tool_name} — proposed content contradicts an enforced requirement."
    reason = (
        f"{head}\n{formatted}\n"
        "Verify or correct the value, then retry. Use `credence verify` to see requirements."
    )
    # Exit code 2 makes Claude Code read the reason from stderr; keep the JSON too.
    print(reason, file=sys.stderr)
    out = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }
    _print_json(out)


def _warn_inactive(exc: BaseException, tool_name: str, session_id: str) -> None:
    msg = f"{type(exc).__name__}: {exc}"
    print(f"Credence enforcement inactive: {msg}", file=sys.stderr)
    _INACTIVE.append(msg)
    try:
        _log_event({"event": "enforcement_inactive", "tool_name": tool_name,
                    "session_id": session_id, "error": msg[:200]})
    except Exception:
        pass


def main() -> int:
    payload: dict = {}
    try:
        raw = sys.stdin.read()
    except Exception as exc:
        raw = ""
        _fail(f"could not read hook input ({type(exc).__name__})")
    if not _FAILED:
        try:
            parsed = json.loads(raw) if raw.strip() else None
        except (json.JSONDecodeError, ValueError) as exc:
            parsed = None
            # Position only: the input may contain file content or secrets.
            _fail(f"hook input is not valid JSON ({len(raw)} bytes, "
                  f"error at position {getattr(exc, 'pos', '?')})")
        if not _FAILED:
            if isinstance(parsed, dict):
                payload = parsed
            elif parsed is None:
                _fail("hook input is empty")
            else:
                _fail(f"hook input is a JSON {type(parsed).__name__}, not an object")
    if _FAILED:
        rc = EXIT_EXECUTION_FAILURE
    else:
        try:
            rc = _main(payload)
        except Exception as exc:
            _warn_inactive(exc, str(payload.get("tool_name", "unknown")), "")
            _fail(f"{type(exc).__name__}: {exc}")
            rc = EXIT_EXECUTION_FAILURE
    if _FAILED and rc != 2:
        # A BLOCK (exit 2) already stops the call; otherwise report the failure.
        rc = EXIT_EXECUTION_FAILURE
        print("credence: pre-action hook could not evaluate this call; requirements were NOT "
              "checked. Reason: " + "; ".join(_FAILED)
              + ". Run `credence doctor`. With \"onFailure\": \"block\" the call is blocked; "
              "otherwise it proceeds unchecked.", file=sys.stderr)
    elif (_INACTIVE or _NOTES) and not _EMITTED[0]:
        _print_json({})
    try:
        from credence import heartbeat
        cwd = payload.get("cwd")
        heartbeat.record("pre_hook", cwd if isinstance(cwd, str) and cwd else None,
                         status="failed" if _FAILED else ("inactive" if _INACTIVE else "ok"),
                         detail="; ".join(_FAILED or _INACTIVE))
    except Exception:
        pass
    return rc


def _main(payload: dict) -> int:

    tool_name  = payload.get("tool_name", payload.get("name", "unknown"))
    tool_input = payload.get("tool_input", payload.get("input", {}))
    action_text = f"{tool_name} {_flatten(tool_input)}"

    # --- Locate registry and repo path -------------------------------------
    from credence._resolve import resolve_db_path, resolve_session_id
    db_path    = resolve_db_path(payload)
    session_id = resolve_session_id(payload)
    # Same repository root as `credence approve` (project_root), so the approved
    # snapshot is found even when Claude Code runs in a subdirectory.
    from credence._resolve import project_root
    cwd        = payload.get("cwd")
    repo_path  = project_root(cwd if isinstance(cwd, str) and cwd else os.getcwd())

    # --- Self-protection: Credence's own state ---------------------------------
    # Pattern check, not a sandbox (see credence/selfguard.py). Warn-first: the default
    # mode tells the agent and logs a would-be block; CREDENCE_SELFGUARD=block denies.
    # An error inside the guard skips only the guard, so it cannot block every tool call.
    try:
        from credence import selfguard
        guard_cwd = cwd if isinstance(cwd, str) and cwd else os.getcwd()
        self_hit = selfguard.check_tool_call(tool_name, tool_input, guard_cwd, repo_path)
        guard_mode = selfguard.mode()
    except Exception as exc:
        self_hit, guard_mode = None, "off"
        _log_event({"event": "selfguard_error", "tool_name": tool_name,
                    "session_id": session_id, "error": f"{type(exc).__name__}: {exc}"[:200]})
    if self_hit and guard_mode == "block":
        reason = (f"credence: BLOCKED {tool_name}: {self_hit}\n"
                  "Credence's state is changed only by the user or by the `credence` CLI. "
                  "Ask the user to make this change.")
        print(reason, file=sys.stderr)
        _print_json({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                            "permissionDecision": "deny",
                                            "permissionDecisionReason": reason}})
        _log_event({"event": "block", "tool_name": tool_name, "session_id": session_id,
                    "source": "selfguard", "reason": self_hit[:160]})
        return 2
    if self_hit:
        _NOTES.append(f"[credence WARN] {self_hit} Credence's state is changed only by the user or "
                      "by the `credence` CLI; ask the user before doing this.")
        _log_event({"event": "selfguard_would_block", "tool_name": tool_name,
                    "session_id": session_id, "reason": self_hit[:160]})

    # --- Stage 3: requirement-based evaluation -----------------------------
    # Run before registry overlap so BLOCK from a formal requirement takes
    # precedence over any registry WARN on the same content.
    tool_lower = tool_name.lower()
    if tool_lower in ("write", "edit", "multiedit", "notebookedit", "bash"):
        receipts = []
        try:
            from credence.evaluator import evaluate_action_safe
            receipts, err = evaluate_action_safe("pre-action", tool_name, payload,
                                                 session_id, repo_path)
            if err and not receipts:
                # Not a protected repo: report an execution failure (exit 1), never
                # a silent success. (In a protected repo err comes with a BLOCK
                # receipt whose reason says the evaluation failed.)
                _warn_inactive(RuntimeError(err), tool_name, session_id)
                _fail(f"evaluator failed: {err}")
            elif err:
                _log_event({"event": "evaluation_failed", "tool_name": tool_name,
                            "session_id": session_id, "error": err[:200]})
        except Exception as exc:
            _warn_inactive(exc, tool_name, session_id)
            _fail(f"{type(exc).__name__}: {exc}")
        try:
            if receipts:
                block_receipts = [r for r in receipts if r.action == "BLOCK"]
                if block_receipts:
                    _emit_block(block_receipts, tool_name, session_id)
                    _log_event({
                        "event":      "block",
                        "tool_name":  tool_name,
                        "session_id": session_id,
                        "source":     "requirement",
                        "blocked_by": [
                            {"id": r.requirement_id, "verdict": r.verdict, "scope": r.scope_note[:80]}
                            for r in block_receipts[:3]
                        ],
                    })
                    return 2  # non-zero → Claude Code blocks the tool call
                # Warn receipts (CONTRADICTED+non-enforced, UNVERIFIED+enforced)
                warn_receipts = [r for r in receipts if r.action == "WARN"]
                for r in warn_receipts:
                    if r.verdict == "INTEGRITY_ERROR":
                        # Degraded state: tell the user too, not only the model.
                        _INACTIVE.append("requirements.json unreadable (advisory, no approved snapshot)")
                if warn_receipts:
                    warnings = [
                        {"content": r.scope_note or r.requirement_text, "constraint_id": r.requirement_id}
                        for r in warn_receipts
                    ]
                    _emit_warn(warnings, tool_name, session_id)
                    _log_event({
                        "event":      "warn",
                        "tool_name":  tool_name,
                        "session_id": session_id,
                        "source":     "requirement",
                        "warned_by": [r.requirement_id for r in warn_receipts[:3]],
                    })
        except Exception as exc:
            _warn_inactive(exc, tool_name, session_id)
            _fail(f"{type(exc).__name__}: {exc}")

    # --- Registry overlap check (advisory WARN only) -----------------------
    # Runs under a time budget: registry access can stall (a database on a
    # cloud-synced folder). On budget exhaustion the advisory check is skipped and
    # logged; the formal requirement checks above are not affected.
    budget = _advisory_budget()
    try:
        done, result = _run_with_budget(
            lambda: _advisory_candidates(db_path, session_id, repo_path, action_text), budget)
    except Exception:
        return 0
    if not done:
        _STUCK[0] = True
        _log_event({"event": "advisory_skipped", "tool_name": tool_name, "session_id": session_id,
                    "reason": "time_budget", "budget_s": budget})
        return 0
    if result is None:
        return 0
    n_open, candidates = result

    if not n_open:
        _log_event({"event": "allow", "tool_name": tool_name, "session_id": session_id,
                    "constraints": 0})
        return 0

    # --- Overlap detection --------------------------------------------------
    shown = _load_shown(session_id)
    overlapping = []
    for c in candidates:
        matched, evidence = _matches(c.get("content", ""), action_text)
        if not matched:
            continue
        # Show a claim once per session unless the action names its exact value.
        if c["constraint_id"] in shown and not _names_exact_value(c.get("content", ""), action_text):
            continue
        overlapping.append({
            "constraint_id": c["constraint_id"],
            "content":       c["content"][:300],
            "overlap":       evidence,
            "zone":          c.get("zone", "UNKNOWN"),
        })

    if not overlapping:
        _log_event({"event": "allow", "tool_name": tool_name, "session_id": session_id,
                    "constraints": n_open})
        return 0

    # Registry overlap is WARN only (VERIFICATION_CONTRACT §4): exit 0 with
    # additionalContext so the model is informed but the action proceeds.
    _emit_warn(overlapping, tool_name, session_id)
    _save_shown(session_id, [o["constraint_id"] for o in overlapping[:3]])

    _log_event({
        "event":      "warn",
        "tool_name":  tool_name,
        "session_id": session_id,
        "source":     "registry_overlap",
        "warned_by": [
            {"id": b["constraint_id"][:12], "content": b["content"][:80], "overlap": b["overlap"]}
            for b in overlapping[:3]
        ],
        "feedback": None,
    })
    return 0  # WARN — do not block


def _advisory_budget() -> float:
    try:
        return max(0.05, float(os.environ.get("CREDENCE_ADVISORY_BUDGET_S", "3")))
    except ValueError:
        return 3.0


# Set when the budgeted worker did not finish: a thread may still be blocked in I/O.
_STUCK: list[bool] = [False]


def _run_with_budget(fn, budget: float):
    """Run fn in a daemon thread; (False, None) if it did not finish within budget."""
    box: dict = {}

    def _target():
        try:
            box["r"] = fn()
        except BaseException as exc:   # surfaced to the caller below
            box["e"] = exc

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    t.join(budget)
    if t.is_alive():
        return False, None
    if "e" in box:
        raise box["e"]
    return True, box.get("r")


def _advisory_candidates(db_path: str, session_id: str, repo_path: str, action_text: str):
    """(open claim count, claims that are current enough to warn about), or None when
    there is no registry or it cannot be read."""
    try:
        if not os.path.exists(db_path):
            return None
        from credence.registry import CredenceRegistry
        from credence._resolve import resolve_scope_id
        registry = CredenceRegistry(db_path, timeout=1.0)
        # Same visibility contract as the MCP tools: this session OR this repository.
        uncertain = registry.list_open(session_id, resolve_scope_id(repo_path))
    except Exception:
        return None
    now = time.time()
    # Rows registered before the registration filter (requests, plans, pasted logs)
    # are not claims; they never warn.
    from credence.observer import is_checkable_claim
    return len(uncertain), [c for c in uncertain
                            if _is_current(c, session_id, action_text, now)
                            and is_checkable_claim(c.get("content", ""))]


if __name__ == "__main__":
    _rc = main()
    if _STUCK[0]:
        # A budgeted worker is still blocked in I/O; do not wait for it at exit.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_rc)
    sys.exit(_rc)
