"""
credence/observer.py
====================
Passive conversation-stream observer for automatic epistemic tracking.

Registers uncertain values from user messages WITHOUT requiring model
cooperation. The model never needs to call credence_register — this hook
fires on every user message and does it automatically.

This removes the fundamental fragility of instruction-dependent enforcement:
if the model ignores CLAUDE.md, the registry is still populated.

Hook configuration (add to .claude/settings.json):
----------------------------------------------------
{
  "hooks": {
    "UserPromptSubmit": [
      {
        "hooks": [{
          "type": "command",
          "command": "python3 -m credence.observer"
        }]
      }
    ]
  }
}

The PreToolUse gate (hooks.py) is still required for enforcement.
This observer is the detection layer; hooks.py is the enforcement layer.

Exit codes: always 0 — observer never blocks.
"""

from __future__ import annotations

import json
import os
import re
import sys


# ── Uncertainty markers — authoritative copy lives in context_manager.py.
# Inline here to avoid a slow import on every hook invocation.
# Strong markers: fire unconditionally — these phrases almost exclusively signal uncertainty
_STRONG_MARKERS = frozenset({
    "not certain", "not sure", "uncertain", "tentative", "unverified",
    "approximately", "roughly", "i think", "i believe", "i'm not",
    "might be", "might not", "may be", "possibly", "perhaps",
    "i'd verify", "need to check", "should verify", "to verify",
    "approx", "tbd",
    "probably", "maybe", "provisionally", "preliminary", "supposedly",
    "ambiguous", "unclear", "hasn't clarified", "not yet clarified",
    "unconfirmed", "not confirmed", "not yet confirmed", "open question",
    "needs verification", "need to verify",
    "not yet decided", "not decided", "to be determined", "to be confirmed",
    "haven't confirmed", "haven't verified", "haven't checked",
    "depending on", "depends on whether", "subject to", "contingent on",
    "once we confirm", "once we verify", "pending confirmation",
    "as far as i know", "to my knowledge", "to my understanding",
    "if i recall", "i seem to recall", "last time i checked",
    "best of my knowledge",
    "working theory", "my assumption", "i'm assuming", "in theory",
    "could be wrong", "not 100%", "not entirely sure",
    "the vendor said", "they mentioned", "reportedly",
    "i read somewhere", "heard that", "we were told",
    "give or take", "ballpark", "order of magnitude", "in the range of",
    "somewhere around", "plus or minus", "estimated at",
    "untested", "not yet tested", "haven't tested", "not benchmarked",
    "iirc", "afaik", "if i recall correctly", "from memory",
    "off the top of my head", "as best i recall", "i think i remember",
    "i'm unsure", "unsure", "not sure which", "unsure of",
    "according to the rep", "per the ticket", "vendor claims",
    "sales rep said", "they told us", "our rep mentioned",
    "according to their docs", "according to the docs", "per their docs",
    "per the vendor", "from the vendor", "according to the vendor",
    "vendor estimate", "vendor ballpark", "vendor said",
    "the demo showed", "from the demo",
    "from a quote", "per the quote", "their estimate",
    "estimate is", "my estimate", "i'd estimate",
})

# Weak markers: only fire when a numeric value is also present.
# These phrases appear in both uncertainty and non-uncertainty contexts.
# "around 100 req/min" → register. "wrap around the list" → skip.
_WEAK_MARKERS = frozenset({
    "around", "assuming", "i guess", "i suppose",
    "seems like", "seems to be", "docs say", "the docs say",
})

_STRONG_RE = re.compile(
    r'\b(' + '|'.join(re.escape(m) for m in sorted(_STRONG_MARKERS, key=len, reverse=True)) + r')\b',
    re.IGNORECASE,
)
_WEAK_RE = re.compile(
    r'\b(' + '|'.join(re.escape(m) for m in sorted(_WEAK_MARKERS, key=len, reverse=True)) + r')\b',
    re.IGNORECASE,
)
# Kept for backward compatibility (used in tests)
_UNCERTAINTY_MARKERS = _STRONG_MARKERS | _WEAK_MARKERS
_MARKER_RE = _STRONG_RE

# Ghost constraint heuristic — same conditions as CLAUDE.md:
# numeric value + domain keyword + not inside a URL
_DOMAIN_KW_RE = re.compile(
    r'\b(rate[\s_-]?limit|auth[\s_-]?lifetime|token[\s_-]?expir|ttl|'
    r'api[\s_-]?version|pricing|cost[\s_-]?per|price[\s_-]?per|'
    r'quota|max[\s_-]?retries|timeout|concurrency|tokens?)\b',
    re.IGNORECASE,
)
_VENDOR_RE = re.compile(
    r"\b(vendor|provider|docs?|documentation|support|they|the api)\s+"
    r"(says?|said|claims?|claimed|states?|stated|told us|allows?|permits?|promises?)\b",
    re.IGNORECASE,
)
# No trailing \b — allows matching numbers glued to units: 30s, 5MB, 256KB, 50ms
_NUMERIC_RE   = re.compile(r'\b\d+(?:\.\d+)?')
_URL_CTX_RE   = re.compile(r'(?:://|[?=&/]v?)\d')


# A claim must state a checkable value: a number (with or without a unit), a
# version, a duration, or an identifier (snake_case, CONSTANT_NAME, camelCase,
# dotted.name, hex id, path, URL). Requests, plans, questions and to-dos carry
# none of that and made the PreToolUse overlap warning irrelevant.
_VALUE_TOKEN_RE = re.compile(
    r"(?<![\w.])v?\d+(?:[.,:]\d+)*(?:[a-zA-Z%/]+)?(?![\w])"        # 50, 3600s, 1.2.3, v2, 10:30
    r"|\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b"                              # snake_case, CONSTANT_NAME
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"                                  # camelCase
    r"|\b[A-Za-z_]\w+(?:\.[A-Za-z_]\w+)+\b"                          # dotted.name, file.ext (not e.g.)
    r"|\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b"           # hex id / sha
)
_PLAN_RE = re.compile(
    r"\b(?:i|we)\s+(?:want|wanna|need\s+to|would\s+like|plan|am\s+going|are\s+going|have\s+to)\b"
    r"|\bwant\s+you\s+to\b|\b(?:let'?s|lets)\b|\bwait\s+(?:before|until|for)\b"
    r"|\bto-?do\b|\bnext\s+step\b|\b(?:can|could|would)\s+you\b|\bplease\b"
    r"|\bgo\s+ahead\b|\bmake\s+sure\b",
    re.IGNORECASE,
)
_IMPERATIVE_RE = re.compile(
    r"^\s*(?:(?:then|and|also|now|so|ok|okay)[,\s]+)*"
    r"(?:create|build|send|post|push|publish|draft|fix|implement|start|stop|delete|open|"
    r"think|review|analy[sz]e|compare|give|get|need|want|take|put|move|copy|rename|"
    r"install|deploy|release|submit|reply|email|ask|wait)\b", re.IGNORECASE)
_WORD_DURATION_RE = re.compile(
    r"\b(?:an?|one|two|three|four|five|six|seven|eight|nine|ten|twelve|half\s+an?)\s+"
    r"(?:second|minute|hour|day|week|month|year)s?\b", re.IGNORECASE)


def _clause_is_checkable(t: str) -> bool:
    from credence.attest import _REQUEST_RE
    t = re.sub(r"^\s*\d+[.)]\s+", "", t.strip())     # list marker, not a value
    if "?" in t or _REQUEST_RE.search(t) or _PLAN_RE.search(t) \
            or _IMPERATIVE_RE.search(t):
        return False
    return bool(_VALUE_TOKEN_RE.search(t) or _WORD_DURATION_RE.search(t))


def is_checkable_claim(text: str) -> bool:
    """True when `text` asserts a checkable value: a number, version, duration or
    identifier. False for requests, plans, to-dos and questions. A sentence passes
    when any one clause (split at , ; but) does, so "Please use 30s, I think the
    vendor max is 30." is still a claim. The subject is matched later, by the hook,
    so a claim without one simply never overlaps."""
    if "<" in text and ">" in text or "\t" in text or len(text.split()) > 60:   # markup / log / pasted block
        return False
    return any(_clause_is_checkable(c)
               for c in re.split(r"[,;]|\s-\s|\bbut\b", text))


def _classify(text: str) -> tuple[bool, str]:
    """Return (should_register, source_type) for a text fragment."""
    ok, src = _classify_uncertain(text)
    if ok and not is_checkable_claim(text):
        return False, ""
    return ok, src


def _classify_uncertain(text: str) -> tuple[bool, str]:
    """Uncertainty signal only (hedge, vendor attribution, ghost numeric)."""
    lower = text.lower()

    # Strong marker → register unconditionally
    if _STRONG_RE.search(lower):
        return True, "user_estimate"

    # Weak marker → only register when a numeric value is also present.
    # Prevents "wrap around the list" / "seems like a clean design" from firing.
    if _WEAK_RE.search(lower) and _NUMERIC_RE.search(text):
        return True, "user_estimate"

    # Vendor attribution with a number: "the vendor says ... 100 requests per minute"
    if _VENDOR_RE.search(text) and _NUMERIC_RE.search(text) and not _URL_CTX_RE.search(text):
        return True, "vendor_claim"

    # Ghost heuristic: numeric + domain keyword + not a URL value. A request or
    # question ("Please change rate_limit to 100", "Is the timeout 30?") is an
    # instruction to the agent, not a statement of fact, so it is not registered.
    from credence.attest import _REQUEST_RE
    if "?" in text or _REQUEST_RE.search(text):
        return False, ""
    if (_NUMERIC_RE.search(text)
            and _DOMAIN_KW_RE.search(text)
            and not _URL_CTX_RE.search(text)):
        return True, "vendor_claim"

    return False, ""


def _derive_session_id() -> str:
    """Stable session id from cwd — matches CLAUDE.md auto-derivation.
    Kept for backward compatibility; hooks use credence._resolve."""
    from credence._resolve import derive_session_id
    return derive_session_id()


def observe(text: str, session_id: str, db_path: str, scope_id: str | None = None) -> bool:
    """
    Inspect a text fragment and register it if uncertain.
    Returns True if a registration was made.
    """
    text = text.strip()
    if len(text) < 12:
        return False

    should, source_type = _classify_uncertain(text)   # cheap pre-check; sentences are filtered below
    if not should:
        return False

    try:
        from credence.registry import CredenceRegistry
        reg = CredenceRegistry(db_path)
        registered = 0
        # Signals can be spread over two short sentences; keep short messages whole.
        sentences = _qualifying_sentences(text) or ([text] if len(text) <= 300 and is_checkable_claim(text) else [])
        for sentence in sentences:
            ok, src = _classify(sentence)
            reg.register(
                content=sentence[:300],
                session_id=session_id,
                j_score=0.0,
                zone="LOW",
                source=src if ok else source_type,
                constraint_type="observation",
                scope_id=scope_id,
            )
            registered += 1
        return registered > 0
    except Exception:
        return False


def _qualifying_sentences(text: str) -> list[str]:
    """Register the specific sentences that carry an uncertain value, not the whole
    message: a constraint must be short enough that word overlap with a later write
    means something. At most _MAX_PER_MESSAGE per message."""
    out = []
    for s in _SENT_SPLIT_RE.split(text):
        s = s.strip()
        if len(s) >= 12 and _classify(s)[0]:
            out.append(s)
        if len(out) >= _MAX_PER_MESSAGE:
            break
    return out


# Blocks the harness inserts into the user turn (background-task results,
# reminders, messages from subagents, slash-command echoes). They are not
# statements by the user, so they must never be registered as constraints.
_HARNESS_BLOCK_RE = re.compile(
    r"<(task-notification|system-reminder|agent-message|command-name|"
    r"command-message|command-args|local-command-stdout|local-command-caveat|"
    r"pasted_content)\b"
    r"[^>]*>.*?</\1(?:\s+id=\"[^\"]*\")?>",
    re.DOTALL,
)
# Pasted material (documents, reviews, logs the user quotes) is not the user's own
# statement either: registering it made one long paste block every later write.

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_MAX_PER_MESSAGE = 5


def _extract_text(payload: dict) -> str:
    """Pull user message text from a UserPromptSubmit hook payload."""
    # Claude Code sends the prompt as either a string or a list of content parts
    content = payload.get("prompt", payload.get("message", ""))
    if isinstance(content, list):
        text = " ".join(
            p.get("text", "") for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    else:
        text = str(content) if content else ""
    return _HARNESS_BLOCK_RE.sub(" ", text).strip()


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except (json.JSONDecodeError, ValueError):
        return 0

    text = _extract_text(payload)
    if not text:
        return 0

    from credence._resolve import resolve_db_path, resolve_session_id, resolve_scope_id
    db_path    = resolve_db_path(payload)
    session_id = resolve_session_id(payload)

    if not os.path.exists(db_path):
        return 0

    cwd = payload.get("cwd")
    cwd = cwd if isinstance(cwd, str) and cwd else None
    scope_id = resolve_scope_id(cwd)
    status, detail = "ok", ""
    try:
        from credence.registry import CredenceRegistry
        from credence.attest import apply_confirmations
        reg = CredenceRegistry(db_path)
        # This text is what the user typed: record its hash so a later relayed
        # confirmation can be checked, and apply any confirmation it contains.
        reg.record_user_prompt(text, scope_id)
        confirmed, _ = apply_confirmations(reg, text, session_id, scope_id, attested=True)
    except Exception as exc:
        status, detail = "inactive", f"{type(exc).__name__}: {exc}"
        confirmed = []
    # A confirmation that resolved an existing claim is not a new uncertain claim,
    # but the rest of the message may carry new ones: observe it without the
    # confirming sentences (previously the whole message was skipped).
    if confirmed:
        try:
            from credence.attest import confirmation_sentences
            rest = text
            for sent in confirmation_sentences(text):
                rest = rest.replace(sent, " ")
            rest = rest.strip()
        except Exception:
            rest = ""
        if rest:
            observe(rest, session_id, db_path, scope_id=scope_id)
    else:
        observe(text, session_id, db_path, scope_id=scope_id)
    try:
        from credence import heartbeat
        heartbeat.record("observer", cwd, status=status, detail=detail)
    except Exception:
        pass
    return 0  # observer never blocks


if __name__ == "__main__":
    sys.exit(main())
