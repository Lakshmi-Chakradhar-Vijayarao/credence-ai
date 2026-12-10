"""Who established a claim: the user, a deterministic check, or the agent.

Only two bases may set ``verified=1``:
  human_attested — the confirmation text is (part of) a prompt the
                   UserPromptSubmit observer captured from the user, or it
                   was confirmed in an interactive terminal (`credence confirm`);
  canonical      — the deterministic verifier checked inspectable evidence.
Anything else an agent supplies is recorded as *proposed* evidence
(``verified_by='agent_proposed'``) and the claim stays unverified.

An interactive terminal is not strong identity: an agent that can allocate a
pseudo-terminal, or write the local database directly, can still forge either
basis. See TRUST_BOUNDARY.md.
"""
from __future__ import annotations

import re

CONFIRM_PHRASES = frozenset({
    "actually", "confirmed", "i checked", "turns out", "verified",
    "it is", "it's", "the answer is", "we confirmed", "just checked",
    "double checked", "double-checked", "in fact", "correction",
    "to clarify", "clarification", "the actual", "the real",
    "per the docs", "per docs",
    "i verified", "we verified", "found out", "it turns out",
})
_STOPWORDS = frozenset({
    "the", "a", "an", "is", "it", "its", "this", "that", "for",
    "and", "or", "to", "of", "in", "on", "at", "by", "be", "are",
})


_HEDGE_RE = re.compile(
    r"\b(maybe|probably|perhaps|i think|i believe|roughly|approximately|not sure|"
    r"i guess|i'd guess|might be|could be|unsure|estimate|likely|unlikely|apparently|"
    r"presumably|supposedly|allegedly|i suspect|i assume|seems?|i hope|hopefully|"
    r"not certain|uncertain|unknown|unverified|unconfirmed)\b", re.I)

# Whole words only: as substrings, "limit is" contains "it is" and "unverified"
# contains "verified", which turned plain or negated statements into confirmations.
_CONFIRM_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in sorted(CONFIRM_PHRASES, key=len, reverse=True)) + r")\b",
    re.I)
# Any negation in the sentence makes it fail closed: "Actually, the rate limit is
# not 50" and "I never actually verified it" must not verify a claim at 50. A
# correction has to be stated positively ("Actually the rate limit is 60"), or
# confirmed with `credence confirm`. Unknown = unverified.
_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|nobody|nothing|neither|nor|cannot|can't|cant|haven't|hasn't|hadn't|"
    r"didn't|don't|doesn't|wasn't|weren't|isn't|aren't|won't|wouldn't|couldn't|shouldn't)\b"
    r"|n't\b", re.I)


# Reported speech: the sentence attributes the statement to someone else
# ("Bob said…", "according to the vendor…"). CLAUDE.md classes "Stripe says…" as
# a vendor claim and the observer registers "according to" as uncertain, so a
# relayed statement is never the user's own confirmation.
_ATTRIBUTION_RE = re.compile(
    r"\b(?:said|says|told|tells|claims?|claimed|reportedly|reported|according to|as per)\b", re.I)
# Text inside quotation marks is someone's words being quoted.
_QUOTED_RE = re.compile(r"\"[^\"]*\"|“[^”]*”|(?<![\w])'[^']*\s[^']*'(?![\w])")


# Agentive confirmation verbs say *who* checked. They count only when the user
# is the agent: sentence-initial ("Confirmed: 50", "Verified, it's 50") or after
# a first-person subject ("I/we (have/'ve/just/also/double) checked/verified").
# "The vendor confirmed 50" is an attributed external claim and "the limit is
# confirmed" leaves the agent unstated (ambiguous): neither attests; the user
# can confirm explicitly ("I checked: …" or `credence confirm <id>`).
_AGENTIVE_RE = re.compile(
    r"\b(?:double[- ]checked|confirmed|verified|checked|found out)\b", re.I)
_FIRST_PERSON_AGENT_RE = re.compile(
    r"(?:^|[\s,;:(])(?:i|we)(?:'ve|\s+have|\s+had|'d)?(?:\s+(?:just|also|already|now|then|personally|actually))*\s*$",
    re.I)
_LEADING_FILLER_RE = re.compile(r"^(?:\W|yes|yep|ok|okay|update|so|and|also)*$", re.I)


def _agentive_is_users(t: str) -> bool:
    """Every agentive confirmation verb in ``t`` is the user's own (see above)."""
    for m in _AGENTIVE_RE.finditer(t):
        before = t[:m.start()]
        # Look only at the clause the verb is in.
        clause = re.split(r"[.;:!?]|,\s*(?=\w)", before)[-1] if before else ""
        if _LEADING_FILLER_RE.match(clause.strip()) or _FIRST_PERSON_AGENT_RE.search(clause):
            continue
        if re.search(r"\bdouble$", clause.strip()) and _FIRST_PERSON_AGENT_RE.search(clause.strip()[:-6]):
            continue
        # Sentence-final affirmation ("… 3600 seconds confirmed."): the user's when
        # the user is already the agent earlier in the sentence, or when it follows
        # the value directly. "… and the vendor confirmed." stays third-party.
        if not re.sub(r"[\W_]", "", t[m.end():]):
            prev = (before.split() or [""])[-1]
            first_person_earlier = any(
                _FIRST_PERSON_AGENT_RE.search(t[:e.start()]) for e in _AGENTIVE_RE.finditer(before))
            if first_person_earlier or re.search(r"\d", prev) or prev in _UNIT_WORDS:
                continue
        return False
    return True


_UNIT_WORDS = frozenset({
    "s", "ms", "sec", "secs", "second", "seconds", "minute", "minutes", "min", "mins",
    "hour", "hours", "day", "days", "requests", "request", "rpm", "rps", "qps",
    "mb", "gb", "kb", "bytes", "connections", "retries", "threads", "workers", "percent",
})


def has_confirmation(text: str) -> bool:
    """Confirmation language without hedging, negation or attribution.

    Phrases match only as whole words or phrases. A sentence with any hedge
    ("actually it's probably 50"), any negation, reported speech ("Bob said
    it's confirmed"), or a confirmation verb whose agent is not the user ("The
    vendor confirmed…", "it is confirmed") is not a confirmation, and
    confirmation words inside quotation marks do not count."""
    t = text.lower().replace("’", "'")
    if _HEDGE_RE.search(t) or _NEGATION_RE.search(t) or _ATTRIBUTION_RE.search(t):
        return False
    t = _QUOTED_RE.sub(" ", t)
    if not _agentive_is_users(t):
        return False
    return bool(_CONFIRM_RE.search(t))


def _norm_statement(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def is_own_statement(sentence: str, claim_content: str) -> bool:
    """True when ``sentence`` is (part of) the claim's own statement.

    The sentence that registered a claim cannot also confirm it: otherwise a
    claim verifies itself when the same message is passed to autoverify, or when
    the agent cites the user's original claim as the confirming evidence."""
    s, c = _norm_statement(sentence), _norm_statement(claim_content)
    return bool(s) and s in c


# A request or question is not a confirmation, even when it contains the word
# "verified" ("Mark the rate limit claim as verified", "Can you confirm it is 60?").
_REQUEST_RE = re.compile(
    r"^\s*(?:(?:then|and|also|now|so|ok|okay)[,\s]+)*"
    r"(?:please|pls|kindly|can|could|would|will|should|shall|let's|lets|let\s+us|"
    r"mark|set|make|change|update|call|use|run|verify|confirm|check|tell|record|treat|"
    r"go|try|ensure|add|remove|write|save|register|resolve|show|list|summari[sz]e|look|find|"
    r"do|don't|do\s+not|is|are|does|did)\b", re.I)
_MARK_AS_RE = re.compile(r"\b(?:mark|flag|record|treat|set)\b.*\bas\s+(?:verified|confirmed)\b", re.I)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def is_confirmation_statement(sentence: str) -> bool:
    """One sentence that states a confirmation, not a request, question or hedge."""
    s = sentence.strip()
    if not s or "?" in s:
        return False
    if _REQUEST_RE.search(s) or _MARK_AS_RE.search(s):
        return False
    return has_confirmation(s)


def confirmation_sentences(text: str) -> list[str]:
    return [u.strip() for u in _SENT_SPLIT_RE.split(text or "") if is_confirmation_statement(u)]


def _tokens(text: str) -> set[str]:
    return set(re.sub(r"[^\w\s]", " ", text.lower()).split()) - _STOPWORDS


_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in _NUM_RE.findall(text or "")}


def matching_constraints(text: str, candidates: list[dict]) -> list[dict]:
    """Unverified constraints sharing >= 2 content tokens with ``text``.

    When both texts carry numbers they must share one: "I checked, the vendor
    rate limit is 100" confirms "rate limit is 100", never "rate limit is 50"."""
    tt, tn = _tokens(text), _numbers(text)
    out = []
    for c in candidates:
        content = c.get("content", "")
        # A stored request or question (rows registered before requests were
        # filtered out) is not a claim and can never be confirmed.
        if "?" in content or _REQUEST_RE.search(content) or _MARK_AS_RE.search(content):
            continue
        if len(tt & _tokens(content)) < 2:
            continue
        cn = _numbers(content)
        if tn and cn and not (tn & cn):
            continue
        out.append(c)
    return out


# --- subject matching ------------------------------------------------------
# A confirmation verifies a claim only when it names the claim's subject AND
# carries its value. "Actually it is 60." names nothing, so it verifies nothing.

_SUBJECT_PHRASES = (
    "requests per minute", "requests per second", "rate limit", "api version",
    "pool size", "batch size", "retry count", "max retries",
    "timeout", "ttl", "expiry", "expiration", "lifetime", "quota", "threshold",
    "limit", "price", "pricing", "cost", "capacity", "concurrency", "latency",
    "sla", "budget", "port", "token", "key", "version", "retries", "retry",
    "interval", "window", "rpm", "rps", "qps", "workers", "replicas",
    "connections", "backoff", "delay", "duration", "memory", "rate",
)
_PHRASE_RE = re.compile(
    r"\b(" + "|".join(re.escape(p).replace("\\ ", " ").replace(" ", r"\s?") for p in
                      sorted(_SUBJECT_PHRASES, key=len, reverse=True)) + r")\b")
# Words in front of a subject that do not change what it refers to.
_GENERIC_QUALIFIERS = frozenset({
    "vendor", "api", "our", "their", "current", "default", "actual", "real",
    "configured", "max", "maximum", "min", "minimum", "global", "new", "old",
    "total", "overall", "per", "my", "your", "its", "this", "that", "these",
    "actually", "confirmed", "checked", "verified", "think", "maybe", "probably",
    "believe", "guess", "estimated", "approximately", "roughly", "about", "set",
    "was", "were", "has", "have", "with", "from", "says", "said", "docs",
})


def _norm_subject_text(text: str) -> str:
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    t = re.sub(r"[_\-/]", " ", t.lower())
    return " ".join(re.sub(r"[^\w\s.]", " ", t).split())


def _canon(phrase: str) -> str:
    p = phrase.replace(" ", "")
    for cand in _SUBJECT_PHRASES:
        if cand.replace(" ", "") == p:
            return cand
    return phrase


def subjects(text: str) -> list[tuple[str, str | None]]:
    """(subject phrase, distinguishing qualifier or None) pairs named in ``text``."""
    t = _norm_subject_text(text)
    out = []
    for m in _PHRASE_RE.finditer(t):
        words = t[:m.start()].split()
        prev = words[-1] if words else ""
        qual = prev if (prev.isalpha() and len(prev) >= 3 and prev not in _STOPWORDS
                        and prev not in _GENERIC_QUALIFIERS) else None
        out.append((_canon(m.group(1)), qual))
    return out


def _subject_match(sentence: str, claim: str) -> str:
    """'named' when the sentence names the claim's subject (with its qualifier),
    'partial' when it names the subject without the claim's qualifier,
    'none' otherwise."""
    sent_subjects = {p for p, _ in subjects(sentence)}
    sent_words = set(_norm_subject_text(sentence).split())
    best = "none"
    for phrase, qual in subjects(claim):
        if phrase in sent_subjects:
            if qual is None or qual in sent_words:
                return "named"
            best = "partial"
    return best


def _value_ok(sentence: str, claim: str) -> bool:
    cn = _numbers(claim)
    return bool(_numbers(sentence) & cn) if cn else True


def _is_request_row(content: str) -> bool:
    return "?" in content or bool(_REQUEST_RE.search(content)) or bool(_MARK_AS_RE.search(content))


def classify_confirmation(sentence: str, candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split open claims for one confirmation sentence into (attest, unnamed).

    attest  — exactly one claim whose subject and value the sentence names
              (partial match on the subject only when it is the sole candidate).
    unnamed — claims the sentence could refer to but does not identify: it
              carries their value but names no subject, names the subject
              without the claim's qualifier, or names several claims at once.
              These are never verified."""
    claims = [c for c in candidates if not _is_request_row(c.get("content", ""))
              and not is_own_statement(sentence, c.get("content", ""))]
    tt = _tokens(_norm_subject_text(sentence))
    named, partial = [], []
    for c in claims:
        content = c.get("content", "")
        if not _value_ok(sentence, content):
            continue
        m = _subject_match(sentence, content)
        if m == "named" and len(tt & _tokens(_norm_subject_text(content))) >= 2:
            named.append(c)
        elif m == "partial":
            partial.append(c)
    if len(named) == 1:
        return named, []
    if len(named) > 1:
        return [], named
    # The subject is named without the claim's qualifier ("the timeout" for
    # "request timeout"): enough only when exactly one open claim fits.
    if len(partial) == 1:
        return partial, []
    if partial:
        return [], partial
    if not subjects(sentence) and _numbers(sentence):
        return [], [c for c in claims if _numbers(c.get("content", "")) & _numbers(sentence)]
    return [], []


UNNAMED_HINT = "Your confirmation did not name what it refers to — run `credence confirm {cid}`"


def open_candidates(reg, session_id: str | None, scope_id: str | None) -> list[dict]:
    """Unverified constraints in this repository (scope) or this session.

    Same visibility contract as the gate and credence_constraints (registry.list_open).
    """
    return [c for c in reg.list_open(session_id, scope_id) if not c.get("verified")]


def apply_confirmations(reg, text: str, session_id: str | None, scope_id: str | None,
                        attested: bool, proposed_by: str = "agent",
                        attested_at: str | None = None) -> tuple[list[str], list[str]]:
    """Apply confirmation language in ``text`` to matching open constraints.

    attested=True  → verify (basis human_attested).
    attested=False → record as proposed evidence only.
    Returns (verified_ids, proposed_ids).
    """
    sentences = confirmation_sentences(text)
    if not sentences:
        return [], []
    verified, proposed = [], []
    candidates = open_candidates(reg, session_id, scope_id)
    if attested and attested_at:
        # Only claims that existed before the user typed this text can be confirmed by it.
        from credence.registry import ts_strictly_after
        candidates = [c for c in candidates if ts_strictly_after(attested_at, c.get("created_at"))]
    for sent in sentences:
        attest, unnamed = classify_confirmation(sent, candidates)
        for c in attest:
            cid = c["constraint_id"]
            if cid in verified or cid in proposed:
                continue
            if attested:
                reg.verify(cid, sent[:200], evidence=f"user prompt: {sent[:200]}",
                           source="user", basis="human_attested")
                verified.append(cid)
            else:
                reg.propose(cid, sent[:200], f"agent-supplied text: {sent[:200]}", proposed_by)
                proposed.append(cid)
        if attested:
            for c in unnamed:
                cid = c["constraint_id"]
                if cid in verified or cid in proposed:
                    continue
                reg.propose(cid, sent[:200], f"user prompt (claim not named): {sent[:200]}",
                            "user", basis="user_unnamed")
                proposed.append(cid)
    return verified, proposed


def basis_label(c: dict) -> str:
    if c.get("verified"):
        return {
            "human_attested": "confirmed by you",
            "canonical": "checked against repository evidence",
        }.get(c.get("verification_basis") or "", "verified (basis not recorded)")
    if c.get("verified_by") == "agent_proposed":
        return "evidence proposed by agent — awaiting your confirmation"
    if c.get("verified_by") == "user_unnamed":
        return UNNAMED_HINT.format(cid=c.get("constraint_id", "<id>"))
    return "unverified"
