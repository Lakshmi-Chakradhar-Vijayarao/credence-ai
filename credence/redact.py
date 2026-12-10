"""Pattern-based credential redaction applied before persistence and display.

Recognises common shapes only (key=value assignments with secret-like names,
OpenAI/Anthropic-style sk- keys, GitHub tokens, AWS access key ids, private-key
blocks, long base64 runs). It cannot detect every secret.
"""
from __future__ import annotations

import re
from typing import Optional

REDACTED = "[REDACTED]"

_PATTERNS = [
    re.compile(r'(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|'
               r'private[_-]?key|auth[_-]?token|bearer|credential|client[_-]?secret)'
               r'(\s*[=:]\s*)(["\']?)[^\s"\']+\3'),
    re.compile(r'\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}'),
    re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}'),
    re.compile(r'\bAKIA[0-9A-Z]{16}\b'),
    re.compile(r'\bxox[baprs]-[A-Za-z0-9-]{10,}'),
    re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(-----END [A-Z ]*PRIVATE KEY-----|$)'),
    re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----'),
]
# Long opaque runs (base64 / random tokens). Only runs mixing upper case, lower
# case and digits are redacted, so hex digests and repeated characters survive.
_OPAQUE = re.compile(r'[A-Za-z0-9+/_-]{40,}={0,2}')


def _opaque(m: re.Match) -> str:
    t = m.group(0)
    if any(c.isupper() for c in t) and any(c.islower() for c in t) and any(c.isdigit() for c in t):
        return REDACTED
    return t


def _sub_assignment(m: re.Match) -> str:
    return f"{m.group(1)}{m.group(2)}{REDACTED}"


def redact(value: Optional[str]) -> Optional[str]:
    if not value:
        return value
    value = _PATTERNS[0].sub(_sub_assignment, value)
    for pat in _PATTERNS[1:-1]:
        value = pat.sub(REDACTED, value)
    return _OPAQUE.sub(_opaque, value)
