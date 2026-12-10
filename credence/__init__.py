"""
Credence — epistemic enforcement layer for AI-assisted coding.

Tracks uncertain values from conversation and blocks writes until verified.
Works with any coding agent. Zero API key required.

Primary interface — MCP server:
    pip install "credence-guard[mcp]"
    credence-server              # starts the MCP server

Zero-API Python interface:
    CredenceRegistry             # SQLite constraint store
    CredenceMemory               # cross-session epistemic memory
    wrap(fn, context)            # wrap any compress function with faithfulness guard

CLI:
    credence demo                # 30-second smoke test, no setup
    credence stats               # false-positive rate from real usage
    credence feedback 1|2|3      # tag last gate block as TP/FP/skip
"""

from __future__ import annotations

import importlib

# Hooks import ``credence.<module>`` on every tool call, which runs this file
# first. Public names are resolved lazily so that importing the package never
# pulls in optional heavy dependencies (``wrap`` imports the Anthropic SDK).
_LAZY = {
    "CredenceRegistry": ".registry",
    "CredenceMemory": ".memory",
    "wrap": ".wrap",
    "WrapResult": ".wrap",
    "measure_fcr": ".wrap",
}


def __getattr__(name: str):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module 'credence' has no attribute {name!r}")
    value = getattr(importlib.import_module(mod, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))


__version__ = "1.2.5"
__all__ = [
    "CredenceRegistry",
    "CredenceMemory",
    "wrap", "WrapResult", "measure_fcr",
]
