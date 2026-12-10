"""Candidate requirements from values the project already configures.

Lists numeric settings whose key names suggest an operational limit. Nothing is
saved: the developer decides which values are consequential.
"""
from __future__ import annotations

import os
import re

_KEY_RE = re.compile(
    r"(timeout|retries|retry|rate[_-]?limit|ttl|expir|max[_-]|_max$|^max|limit|"
    r"pool[_-]?size|concurrency|workers|port$|backoff|deadline|budget|quota)", re.I)
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", "dist", "build",
              ".credence", ".claude", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
_SKIP_FILES = {"package-lock.json", "composer.lock", "tsconfig.json", ".mcp.json", "package.json"}
_MAX_FILES = 60
_MAX_CANDIDATES = 15


def _config_files(root: str) -> list[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS and not d.startswith(".")]
        if os.path.relpath(dirpath, root).count(os.sep) >= 3:
            dirnames[:] = []
        for fn in sorted(filenames):
            if fn in _SKIP_FILES or not fn.endswith((".yaml", ".yml", ".toml", ".json")):
                continue
            out.append(os.path.join(dirpath, fn))
            if len(out) >= _MAX_FILES:
                return out
    return out


def candidate_requirements(root: str) -> list[dict]:
    from credence.evaluator import _parse_proposed_text
    from credence.requirements import load_requirements
    existing = {(r.get("file"), r.get("key")) for r in load_requirements(root)}
    cands = []
    for path in _config_files(root):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read(200_000)
        except OSError:
            continue
        cf = _parse_proposed_text(path, text)
        if cf is None:
            continue
        rel = os.path.relpath(path, root)
        for key, val in sorted(cf.numeric_values.items()):
            leaf = key.split(".")[-1]
            if "[" in key or not _KEY_RE.search(leaf) or (rel, key) in existing:
                continue
            display = int(val) if float(val).is_integer() else val
            cands.append({
                "file": rel, "key": key, "value": val, "display": display,
                "command": f"credence remember numeric_max --file {rel} --key {key} --max {display}",
            })
            if len(cands) >= _MAX_CANDIDATES:
                return cands
    return cands
