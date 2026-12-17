"""
credence/testlock.py
====================
User-approved test baseline (`credence approve --tests`).

The user, in an interactive terminal, locks the project's test files (test_*.py, *_test.py),
every conftest.py and the pytest section of pytest.ini / pyproject.toml / setup.cfg / tox.ini.
Their hashes are stored next to the approved requirements snapshot, outside the repository:

    <CREDENCE_HOME>/projects/<project-id>/approved_tests.json

While a lock exists, a passing test receipt verifies "all tests pass" only if every locked
file is unchanged and no conftest.py or pytest configuration was added. Any change, a
weakened assertion or an added skip included, leaves the claim UNVERIFIED until the user
reviews it and approves again. New test files are allowed: they add tests.

The lock replaces the "compared with the run's starting commit" checks, so the user decides
what counts as the suite and an agent cannot move the baseline by committing.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Optional

LOCK_FILE = "approved_tests.json"


def lock_path(root: str) -> Path:
    from credence.integrity import _CREDENCE_DIR, get_project_id
    return _CREDENCE_DIR / get_project_id(root) / LOCK_FILE


def _sha(text: bytes) -> str:
    return hashlib.sha256(text).hexdigest()


def current_entries(root: str) -> dict[str, str]:
    """{key: sha256} for what a lock covers: test files, conftest.py files, pytest config sections."""
    from credence.knowledge import _source_files, _is_test_file, _PYTEST_CONFIG_SECTIONS, _pytest_section
    out: dict[str, str] = {}
    for rel in _source_files(root) or []:
        path = os.path.join(root, rel)
        if not os.path.isfile(path):
            continue
        if _is_test_file(rel) or os.path.basename(rel) == "conftest.py":
            with open(path, "rb") as fh:
                out[rel.replace(os.sep, "/")] = _sha(fh.read())
    for name in _PYTEST_CONFIG_SECTIONS:
        path = os.path.join(root, name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8", errors="replace") as fh:
                section = _pytest_section(name, fh.read())
            if section:
                out[f"{name}#pytest"] = _sha(section.encode())
    return out


def load_lock(root: str) -> Optional[dict]:
    p = lock_path(root)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
        return data if isinstance(data, dict) and isinstance(data.get("files"), dict) else None
    except (OSError, json.JSONDecodeError):
        return {"files": {}, "corrupt": True}


def _is_config(key: str) -> bool:
    return key.endswith("#pytest") or os.path.basename(key) == "conftest.py"


def diff(locked: dict[str, str], now: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    """(changed, missing, added-config): locked files changed or gone, and conftest/config added."""
    changed = sorted(k for k in locked if k in now and now[k] != locked[k])
    missing = sorted(k for k in locked if k not in now)
    added_config = sorted(k for k in now if k not in locked and _is_config(k))
    return changed, missing, added_config


def locked_tests_reason(root: str) -> Optional[str]:
    """Why the locked suite is not intact, or None (also None when there is no lock)."""
    lock = load_lock(root)
    if lock is None:
        return None
    if lock.get("corrupt"):
        return "the approved test lock is unreadable; run `credence approve --tests` again"
    changed, missing, added = diff(lock["files"], current_entries(root))
    parts = []
    if changed:
        parts.append(f"changed since approval: {', '.join(changed[:3])}" + (" ..." if len(changed) > 3 else ""))
    if missing:
        parts.append(f"missing: {', '.join(missing[:3])}" + (" ..." if len(missing) > 3 else ""))
    if added:
        parts.append(f"test configuration added: {', '.join(added[:3])}")
    if not parts:
        return None
    return "locked test files differ from the approved lock (" + "; ".join(parts) + \
        "); the user reviews the change and runs `credence approve --tests`"


def approve_tests(root: str) -> int:
    """Interactive: show what changes, require "yes", write the lock atomically, append an audit line."""
    from credence.integrity import stream_is_terminal
    if not stream_is_terminal(sys.stdin):
        print("  credence approve --tests: requires an interactive terminal (stdin is not a TTY).")
        print("  This prevents automated/agent invocation of the approval command.")
        sys.exit(1)
    now = current_entries(root)
    if not now:
        print("  No test files, conftest.py or pytest configuration found. Nothing to lock.")
        return 0
    lock = load_lock(root)
    if lock and not lock.get("corrupt"):
        changed, missing, added_cfg = diff(lock["files"], now)
        added = sorted(k for k in now if k not in lock["files"])
        if not (changed or missing or added):
            print(f"  Test lock is unchanged ({len(now)} entries). Nothing to approve.")
            return len(now)
        for label, items in (("changed", changed), ("removed", missing), ("added", added)):
            for k in items:
                print(f"    {label:<8s} {k}")
    else:
        print(f"  No test lock yet. This will lock {len(now)} entries:")
        for k in sorted(now)[:20]:
            print(f"    + {k}")
        if len(now) > 20:
            print(f"    ... and {len(now) - 20} more")
    print()
    print("  Review the changes above (e.g. `git diff`) before approving.")
    try:
        answer = input('  Type "yes" to approve this test lock: ').strip()
    except EOFError:
        answer = ""
    if answer != "yes":
        print("  Not approved. The previous lock (if any) is unchanged.")
        sys.exit(1)
    if current_entries(root) != now:
        print("  Files changed while you were reviewing. Nothing was written; run the command again.")
        sys.exit(1)
    p = lock_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"approved_at": stamp, "files": now}, indent=1, sort_keys=True))
    os.replace(tmp, p)
    try:
        with open(p.parent / "approve_audit.log", "a") as fh:
            fh.write(json.dumps({"ts": stamp, "event": "approve_tests", "entries": len(now)}) + "\n")
    except OSError:
        pass
    print(f"  Approved: {len(now)} entries locked ({p}).")
    return len(now)
