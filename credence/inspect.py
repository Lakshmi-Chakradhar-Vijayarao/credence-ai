"""
credence/inspect.py
===================
Repository inspection: git state, evidence discovery, and artifact freshness.

Provides the data layer for `credence inspect` and `credence verify`.
All operations are read-only. No network calls. No LLM calls.

Public API:
    inspect_repo(repo_path)  → RepoState
    find_evidence(repo_path) → EvidenceSet
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class ChangedFile:
    path: str
    status: str          # "modified" | "added" | "deleted" | "renamed" | "staged" | "untracked"
    staged: bool
    diff_lines: list[str] = field(default_factory=list)


@dataclass
class TestArtifact:
    path: str
    format: str          # "pytest_xml" | "jest_json" | "tap" | "unknown"
    passed: int
    failed: int
    errors: int
    skipped: int
    commit_sha: Optional[str]  # None if not embedded in artifact
    is_fresh: Optional[bool]   # True/False/None (None = cannot determine)


@dataclass
class ConfigFile:
    path: str
    format: str          # "yaml" | "toml" | "json" | "env" | "ini"
    numeric_values: dict[str, float]  # key_path → value


@dataclass
class LockfileChange:
    path: str
    added: list[str]      # ["requests==2.31.0", ...]
    removed: list[str]
    changed: list[str]    # ["httpx: 0.26.0 → 0.27.0", ...]


@dataclass
class EvidenceSet:
    test_artifacts: list[TestArtifact]
    config_files: list[ConfigFile]
    lockfile_changes: list[LockfileChange]
    benchmark_files: list[str]


@dataclass
class RepoState:
    repo_path: str
    head_sha: Optional[str]
    parent_sha: Optional[str]
    changed_files: list[ChangedFile]
    has_uncommitted: bool
    single_commit: bool   # no parent available


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------

_SECRET_RE = re.compile(
    r'(?i)(api[_\-]?key|secret|token|password|passwd|credential|private[_\-]?key|auth[_\-]?token)\s*[=:]\s*\S+',
    re.IGNORECASE,
)
_REDACT = "[REDACTED]"


def _redact(text: str) -> str:
    return _SECRET_RE.sub(lambda m: m.group(0).split("=")[0].split(":")[0] + "=" + _REDACT, text)


def _run(cmd: list[str], cwd: str) -> tuple[int, str]:
    try:
        result = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=30
        )
        return result.returncode, result.stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return 1, ""


def _head_sha(repo_path: str) -> Optional[str]:
    rc, out = _run(["git", "rev-parse", "HEAD"], repo_path)
    return out.strip() if rc == 0 and out.strip() else None


def _parent_sha(repo_path: str) -> Optional[str]:
    rc, out = _run(["git", "rev-parse", "HEAD~1"], repo_path)
    return out.strip() if rc == 0 and out.strip() else None


def _changed_files(repo_path: str, parent_sha: Optional[str]) -> list[ChangedFile]:
    files: list[ChangedFile] = []

    if parent_sha:
        # Committed changes vs parent
        rc, out = _run(["git", "diff", "--name-status", parent_sha, "HEAD"], repo_path)
        if rc == 0:
            for line in out.splitlines():
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    status_code, path = parts[0].strip(), parts[1].strip()
                    status = {
                        "M": "modified", "A": "added", "D": "deleted",
                    }.get(status_code[0], "modified")
                    files.append(ChangedFile(path=path, status=status, staged=False))

    # Staged changes
    rc, out = _run(["git", "diff", "--name-status", "--cached"], repo_path)
    if rc == 0:
        for line in out.splitlines():
            parts = line.split("\t", 1)
            if len(parts) == 2:
                status_code, path = parts[0].strip(), parts[1].strip()
                status = {"M": "modified", "A": "added", "D": "deleted"}.get(status_code[0], "modified")
                # Don't duplicate if already in committed changes
                existing_paths = {f.path for f in files}
                if path not in existing_paths:
                    files.append(ChangedFile(path=path, status=status, staged=True))

    # Unstaged changes
    rc, out = _run(["git", "diff", "--name-status"], repo_path)
    if rc == 0:
        for line in out.splitlines():
            parts = line.split("\t", 1)
            if len(parts) == 2:
                status_code, path = parts[0].strip(), parts[1].strip()
                status = {"M": "modified", "A": "added", "D": "deleted"}.get(status_code[0], "modified")
                existing_paths = {f.path for f in files}
                if path not in existing_paths:
                    files.append(ChangedFile(path=path, status=status, staged=False))

    # Untracked files
    rc, out = _run(["git", "ls-files", "--others", "--exclude-standard"], repo_path)
    if rc == 0:
        for path in out.splitlines():
            path = path.strip()
            if path:
                files.append(ChangedFile(path=path, status="untracked", staged=False))

    return files


def _get_diff_lines(repo_path: str, file_path: str) -> list[str]:
    rc, out = _run(["git", "diff", "HEAD", "--", file_path], repo_path)
    if rc != 0:
        rc, out = _run(["git", "diff", "--cached", "--", file_path], repo_path)
    lines = [_redact(line) for line in out.splitlines()[:100]]
    return lines


# ---------------------------------------------------------------------------
# Evidence discovery
# ---------------------------------------------------------------------------

_PYTEST_XML_PATTERNS = ["pytest-results.xml", "test-results.xml", "junit.xml", "results.xml"]
_JEST_JSON_PATTERNS = ["jest-results.json", "test-results.json"]
_BENCHMARK_PATTERNS = ["benchmark*.json", "bench*.json", "perf*.json", "performance*.json"]
_LOCKFILE_PATTERNS = ["poetry.lock", "package-lock.json", "yarn.lock", "requirements.txt",
                      "Pipfile.lock", "Gemfile.lock", "go.sum", "Cargo.lock"]
_CONFIG_PATTERNS = {
    "yaml": ["*.yaml", "*.yml", "config.yaml", "settings.yaml", "app.yaml"],
    "toml": ["*.toml", "pyproject.toml"],
    "json": ["config.json", "settings.json", "appsettings.json"],
    "env":  [".env", ".env.example", ".env.local"],
}


def _find_files(root: str, patterns: list[str], max_depth: int = 4) -> list[str]:
    found = []
    root_path = Path(root)
    for pattern in patterns:
        for p in root_path.rglob(pattern):
            # Skip .git directory and common build dirs
            if any(part.startswith(".git") or part in ("node_modules", "__pycache__", ".tox", "venv", ".venv")
                   for part in p.parts):
                continue
            depth = len(p.relative_to(root_path).parts)
            if depth <= max_depth:
                found.append(str(p))
    return found


def _parse_pytest_xml(path: str, head_sha: Optional[str]) -> Optional[TestArtifact]:
    try:
        tree = ET.parse(path)
        root = tree.getroot()
        # Handle both <testsuites> and <testsuite> roots
        if root.tag == "testsuites":
            suites = root.findall("testsuite")
        else:
            suites = [root]

        passed = failed = errors = skipped = 0
        for suite in suites:
            failed += int(suite.get("failures", 0)) + int(suite.get("errors", 0))
            errors += int(suite.get("errors", 0))
            skipped += int(suite.get("skipped", 0))
            total = int(suite.get("tests", 0))
            passed += total - failed - skipped

        # Check if artifact is fresh relative to HEAD
        is_fresh = None
        if head_sha:
            try:
                artifact_mtime = os.path.getmtime(path)
                # Get commit timestamp
                result = subprocess.run(
                    ["git", "log", "-1", "--format=%ct", "HEAD"],
                    capture_output=True, text=True, timeout=10,
                    cwd=os.path.dirname(path),
                )
                if result.returncode == 0:
                    commit_time = int(result.stdout.strip())
                    is_fresh = artifact_mtime >= commit_time
            except Exception:
                pass

        return TestArtifact(
            path=path,
            format="pytest_xml",
            passed=passed,
            failed=failed,
            errors=errors,
            skipped=skipped,
            commit_sha=None,
            is_fresh=is_fresh,
        )
    except Exception:
        return None


def _parse_jest_json(path: str) -> Optional[TestArtifact]:
    try:
        with open(path) as f:
            data = json.load(f)
        passed = data.get("numPassedTests", 0)
        failed = data.get("numFailedTests", 0)
        skipped = data.get("numPendingTests", 0) + data.get("numTodoTests", 0)
        return TestArtifact(
            path=path, format="jest_json",
            passed=passed, failed=failed, errors=0, skipped=skipped,
            commit_sha=None, is_fresh=None,
        )
    except Exception:
        return None


_NUMERIC_RE = re.compile(r'\b(\d+(?:\.\d+)?)\b')


def _parse_config_yaml(path: str) -> Optional[ConfigFile]:
    try:
        import yaml  # type: ignore
        with open(path) as f:
            data = yaml.safe_load(f)
        numerics = {}
        _flatten_dict(data, "", numerics)
        return ConfigFile(path=path, format="yaml", numeric_values=numerics)
    except Exception:
        return None


def _parse_config_toml(path: str) -> Optional[ConfigFile]:
    try:
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib  # type: ignore
        with open(path, "rb") as f:
            data = tomllib.load(f)
        numerics: dict[str, float] = {}
        _flatten_dict(data, "", numerics)
        return ConfigFile(path=path, format="toml", numeric_values=numerics)
    except Exception:
        return None


def _flatten_dict(obj, prefix: str, out: dict[str, float], depth: int = 0) -> None:
    if depth > 6:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else k
            _flatten_dict(v, key, out, depth + 1)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    elif isinstance(obj, list):
        for i, item in enumerate(obj[:10]):
            _flatten_dict(item, f"{prefix}[{i}]", out, depth + 1)


def _parse_lockfile_diff(repo_path: str, lockfile_path: str, parent_sha: Optional[str]) -> Optional[LockfileChange]:
    if not parent_sha:
        return None
    rc, diff = _run(
        ["git", "diff", parent_sha, "HEAD", "--", lockfile_path],
        repo_path
    )
    if rc != 0 or not diff.strip():
        return None

    added, removed, changed = [], [], []

    # requirements.txt style: simple package==version lines
    if lockfile_path.endswith("requirements.txt"):
        for line in diff.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                pkg = line[1:].strip()
                if pkg and not pkg.startswith("#"):
                    added.append(pkg)
            elif line.startswith("-") and not line.startswith("---"):
                pkg = line[1:].strip()
                if pkg and not pkg.startswith("#"):
                    removed.append(pkg)
    # package-lock.json style: look for version changes
    elif lockfile_path.endswith("package-lock.json"):
        pkg_re = re.compile(r'"node_modules/([^"]+)"')
        ver_re = re.compile(r'"version":\s*"([^"]+)"')
        # Simple heuristic: count + and - version lines
        for line in diff.splitlines():
            if line.startswith("+") and "version" in line:
                m = ver_re.search(line)
                if m:
                    added.append(f"version {m.group(1)}")
            elif line.startswith("-") and "version" in line:
                m = ver_re.search(line)
                if m:
                    removed.append(f"version {m.group(1)}")

    if not (added or removed or changed):
        return None
    return LockfileChange(path=lockfile_path, added=added, removed=removed, changed=changed)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def inspect_repo(repo_path: str) -> RepoState:
    """
    Inspect the current state of a git repository.

    Returns a RepoState with changed files, HEAD SHA, and parent SHA.
    Safe to call on any git repository — handles single-commit repos,
    uncommitted changes, and missing git gracefully.
    """
    repo_path = str(Path(repo_path).resolve())
    head_sha = _head_sha(repo_path)
    parent_sha = _parent_sha(repo_path)
    single_commit = head_sha is not None and parent_sha is None

    changed = _changed_files(repo_path, parent_sha)

    # Enrich with diff lines for modified files (redacted)
    for f in changed:
        if f.status in ("modified", "added") and not f.diff_lines:
            f.diff_lines = _get_diff_lines(repo_path, f.path)

    # has_uncommitted = True when there are staged, unstaged-modified, or untracked changes
    has_uncommitted = any(f.staged or f.status == "untracked" for f in changed) or any(
        f.status in ("modified", "added", "deleted") and not f.staged
        for f in changed
        if not any(cf.path == f.path and cf.staged for cf in changed)
    )

    return RepoState(
        repo_path=repo_path,
        head_sha=head_sha,
        parent_sha=parent_sha,
        changed_files=changed,
        has_uncommitted=has_uncommitted,
        single_commit=single_commit,
    )


def find_evidence(repo_path: str, changed_files: Optional[list[ChangedFile]] = None) -> EvidenceSet:
    """
    Discover verification evidence in the repository.

    Locates test artifacts, config files with numeric values, lockfile changes,
    and benchmark files. All reads are from disk — no network, no LLM.
    """
    repo_path = str(Path(repo_path).resolve())
    head_sha = _head_sha(repo_path)
    parent_sha = _parent_sha(repo_path)

    # Test artifacts
    test_artifacts: list[TestArtifact] = []
    for pattern in _PYTEST_XML_PATTERNS:
        for p in _find_files(repo_path, [pattern]):
            artifact = _parse_pytest_xml(p, head_sha)
            if artifact:
                test_artifacts.append(artifact)
    for pattern in _JEST_JSON_PATTERNS:
        for p in _find_files(repo_path, [pattern]):
            artifact = _parse_jest_json(p)
            if artifact:
                test_artifacts.append(artifact)

    # Config files
    config_files: list[ConfigFile] = []
    for fmt, patterns in _CONFIG_PATTERNS.items():
        for p in _find_files(repo_path, patterns):
            if fmt == "yaml":
                cf = _parse_config_yaml(p)
            elif fmt == "toml":
                cf = _parse_config_toml(p)
            else:
                cf = None
            if cf and cf.numeric_values:
                config_files.append(cf)

    # Lockfile changes
    lockfile_changes: list[LockfileChange] = []
    for lockfile in _LOCKFILE_PATTERNS:
        for p in _find_files(repo_path, [lockfile], max_depth=2):
            change = _parse_lockfile_diff(repo_path, p, parent_sha)
            if change:
                lockfile_changes.append(change)

    # Benchmark files
    benchmark_files: list[str] = []
    for p in _find_files(repo_path, ["benchmark*.json", "bench*.json", "perf*.json"]):
        benchmark_files.append(p)

    return EvidenceSet(
        test_artifacts=test_artifacts,
        config_files=config_files,
        lockfile_changes=lockfile_changes,
        benchmark_files=benchmark_files,
    )
