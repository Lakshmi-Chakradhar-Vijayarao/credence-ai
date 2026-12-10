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
    # Modification-time heuristic only: True/False compares the artifact's mtime with the
    # HEAD commit time; None = cannot determine. Never source-bound freshness (see source_binding).
    is_fresh: Optional[bool]
    # "unbound": the artifact carries no record of the source it ran against.
    # Only a commit_sha matching HEAD binds an artifact to the source.
    source_binding: str = "unbound"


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
    # Full lockfile content (not just diffs): absolute_path → [package_strings]
    full_lockfile_packages: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class RepoState:
    repo_path: str
    head_sha: Optional[str]
    parent_sha: Optional[str]
    changed_files: list[ChangedFile]
    has_uncommitted: bool
    single_commit: bool   # no parent available
    # Paths of files with uncommitted changes vs HEAD (staged + unstaged; excludes committed diffs).
    # Used for working-tree freshness: committed changes are not a staleness signal.
    uncommitted_files: set = None  # set[str]; None when git is unavailable

    def __post_init__(self):
        if self.uncommitted_files is None:
            self.uncommitted_files = set()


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


def _uncommitted_file_paths(repo_path: str) -> set:
    """
    Return paths of files with uncommitted changes vs HEAD (staged, unstaged, or untracked).
    Does NOT include changes already committed in the latest commit.
    Used to identify source-file changes that tests have not been run against.
    """
    result: set = set()
    # Staged and unstaged tracked changes
    rc, out = _run(["git", "diff", "HEAD", "--name-only"], repo_path)
    if rc == 0:
        result.update(p.strip() for p in out.splitlines() if p.strip())
    # Untracked files (new source files not yet staged)
    rc, out = _run(["git", "ls-files", "--others", "--exclude-standard"], repo_path)
    if rc == 0:
        result.update(p.strip() for p in out.splitlines() if p.strip())
    return result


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


def _has_working_tree_changes(repo_path: str) -> bool:
    """True when git working tree has staged, unstaged, or untracked changes."""
    rc, out = _run(["git", "status", "--porcelain"], repo_path)
    return rc == 0 and bool(out.strip())


def _get_diff_lines(
    repo_path: str,
    file_path: str,
    parent_sha: Optional[str] = None,
) -> list[str]:
    """Return redacted diff lines for a file.

    For committed changes (parent_sha given) uses the committed diff.
    For staged/unstaged changes falls back to working-tree diffs.
    """
    if parent_sha:
        rc, out = _run(["git", "diff", parent_sha, "HEAD", "--", file_path], repo_path)
        if rc == 0 and out.strip():
            return [_redact(line) for line in out.splitlines()[:100]]
    # Staged changes
    rc, out = _run(["git", "diff", "--cached", "--", file_path], repo_path)
    if rc == 0 and out.strip():
        return [_redact(line) for line in out.splitlines()[:100]]
    # Unstaged changes
    rc, out = _run(["git", "diff", "--", file_path], repo_path)
    return [_redact(line) for line in out.splitlines()[:100]]


def _read_full_lockfile_packages(path: str) -> list[str]:
    """
    Read ALL package entries from a lockfile on disk — not just recent diffs.

    Returns a list of package identifier strings (not normalized).
    Returns [] when the file is missing, unreadable, or in an unsupported format.
    """
    if not os.path.exists(path):
        return []
    filename = os.path.basename(path)
    try:
        if filename.endswith("requirements.txt"):
            pkgs = []
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and not line.startswith("-"):
                        pkgs.append(line)
            return pkgs

        elif filename == "package-lock.json":
            with open(path) as f:
                data = json.load(f)
            # NPM lockfile v2/v3 uses "packages", v1 uses "dependencies"
            packages = data.get("packages", data.get("dependencies", {}))
            return [k.replace("node_modules/", "") for k in packages if k]

        elif filename == "poetry.lock":
            pkgs = []
            in_pkg = False
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line == "[[package]]":
                        in_pkg = True
                    elif in_pkg and line.startswith("name"):
                        m = re.search(r'name\s*=\s*"([^"]+)"', line)
                        if m:
                            pkgs.append(m.group(1))
                            in_pkg = False
            return pkgs

        elif filename == "Pipfile.lock":
            with open(path) as f:
                data = json.load(f)
            default = data.get("default", {})
            develop = data.get("develop", {})
            return list(default.keys()) + list(develop.keys())

    except Exception:
        pass
    return []


def _normalize_pkg(name: str) -> str:
    """
    Normalize a package name for ecosystem-aware comparison.

    Python: lowercase, replace hyphens with underscores, strip version specifiers.
    NPM: lowercase.
    NPM scoped: @scope/pkg → keep as "scope/pkg" (not stripped to "")
    """
    name = name.strip()
    # NPM scoped packages like @scope/pkg: strip leading @ before version-specifier split
    # so @scope/pkg does not reduce to "" when split on @
    if name.startswith("@"):
        name = name[1:]
    # Strip version specifiers: pkg==1.0, pkg>=1.0, pkg[extra], pkg@1.0
    base = re.split(r'[=<>!@\[]', name)[0].strip()
    return base.lower().replace("-", "_")


def _resolve_config_key(
    config_files: list,
    target_key: str,
    target_file: str = "",
) -> tuple[list[tuple[str, str, float]], bool]:
    """
    Find config values matching target_key with structured key resolution.

    Uses word-boundary matching at path segment level:
      - 'timeout'  matches 'timeout', 'server.timeout', 'app.db.timeout'
      - 'timeout'  does NOT match 'timeout_ms', 'request_timeout'
      - 'server.timeout' matches only the exact dotted path

    Returns: (matches, is_ambiguous)
      matches:      [(file_path, key_path, value), ...]
      is_ambiguous: True when multiple matches have differing values
    """
    key_lower = target_key.lower().strip()

    if "." in key_lower:
        # Dotted path: require exact match
        pattern = re.compile(r'^' + re.escape(key_lower) + r'$', re.I)
    else:
        # Single word: must be a complete path segment (not a suffix of an underscore-joined name)
        pattern = re.compile(r'(?:^|\.)' + re.escape(key_lower) + r'$', re.I)

    matches = []
    for cf in config_files:
        if target_file and not (
            cf.path.endswith(target_file)
            or os.path.basename(cf.path) == os.path.basename(target_file)
        ):
            continue
        for key_path, actual_val in cf.numeric_values.items():
            if pattern.search(key_path.lower()):
                matches.append((cf.path, key_path, actual_val))

    if len(matches) <= 1:
        return matches, False

    # Multiple matches: ambiguous when values differ
    vals = [v for _, _, v in matches]
    all_same = all(abs(v - vals[0]) < 0.01 for v in vals)
    return matches, not all_same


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
        # Definitions (each test counted once per category, as pytest's summary does):
        #   failed  = testcases with a <failure> child
        #   errors  = testcases with an <error> child
        #   skipped = testcases with a <skipped> child and no failure/error
        #   passed  = testcases with none of these
        # When per-testcase elements exist they are authoritative. Otherwise the
        # attributes of leaf <testsuite> elements are summed (enclosing suites repeat
        # their children's totals and are ignored), with
        #   passed = tests - failures - errors - skipped.
        passed = failed = errors = skipped = 0
        cases = list(root.iter("testcase"))
        if cases:
            for case in cases:
                has_failure = case.find("failure") is not None
                has_error = case.find("error") is not None
                failed += has_failure
                errors += has_error
                if not (has_failure or has_error):
                    if case.find("skipped") is not None:
                        skipped += 1
                    else:
                        passed += 1
        else:
            # root.iter includes the root itself when it is a <testsuite>
            leaves = [st for st in root.iter("testsuite") if st.find("testsuite") is None]
            for suite in leaves:
                s_failed = int(suite.get("failures", 0))
                s_errors = int(suite.get("errors", 0))
                s_skipped = int(suite.get("skipped", 0))
                s_total = int(suite.get("tests", 0))
                failed += s_failed
                errors += s_errors
                skipped += s_skipped
                passed += max(0, s_total - s_failed - s_errors - s_skipped)

        # Modification-time heuristic relative to the HEAD commit time. This is NOT
        # source-bound freshness: the artifact is reported as source_binding="unbound".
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
            passed=passed, failed=failed, errors=data.get("numRuntimeErrorTestSuites", 0), skipped=skipped,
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

    # Enrich with diff lines for modified files (redacted), using committed diff when possible
    for f in changed:
        if f.status in ("modified", "added") and not f.diff_lines:
            f.diff_lines = _get_diff_lines(repo_path, f.path, parent_sha)

    # Use git status --porcelain for reliable uncommitted-changes detection
    has_uncommitted = _has_working_tree_changes(repo_path)

    uncommitted = _uncommitted_file_paths(repo_path)

    return RepoState(
        repo_path=repo_path,
        head_sha=head_sha,
        parent_sha=parent_sha,
        changed_files=changed,
        has_uncommitted=has_uncommitted,
        single_commit=single_commit,
        uncommitted_files=uncommitted,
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

    # Test artifacts — sort by mtime descending so the most recent is [0]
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
    test_artifacts.sort(
        key=lambda a: os.path.getmtime(a.path) if os.path.exists(a.path) else 0,
        reverse=True,
    )

    # Config files — deduplicate by resolved path before parsing
    seen_config_paths: set[str] = set()
    config_files: list[ConfigFile] = []
    for fmt, patterns in _CONFIG_PATTERNS.items():
        for p in _find_files(repo_path, patterns):
            if p in seen_config_paths:
                continue
            seen_config_paths.add(p)
            if fmt == "yaml":
                cf = _parse_config_yaml(p)
            elif fmt == "toml":
                cf = _parse_config_toml(p)
            else:
                cf = None
            if cf and cf.numeric_values:
                config_files.append(cf)

    # Lockfile changes (diff-based) + full content
    lockfile_changes: list[LockfileChange] = []
    full_lockfile_packages: dict[str, list[str]] = {}
    seen_lockfile_paths: set[str] = set()
    for lockfile in _LOCKFILE_PATTERNS:
        for p in _find_files(repo_path, [lockfile], max_depth=2):
            if p in seen_lockfile_paths:
                continue
            seen_lockfile_paths.add(p)
            change = _parse_lockfile_diff(repo_path, p, parent_sha)
            if change:
                lockfile_changes.append(change)
            # Always read full content — needed for dependency_absent checks
            pkgs = _read_full_lockfile_packages(p)
            if pkgs:
                full_lockfile_packages[p] = pkgs

    # Benchmark files
    benchmark_files: list[str] = []
    for p in _find_files(repo_path, ["benchmark*.json", "bench*.json", "perf*.json"]):
        benchmark_files.append(p)

    return EvidenceSet(
        test_artifacts=test_artifacts,
        config_files=config_files,
        lockfile_changes=lockfile_changes,
        benchmark_files=benchmark_files,
        full_lockfile_packages=full_lockfile_packages,
    )
