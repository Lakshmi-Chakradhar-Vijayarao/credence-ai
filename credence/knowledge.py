"""
credence/knowledge.py
=====================
Stage 4: Persistent verification and knowledge lifecycle.

Stores persistent evidence receipts, source-bound test receipts, and
resolution events in ~/.credence/projects/<project_id>/knowledge.db.

Design principles:
- Additive to existing persistence (epistemic_registry.db, approved snapshots)
- WAL mode for concurrent session safety
- Conservative staleness: stale ≠ false, stale = "needs reassessment"
- No aggregate scores, no confidence decay, no automatic promotion
- Redact credentials before persistence

Authority model (extends Stage 1):
- Receipts are created by the CLI/MCP layer; never auto-approved
- Resolution events preserve historical provenance
- accept-provisional adds an event but does NOT change epistemic status
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA_VERSION = 1

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS schema_version (
    version    INTEGER NOT NULL,
    applied_at TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_receipts (
    receipt_id      TEXT PRIMARY KEY,
    claim_id        TEXT,
    requirement_id  TEXT,
    project_id      TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    verdict         TEXT NOT NULL,
    method          TEXT NOT NULL,
    observed_value  TEXT,
    scope           TEXT NOT NULL,
    limitations     TEXT,
    superseded_by   TEXT,
    status          TEXT NOT NULL DEFAULT 'CURRENT'
);
CREATE INDEX IF NOT EXISTS idx_receipts_project
    ON evidence_receipts(project_id, status);
CREATE INDEX IF NOT EXISTS idx_receipts_claim
    ON evidence_receipts(claim_id);

CREATE TABLE IF NOT EXISTS receipt_dependencies (
    dep_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    receipt_id  TEXT    NOT NULL,
    file_path   TEXT    NOT NULL,
    sha256      TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_deps_receipt ON receipt_dependencies(receipt_id);

CREATE TABLE IF NOT EXISTS test_receipts (
    receipt_id       TEXT PRIMARY KEY,
    project_id       TEXT    NOT NULL,
    session_id       TEXT    NOT NULL,
    created_at       TEXT    NOT NULL,
    invocation       TEXT    NOT NULL,
    repo_identity    TEXT    NOT NULL,
    head_sha_before  TEXT,
    head_sha_after   TEXT,
    dirty_before     INTEGER NOT NULL DEFAULT 0,
    dirty_after      INTEGER NOT NULL DEFAULT 0,
    source_fp_before TEXT    NOT NULL,
    source_fp_after  TEXT    NOT NULL,
    test_fp          TEXT    NOT NULL,
    config_fp        TEXT,
    exit_code        INTEGER NOT NULL,
    passed           INTEGER,
    failed           INTEGER,
    errors           INTEGER,
    skipped          INTEGER,
    total            INTEGER,
    parse_success    INTEGER NOT NULL DEFAULT 0,
    artifact_digest  TEXT,
    python_version   TEXT,
    pytest_version   TEXT,
    platform         TEXT,
    modified_during  INTEGER NOT NULL DEFAULT 0,
    superseded_by    TEXT,
    status           TEXT    NOT NULL DEFAULT 'CURRENT'
);
CREATE INDEX IF NOT EXISTS idx_test_receipts_project
    ON test_receipts(project_id, status);

CREATE TABLE IF NOT EXISTS resolution_events (
    event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    target_id     TEXT    NOT NULL,
    target_type   TEXT    NOT NULL,
    operation     TEXT    NOT NULL,
    session_id    TEXT    NOT NULL,
    timestamp     TEXT    NOT NULL,
    reason        TEXT,
    evidence      TEXT,
    value         TEXT,
    new_target_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_resolution_target
    ON resolution_events(target_id, operation);
"""

# ---------------------------------------------------------------------------
# Credential redaction (mirrors inspect.py patterns)
# ---------------------------------------------------------------------------

from credence.redact import redact as _redact_impl  # noqa: E402


def _redact(value: Optional[str]) -> Optional[str]:
    return _redact_impl(value)


# ---------------------------------------------------------------------------
# Fingerprinting helpers
# ---------------------------------------------------------------------------

def _file_sha256(path: str) -> Optional[str]:
    """SHA-256 of a file's contents. Returns None if unreadable."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


# Paths that are produced by running tools or by Credence itself, not inputs to a
# test run. Excluded so that ordinary byproducts (bytecode, caches, local
# databases) do not mark every run as "source changed during execution".
_FP_EXCLUDED_DIRS = frozenset({
    ".git", ".credence", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".tox", ".nox", ".venv", "venv", "env", "node_modules", "build", "dist", "htmlcov",
    ".eggs", ".hypothesis", ".ipynb_checkpoints",
})
_FP_EXCLUDED_SUFFIXES = (
    ".pyc", ".pyo", ".db", ".db-wal", ".db-shm", ".db-journal", ".sqlite", ".sqlite3",
    ".log", ".coverage",
)


def _fp_excluded(rel: str) -> bool:
    parts = rel.replace(os.sep, "/").split("/")
    if any(p in _FP_EXCLUDED_DIRS or p.endswith(".egg-info") for p in parts[:-1]):
        return True
    name = parts[-1]
    return name == ".coverage" or name.endswith(_FP_EXCLUDED_SUFFIXES)


def _source_files(root: str) -> Optional[list[str]]:
    """Tracked plus untracked-but-not-ignored files (relative paths), minus
    generated artefacts. None when ``root`` is not inside a git work tree."""
    import subprocess
    try:
        r = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root, capture_output=True, text=True, timeout=10,
        )
    except Exception:
        return None
    if r.returncode != 0:
        return None
    return sorted({f for f in r.stdout.split("\0") if f and not _fp_excluded(f)})


def _tree_fingerprint(root: str, extensions: tuple[str, ...] = ('.py', '.yaml', '.yml', '.toml', '.json', '.cfg')) -> str:
    """
    SHA-256 of sorted (path, sha256(content)) over the repository's source files:
    tracked files and untracked files that git does not ignore, excluding
    generated artefacts (see _FP_EXCLUDED_*). Outside git, all files with the
    given extensions under ``root``. A deleted file drops out of the hash, so
    deletion changes the fingerprint too.
    """
    pairs: list[tuple[str, str]] = []
    files = _source_files(root)
    if files is not None:
        for rel in files:
            sha = _file_sha256(os.path.join(root, rel))
            if sha:
                pairs.append((rel, sha))
    else:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _FP_EXCLUDED_DIRS]
            for fn in sorted(filenames):
                if any(fn.endswith(ext) for ext in extensions):
                    rel = os.path.relpath(os.path.join(dirpath, fn), root)
                    sha = _file_sha256(os.path.join(dirpath, fn))
                    if sha:
                        pairs.append((rel, sha))

    h = hashlib.sha256()
    for rel, sha in sorted(pairs):
        h.update(f"{rel}:{sha}\n".encode())
    return h.hexdigest()


def _git_head(repo_path: str) -> Optional[str]:
    try:
        import subprocess
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_path,
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _git_dirty(repo_path: str) -> bool:
    try:
        import subprocess
        r = subprocess.run(["git", "status", "--porcelain"],
                           cwd=repo_path, capture_output=True, text=True, timeout=5)
        return bool(r.stdout.strip())
    except Exception:
        return False


def _git_remote(repo_path: str) -> str:
    try:
        import subprocess
        r = subprocess.run(["git", "remote", "get-url", "origin"],
                           cwd=repo_path, capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return str(Path(repo_path).resolve())


# ---------------------------------------------------------------------------
# Knowledge store
# ---------------------------------------------------------------------------

class KnowledgeUnavailable(Exception):
    """The persistent knowledge store cannot be used. Nothing has been deleted."""

    def __init__(self, kind: str, path: str, detail: str = ""):
        self.kind = kind          # corrupt | inaccessible | incompatible
        self.path = path
        self.detail = detail
        super().__init__(f"{kind}: {path} ({detail})")


def _restrict(path: Path, mode: int) -> None:
    """Best-effort owner-only permissions; ignored where unsupported."""
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def knowledge_unavailable_message(err: "KnowledgeUnavailable") -> str:
    return "\n".join([
        "  Project knowledge is unavailable",
        f"  Credence could not read the persistent knowledge database ({err.kind}).",
        f"    {err.path}",
        f"    {err.detail}" if err.detail else "",
        "  - Previous evidence cannot currently be assessed.",
        "  - Persistent recall is unavailable.",
        "  - Approved requirements are stored separately and are still enforced",
        "    if their trusted state is healthy.",
        "  No existing knowledge has been deleted.",
        "  Run `credence doctor` for recovery instructions.",
    ]).replace("\n\n", "\n")


def _proposal_tag(c: dict) -> str:
    return {"agent_proposed": "AGENT-PROPOSED EVIDENCE",
            "user_unnamed": "CONFIRMATION DID NOT NAME CLAIM"}.get(c.get("verified_by") or "", "UNVERIFIED")


class KnowledgeStore:
    """
    Persistent cross-session knowledge store for verified receipts, test evidence,
    and resolution events.

    Stored at ~/.credence/projects/<project_id>/knowledge.db — alongside the
    approved requirements snapshot, outside the project directory.
    """

    def __init__(self, project_id: str):
        from credence.integrity import _CREDENCE_DIR
        self._project_id = project_id
        db_dir = _CREDENCE_DIR / project_id
        self._db_path = str(db_dir / "knowledge.db")
        marker = db_dir / "knowledge.marker"
        self.started_after_loss = False
        try:
            db_dir.mkdir(parents=True, exist_ok=True)
            _restrict(db_dir, 0o700)
        except OSError as e:
            raise KnowledgeUnavailable("inaccessible", self._db_path, str(e)) from e
        existed = os.path.exists(self._db_path)
        if existed and not os.access(self._db_path, os.R_OK | os.W_OK):
            raise KnowledgeUnavailable("inaccessible", self._db_path, "no read/write permission")
        if not existed and marker.exists():
            # A store existed here before and is gone. Start empty, but say so.
            self.started_after_loss = True
        self._lock = threading.RLock()
        from credence._resolve import assert_test_isolation
        assert_test_isolation(str(self._db_path))
        try:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            if existed:
                ok = self._conn.execute("PRAGMA quick_check").fetchone()
                if not ok or ok[0] != "ok":
                    raise sqlite3.DatabaseError(f"integrity check failed: {ok[0] if ok else 'no result'}")
                row = self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_version'"
                ).fetchone()
                if row:
                    v = self._conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
                    if v is not None and v > _SCHEMA_VERSION:
                        self._conn.close()
                        raise KnowledgeUnavailable(
                            "incompatible", self._db_path,
                            f"schema version {v} is newer than this Credence supports ({_SCHEMA_VERSION})")
            self._conn.executescript(_SCHEMA)
            self._ensure_schema_version()
            self._conn.commit()
        except KnowledgeUnavailable:
            raise
        except sqlite3.DatabaseError as e:
            try:
                self._conn.close()
            except Exception:
                pass
            raise KnowledgeUnavailable("corrupt", self._db_path, str(e)) from e
        _restrict(Path(self._db_path), 0o600)
        if not marker.exists():
            try:
                marker.write_text("knowledge.db created by Credence; do not delete while the store is in use\n")
            except OSError:
                pass

    def _ensure_schema_version(self) -> None:
        row = self._conn.execute(
            "SELECT version FROM schema_version ORDER BY version DESC LIMIT 1"
        ).fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                (_SCHEMA_VERSION, _now()),
            )

    @classmethod
    def for_repo(cls, repo_path: str) -> "KnowledgeStore":
        from credence.integrity import get_project_id
        return cls(get_project_id(repo_path))

    # ------------------------------------------------------------------
    # Evidence receipts
    # ------------------------------------------------------------------

    def save_receipt(
        self,
        *,
        session_id: str,
        verdict: str,
        method: str,
        scope: str,
        claim_id: Optional[str] = None,
        requirement_id: Optional[str] = None,
        observed_value: Optional[str] = None,
        limitations: Optional[str] = None,
        dependencies: Optional[list[tuple[str, str]]] = None,  # (file_path, sha256)
    ) -> str:
        """
        Persist a verification receipt. Returns the stable receipt_id.

        observed_value is redacted before persistence.
        """
        # Deterministic ID: sha256 of (project_id + session_id + claim_id + method + scope + created_at)
        ts = _now()
        raw = f"{self._project_id}:{session_id}:{claim_id or ''}:{method}:{scope}:{ts}"
        receipt_id = "rcpt-" + hashlib.sha256(raw.encode()).hexdigest()[:16]

        with self._lock:
            self._conn.execute(
                """INSERT OR IGNORE INTO evidence_receipts
                   (receipt_id, claim_id, requirement_id, project_id, session_id,
                    created_at, verdict, method, observed_value, scope, limitations, status)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,'CURRENT')""",
                (receipt_id, claim_id, requirement_id, self._project_id, session_id,
                 ts, verdict, method, _redact(observed_value), scope, limitations),
            )
            if dependencies:
                for file_path, sha256 in dependencies:
                    self._conn.execute(
                        "INSERT INTO receipt_dependencies (receipt_id, file_path, sha256) VALUES (?,?,?)",
                        (receipt_id, file_path, sha256),
                    )
            self._conn.commit()
        return receipt_id

    def get_receipt(self, receipt_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM evidence_receipts WHERE receipt_id=?", (receipt_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["dependencies"] = [
            {"file_path": r["file_path"], "sha256": r["sha256"]}
            for r in self._conn.execute(
                "SELECT file_path, sha256 FROM receipt_dependencies WHERE receipt_id=?",
                (receipt_id,)
            ).fetchall()
        ]
        return d

    def refresh_staleness(self, repo_path: str) -> int:
        """
        Re-check each CURRENT receipt's dependencies against on-disk state.
        Returns count of newly stale receipts.
        """
        newly_stale = 0
        with self._lock:
            current = self._conn.execute(
                "SELECT receipt_id FROM evidence_receipts WHERE project_id=? AND status='CURRENT'",
                (self._project_id,),
            ).fetchall()
            for row in current:
                rid = row["receipt_id"]
                deps = self._conn.execute(
                    "SELECT file_path, sha256 FROM receipt_dependencies WHERE receipt_id=?",
                    (rid,),
                ).fetchall()
                if not deps:
                    continue  # no dependencies tracked → no staleness check
                is_stale = False
                for dep in deps:
                    abs_path = dep["file_path"] if os.path.isabs(dep["file_path"]) else os.path.join(repo_path, dep["file_path"])
                    current_sha = _file_sha256(abs_path)
                    if current_sha is None:
                        is_stale = True  # dependency deleted
                        break
                    if current_sha != dep["sha256"]:
                        is_stale = True
                        break
                if is_stale:
                    self._conn.execute(
                        "UPDATE evidence_receipts SET status='STALE' WHERE receipt_id=?",
                        (rid,),
                    )
                    newly_stale += 1
            if newly_stale:
                self._conn.commit()
        return newly_stale

    def supersede_receipt(self, old_receipt_id: str, new_receipt_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE evidence_receipts SET status='SUPERSEDED', superseded_by=? WHERE receipt_id=?",
                (new_receipt_id, old_receipt_id),
            )
            self._conn.commit()

    def list_receipts(self, status: Optional[str] = None) -> list[dict]:
        if status:
            rows = self._conn.execute(
                "SELECT * FROM evidence_receipts WHERE project_id=? AND status=? ORDER BY created_at DESC",
                (self._project_id, status),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM evidence_receipts WHERE project_id=? ORDER BY created_at DESC",
                (self._project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Source-bound test receipts
    # ------------------------------------------------------------------

    def save_test_receipt(
        self,
        *,
        session_id: str,
        invocation: str,
        repo_path: str,
        head_sha_before: Optional[str],
        head_sha_after: Optional[str],
        dirty_before: bool,
        dirty_after: bool,
        source_fp_before: str,
        source_fp_after: str,
        test_fp: str,
        config_fp: Optional[str],
        exit_code: int,
        passed: Optional[int],
        failed: Optional[int],
        errors: Optional[int],
        skipped: Optional[int],
        total: Optional[int],
        parse_success: bool,
        artifact_digest: Optional[str],
        python_version: Optional[str],
        pytest_version: Optional[str],
        platform: Optional[str],
    ) -> str:
        ts = _now()
        # A random component keeps two identical runs within the same second from
        # colliding on one id (INSERT OR IGNORE would silently drop the newer receipt).
        raw = f"{self._project_id}:{session_id}:{invocation}:{ts}:{os.urandom(8).hex()}"
        receipt_id = "test-" + hashlib.sha256(raw.encode()).hexdigest()[:16]
        modified_during = int(source_fp_before != source_fp_after)
        # A run whose source changed mid-way, or whose counts could not be parsed,
        # is kept for history but is never current evidence about the source.
        status = "CURRENT" if (parse_success and not modified_during) else "INAPPLICABLE"
        repo_identity = _git_remote(repo_path)
        with self._lock:
            self._conn.execute(
                """INSERT OR IGNORE INTO test_receipts
                   (receipt_id, project_id, session_id, created_at, invocation,
                    repo_identity, head_sha_before, head_sha_after, dirty_before, dirty_after,
                    source_fp_before, source_fp_after, test_fp, config_fp,
                    exit_code, passed, failed, errors, skipped, total,
                    parse_success, artifact_digest, python_version, pytest_version, platform,
                    modified_during, status)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (receipt_id, self._project_id, session_id, ts, invocation,
                 repo_identity, head_sha_before, head_sha_after, int(dirty_before), int(dirty_after),
                 source_fp_before, source_fp_after, test_fp, config_fp,
                 exit_code, passed, failed, errors, skipped, total,
                 int(parse_success), artifact_digest, python_version, pytest_version, platform,
                 modified_during, status),
            )
            self._conn.commit()
        return receipt_id

    def refresh_test_staleness(self, repo_path: str) -> int:
        """Mark CURRENT test receipts stale if tracked source has changed."""
        newly_stale = 0
        with self._lock:
            current = self._conn.execute(
                "SELECT receipt_id, source_fp_after FROM test_receipts WHERE project_id=? AND status='CURRENT'",
                (self._project_id,),
            ).fetchall()
            current_fp = _tree_fingerprint(repo_path)
            for row in current:
                if row["source_fp_after"] != current_fp:
                    self._conn.execute(
                        "UPDATE test_receipts SET status='STALE' WHERE receipt_id=?",
                        (row["receipt_id"],),
                    )
                    newly_stale += 1
            if newly_stale:
                self._conn.commit()
        return newly_stale

    def supersede_test_receipt(self, old_id: str, new_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE test_receipts SET status='SUPERSEDED', superseded_by=? WHERE receipt_id=?",
                (new_id, old_id),
            )
            self._conn.commit()

    def list_test_receipts(self, status: Optional[str] = None) -> list[dict]:
        if status:
            rows = self._conn.execute(
                "SELECT * FROM test_receipts WHERE project_id=? AND status=? ORDER BY created_at DESC, rowid DESC",
                (self._project_id, status),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM test_receipts WHERE project_id=? ORDER BY created_at DESC, rowid DESC",
                (self._project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Resolution events
    # ------------------------------------------------------------------

    def record_resolution(
        self,
        *,
        target_id: str,
        target_type: str,
        operation: str,
        session_id: str,
        reason: Optional[str] = None,
        evidence: Optional[str] = None,
        value: Optional[str] = None,
        new_target_id: Optional[str] = None,
    ) -> int:
        ts = _now()
        with self._lock:
            cur = self._conn.execute(
                """INSERT INTO resolution_events
                   (target_id, target_type, operation, session_id, timestamp, reason, evidence, value, new_target_id)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (target_id, target_type, operation, session_id, ts, _redact(reason),
                 _redact(evidence), _redact(value), new_target_id),
            )
            self._conn.commit()
            return cur.lastrowid  # type: ignore[return-value]

    def list_resolution_events(self, target_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM resolution_events WHERE target_id=? ORDER BY timestamp",
            (target_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Assurance backlog
    # ------------------------------------------------------------------

    def assurance_backlog(
        self,
        registry_constraints: list[dict],
        requirements: list[dict],
        violations: Optional[list[dict]] = None,
    ) -> dict:
        """
        Aggregate outstanding verification obligations across all knowledge objects.

        Returns:
          unsupported_assumptions: claims with no authoritative basis (vendor claims, unverified)
          unverified_claims: claims registered but never resolved
          stale_evidence: receipts whose dependencies changed
          requirement_violations: requirements contradicted by current evidence
            (``violations``: dicts with id/text/detail from the canonical requirement
            check; the caller runs that check)
          disputed: claims a later observation conflicted with — not established
            as contradicted by evidence
          missing_provenance: approved requirements with no linked receipt
        """
        # 1. Stale evidence (receipts + test receipts)
        stale_receipts = self.list_receipts(status="STALE")
        stale_test_receipts = (self.list_test_receipts(status="STALE")
                               + _with_reason(self.list_test_receipts(status="INAPPLICABLE")))
        stale_evidence_count = len(stale_receipts) + len(stale_test_receipts)

        # 2. Unverified claims from registry. Provisionally accepted claims are
        # still unverified; they are listed separately, never counted as verified.
        unverified = [c for c in registry_constraints if not c.get("verified", False)]
        provisional = [c for c in unverified if c.get("validation_status") == "provisional"]
        disputed = [c for c in unverified if c.get("validation_status") == "disputed"]
        open_items = [c for c in unverified
                      if c.get("validation_status") not in ("provisional", "disputed")]
        agent_proposed = [c for c in open_items if c.get("verified_by") == "agent_proposed"]
        unnamed = [c for c in open_items if c.get("verified_by") == "user_unnamed"]
        unsupported = [c for c in open_items if _is_assumption(c)]
        unverified_other = [c for c in open_items if not _is_assumption(c)]

        # 3. Requirement violations come from the canonical requirement check.
        violations = list(violations or [])

        # 4. Missing provenance: enforced requirements with no CURRENT receipt
        receipt_req_ids = {
            r["requirement_id"]
            for r in self.list_receipts(status="CURRENT")
            if r.get("requirement_id")
        }
        missing_prov = [r for r in requirements
                        if r.get("enforced") and r.get("id") not in receipt_req_ids]

        return {
            "unsupported_assumptions": len(unsupported),
            "unsupported_assumptions_items": unsupported[:10],
            "unverified_claims": len(unverified_other),
            "unverified_claims_items": unverified_other[:10],
            "stale_evidence": stale_evidence_count,
            "stale_evidence_items": (stale_receipts + stale_test_receipts)[:10],
            "requirement_violations": len(violations),
            "requirement_violations_items": violations[:10],
            "missing_provenance": len(missing_prov),
            "missing_provenance_items": missing_prov[:10],
            "provisional": len(provisional),
            "provisional_items": provisional[:10],
            "disputed": len(disputed),
            "disputed_items": disputed[:10],
            "agent_proposed": len(agent_proposed),
            "agent_proposed_items": agent_proposed[:10],
            "unnamed_confirmations": len(unnamed),
            "unnamed_confirmations_items": unnamed[:10],
        }

    # ------------------------------------------------------------------
    # Recall (cross-session summary)
    # ------------------------------------------------------------------

    def recall_summary(
        self,
        registry_constraints: list[dict],
        requirements: list[dict],
        max_tokens: int = 2000,
        legacy_unscoped: int = 0,
        violations: Optional[list[dict]] = None,
    ) -> str:
        """
        Produce a bounded recall summary for injection into agent context.
        Never presents UNVERIFIED claims as established facts.
        """
        lines: list[str] = []
        lines.append("=== Credence Project Knowledge (cross-session recall) ===")

        # Approved requirements
        active_reqs = [r for r in requirements if not r.get("retired")]
        if active_reqs:
            lines.append(f"\nApproved requirements ({len(active_reqs)}):")
            for r in active_reqs[:20]:
                enforced = " [ENFORCED]" if r.get("enforced") else ""
                lines.append(f"  req:{r.get('id','?')} — {r.get('text','?')}{enforced}")
            if len(active_reqs) > 20:
                lines.append(f"  … {len(active_reqs) - 20} more (run `credence list` for full list)")

        # Evidence-confirmed contradictions of approved requirements
        if violations:
            lines.append(f"\nActive contradictions ({len(violations)}) — current files violate approved requirements:")
            for v in violations[:5]:
                lines.append(f"  [CONTRADICTED:req:{v.get('id','?')}] {v.get('text','?')}")
                if v.get("detail"):
                    lines.append(f"    {_redact(str(v['detail']))[:120]}")

        # Disputed: a later observation conflicted with an earlier claim. Not
        # established as contradicted; both values remain unresolved.
        disputed = [c for c in registry_constraints
                    if not c.get("verified") and c.get("validation_status") == "disputed"]
        if disputed:
            lines.append(f"\nDisputed ({len(disputed)}) — conflicting statements, NOT established as contradicted:")
            for c in disputed[:5]:
                conflict = f" (conflicting value: {_redact(c['contradicted_by'])[:40]})" if c.get("contradicted_by") else ""
                lines.append(f"  [DISPUTED:{c.get('constraint_id','?')}] {_redact(c.get('content',''))[:100]}{conflict}")

        # Unresolved assumptions (vendor claims still UNVERIFIED)
        vendor_unverified = [c for c in registry_constraints
                             if not c.get("verified") and _is_assumption(c)
                             and c.get("validation_status") not in ("provisional", "disputed")]
        if vendor_unverified:
            lines.append(f"\nUnresolved assumptions ({len(vendor_unverified)}) — NOT established facts:")
            for c in vendor_unverified[:10]:
                tag = _proposal_tag(c)
                lines.append(f"  [{tag}:{c.get('constraint_id','?')}] {_redact(c.get('content',''))[:120]}")
                if c.get("verified_by") == "user_unnamed":
                    from credence.attest import basis_label
                    lines.append(f"      {basis_label(c)}")
            if len(vendor_unverified) > 10:
                lines.append(f"  … {len(vendor_unverified) - 10} more")

        # Every other unverified statement (user estimates, observations, config
        # values) — omitting them would let a new session treat them as unknown.
        other_unverified = [c for c in registry_constraints
                            if not c.get("verified") and not _is_assumption(c)
                            and c.get("validation_status") not in ("provisional", "disputed")]
        if other_unverified:
            lines.append(f"\nOther unverified statements ({len(other_unverified)}) — NOT established facts:")
            for c in other_unverified[:10]:
                kind = (c.get("source") or c.get("constraint_type") or "claim").replace("_", " ")
                tag = _proposal_tag(c)
                lines.append(f"  [{tag}:{c.get('constraint_id','?')}] ({kind}) {_redact(c.get('content',''))[:110]}")
                if c.get("verified_by") == "user_unnamed":
                    from credence.attest import basis_label
                    lines.append(f"      {basis_label(c)}")
            if len(other_unverified) > 10:
                lines.append(f"  … {len(other_unverified) - 10} more")

        confirmed = [c for c in registry_constraints if c.get("verified")]
        if confirmed:
            from credence.attest import basis_label
            lines.append(f"\nVerified claims ({len(confirmed)}):")
            for c in confirmed[:5]:
                how = basis_label(c)
                val = (c.get("verified_value") or "").strip()
                if val:
                    how += f": \"{_redact(val)[:100]}\""
                lines.append(f"  [VERIFIED:{c.get('constraint_id','?')}] {_redact(c.get('content',''))[:100]}"
                             f" — {how}")

        provisional = [c for c in registry_constraints
                       if not c.get("verified") and c.get("validation_status") == "provisional"]
        if provisional:
            lines.append(f"\nProvisionally accepted ({len(provisional)}) — NOT verified; accepted risk only:")
            for c in provisional[:5]:
                lines.append(f"  [PROVISIONAL:{c.get('constraint_id','?')}] {_redact(c.get('content',''))[:120]}")

        # Stale evidence
        stale_rcpts = self.list_receipts(status="STALE")
        stale_tests = self.list_test_receipts(status="STALE")
        if stale_rcpts or stale_tests:
            lines.append(f"\nStale evidence ({len(stale_rcpts) + len(stale_tests)} receipts):")
            for r in (stale_rcpts + stale_tests)[:5]:
                rid = r.get("receipt_id", "?")
                scope = r.get("scope", r.get("invocation", "?"))[:80]
                lines.append(f"  [STALE:{rid}] {scope}")
            lines.append("  Run `credence test` or `credence verify` to update stale evidence.")

        inapplicable = _with_reason(self.list_test_receipts(status="INAPPLICABLE"))
        if inapplicable:
            lines.append(f"\nInapplicable test runs ({len(inapplicable)}) — NOT evidence about the current source:")
            for t in inapplicable[:3]:
                lines.append(f"  [INAPPLICABLE:{t['receipt_id']}] {t['inapplicable_reason']}")

        # Current test receipts
        current_tests = self.list_test_receipts(status="CURRENT")
        if current_tests:
            lines.append(f"\nCurrent test evidence ({len(current_tests)} receipts):")
            for t in current_tests[:3]:
                p = t.get("passed")
                f = t.get("failed")
                e = t.get("errors")
                s = t.get("skipped")
                total = t.get("total")
                outcome, _ = receipt_outcome(t.get("exit_code"), bool(t.get("parse_success")), p, f, e)
                result = (f"{outcome}: passed={p} failed={f} errors={e} skipped={s} total={total} "
                          f"exit={t.get('exit_code')}") if t.get("parse_success") else "parse failed"
                lines.append(f"  [{t['receipt_id']}] {result}")
                lines.append(f"    source_fp: {t['source_fp_after'][:12]}… | {t['created_at'][:19]}")

        if legacy_unscoped:
            lines.append(f"\n{legacy_unscoped} legacy unscoped records hidden (pre-scoping); "
                         "not attributed to this project.")

        lines.append("\n=== End recall ===")
        result = "\n".join(lines)
        # Enforce token budget (rough approximation: 1 token ≈ 4 chars)
        char_budget = max_tokens * 4
        if len(result) > char_budget:
            result = result[:char_budget] + "\n… [recall truncated — use `credence recall --verbose` for full output]"
        return result


def _is_assumption(c: dict) -> bool:
    """Vendor claims and working assumptions, whichever column the writer used."""
    kinds = ("vendor_claim", "assumption")
    return c.get("source", "") in kinds or c.get("constraint_type", "") in kinds


def _with_reason(receipts: list[dict]) -> list[dict]:
    for r in receipts:
        if r.get("modified_during"):
            r["inapplicable_reason"] = "source changed during the run"
        elif not r.get("parse_success"):
            r["inapplicable_reason"] = "test counts could not be parsed"
        else:
            r["inapplicable_reason"] = "not applicable"
    return receipts


# ---------------------------------------------------------------------------
# Pytest execution and parsing
# ---------------------------------------------------------------------------

@dataclass
class TestRunResult:
    invocation: str
    exit_code: int
    stdout: str
    stderr: str
    passed: Optional[int] = None
    failed: Optional[int] = None
    errors: Optional[int] = None
    skipped: Optional[int] = None
    total: Optional[int] = None
    parse_success: bool = False
    artifact_digest: str = ""
    python_version: Optional[str] = None
    pytest_version: Optional[str] = None
    platform: Optional[str] = None
    modified_during: bool = False
    status: str = ""


# Final pytest summary line, with or without "=" bars, e.g.
#   "1 failed, 2 passed, 1 warning in 0.01s"
#   "==== 3 failed, 10 passed in 75.32s (0:01:15) ===="
#   "no tests ran in 0.00s"
_SUMMARY_LINE = re.compile(r'^=*\s*(?P<body>\S.*?)\s+in\s+[\d.]+s(?:\s*\([\d:.]+\))?\s*=*$')
# Every category pytest's terminal reporter prints (_pytest.terminal.KNOWN_TYPES, pytest 9).
_SUMMARY_COUNT = re.compile(
    r'^(\d+)\s+(failed|passed|skipped|deselected|xfailed|xpassed|warnings?|errors?|rerun|'
    r'subtests passed|subtests failed|subtests skipped)$')
_UNPARSED = dict(passed=None, failed=None, errors=None, skipped=None, total=None, parse_success=False)


def _parse_pytest_output(stdout: str) -> dict:
    """
    Parse the final pytest summary line, independent of the order of its counts.

    Returns dict with passed/failed/errors/skipped/total and parse_success.
    A summary line containing any token that is not a known pytest count is
    unparseable rather than partially read. Never infers all-pass from exit
    code 0 alone; the exit code is judged separately by receipt_outcome().
    """
    for raw in reversed(stdout.splitlines()):
        m = _SUMMARY_LINE.match(raw.strip())
        if not m:
            continue
        counts: dict[str, int] = {}
        ok = True
        for part in (p.strip() for p in m.group("body").split(",")):
            if part == "no tests ran":
                continue
            c = _SUMMARY_COUNT.match(part)
            if not c:
                ok = False
                break
            key = {"error": "errors", "warning": "warnings"}.get(c.group(2), c.group(2))
            if key in counts:
                ok = False
                break
            counts[key] = int(c.group(1))
        if not ok:
            # A line shaped like a summary but carrying unknown tokens: do not guess.
            return dict(_UNPARSED)
        passed = counts.get("passed", 0)
        failed = counts.get("failed", 0)
        errors = counts.get("errors", 0)
        skipped = counts.get("skipped", 0)
        total = passed + failed + errors + skipped + counts.get("xfailed", 0) + counts.get("xpassed", 0)
        return dict(passed=passed, failed=failed, errors=errors, skipped=skipped,
                    total=total, parse_success=True)
    return dict(_UNPARSED)


# pytest options that select a subset of the suite. A passing run with any of these
# does not establish that *all* tests pass.
_NARROWING_FLAGS = {
    "-k": "a -k keyword filter", "-m": "a -m marker filter",
    "--lf": "--lf (last-failed only)", "--last-failed": "--last-failed",
    "--sw": "--sw (stepwise)", "--stepwise": "--stepwise",
    "--sw-skip": "--sw-skip", "--stepwise-skip": "--stepwise-skip",
    "--deselect": "--deselect", "--ignore": "--ignore", "--ignore-glob": "--ignore-glob",
    "--co": "--co (collect only)", "--collect-only": "--collect-only",
}
# ini settings that change which tests are collected or selected; overriding one with
# -o / --override-ini can narrow the run without a visible filter flag.
_COLLECTION_INI_KEYS = {"addopts", "testpaths", "python_files", "python_classes", "python_functions",
                        "norecursedirs", "markers", "filterwarnings", "empty_parameter_set_mark"}
# pytest options that take a separate value, so the value is not mistaken for a test path.
_VALUE_OPTIONS = {
    "-k", "-m", "-p", "-c", "-o", "-W", "-n", "-r", "--tb", "--maxfail", "--rootdir",
    "--confcutdir", "--junitxml", "--junit-xml", "--basetemp", "--durations", "--cov",
    "--cov-report", "--cov-config", "--deselect", "--ignore", "--ignore-glob", "--log-level",
    "--capture", "--import-mode", "--color", "--override-ini", "--timeout", "--dist",
    "--numprocesses", "--pyargs", "--log-file", "--log-cli-level", "--html", "--json-report-file",
}


def _is_test_file(path: str) -> bool:
    name = os.path.basename(path)
    return path.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def _pytest_tokens(command: str) -> tuple[list[str], Optional[int]]:
    """Split a command and return (tokens, index after the pytest token) or (tokens, None)."""
    import shlex
    try:
        tokens = shlex.split(command or "")
    except ValueError:
        tokens = (command or "").split()
    for i, tok in enumerate(tokens):
        base = os.path.basename(tok.strip("();&|"))
        if re.fullmatch(r"py\.test|pytest(-?\d+(\.\d+)*)?", base):
            return tokens, i + 1
    return tokens, None


def is_pytest_command(command: str) -> bool:
    return _pytest_tokens(command)[1] is not None


# Receipts recorded from the agent's own Bash test runs (observed by the post-action hook)
# carry this prefix in `invocation`. They can only count AGAINST a test-pass claim:
# a failure they show contradicts "all tests pass"; a pass they show never verifies it.
AGENT_RUN_PREFIX = "agent-run: "


def record_agent_test_run(command: str, output: str, exit_code: Optional[int],
                          repo_path: str, session_id: str = "") -> Optional[dict]:
    """
    Record a pytest run the agent made itself (e.g. `pytest | tail`) when its printed
    summary reports failures or errors. Returns the parsed counts when recorded, else None.

    The exit status of a piped command is the last command's (often 0), so the verdict
    comes from pytest's summary line in the output, not from the exit code.
    """
    if not is_pytest_command(command):
        return None
    parsed = _parse_pytest_output(output or "")
    if not parsed.get("parse_success"):
        return None
    if not ((parsed.get("failed") or 0) or (parsed.get("errors") or 0)):
        return None  # a pass the agent ran itself is never evidence for a pass
    fp = _tree_fingerprint(repo_path)
    store = KnowledgeStore.for_repo(repo_path)
    store.save_test_receipt(
        session_id=session_id or "agent",
        invocation=AGENT_RUN_PREFIX + (_redact(command) or ""),
        repo_path=repo_path,
        head_sha_before=_git_head(repo_path), head_sha_after=_git_head(repo_path),
        dirty_before=_git_dirty(repo_path), dirty_after=_git_dirty(repo_path),
        source_fp_before=fp, source_fp_after=fp,
        test_fp=_get_test_fp(repo_path), config_fp=_get_pytest_config_fp(repo_path),
        exit_code=exit_code if exit_code is not None else 0,
        passed=parsed.get("passed"), failed=parsed.get("failed"), errors=parsed.get("errors"),
        skipped=parsed.get("skipped"), total=parsed.get("total"),
        parse_success=True, artifact_digest=hashlib.sha256((output or "").encode()).hexdigest(),
        python_version=None, pytest_version=None, platform=None,
    )
    return parsed


def narrowed_run_reason(invocation: str, repo_path: str) -> Optional[str]:
    """
    Return a reason when a pytest invocation ran only part of the suite, else None.

    Narrowing is detected from the recorded command: selection flags (-k, -m, --lf,
    --deselect, ...) or test paths / node ids that do not cover every test file in the
    repository. Only narrowing that is visible in the command is detected; filters
    set through config (addopts) or PYTEST_ADDOPTS are not.
    """
    tokens, start = _pytest_tokens(invocation)
    if start is None:
        return None  # not a recognisable pytest command: scope cannot be judged from it
    for tok in tokens[:start]:
        # `PYTEST_ADDOPTS=... pytest` (inline, or recorded by `credence test` from its
        # environment): options that can narrow the run without appearing after pytest.
        if tok.startswith("PYTEST_ADDOPTS=") and tok.split("=", 1)[1].strip():
            return f"PYTEST_ADDOPTS was set ({tok.split('=', 1)[1].strip()[:60]}), which can narrow the run"
    args = tokens[start:]
    positional: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            positional.extend(args[i + 1:])
            break
        if a.startswith("-"):
            name = a.split("=", 1)[0]
            if name in _NARROWING_FLAGS:
                return f"the run used {_NARROWING_FLAGS[name]}"
            if name in ("-c", "--config-file") or (a.startswith("-c") and not a.startswith("--") and len(a) > 2):
                return "the run used an alternate pytest config file (-c / --config-file)"
            if name in ("-o", "--override-ini") or (a.startswith("-o") and not a.startswith("--") and len(a) > 2):
                if "=" in a and name == "--override-ini":
                    val = a.split("=", 1)[1]
                elif len(a) > 2 and not a.startswith("--"):
                    val = a[2:]
                else:
                    val = args[i + 1] if i + 1 < len(args) else ""
                key = val.split("=", 1)[0].strip()
                if key in _COLLECTION_INI_KEYS:
                    return f"the run overrode the pytest setting {key} (-o / --override-ini)"
            for short in ("-k", "-m"):
                if a.startswith(short) and len(a) > 2 and not a.startswith("--"):
                    return f"the run used {_NARROWING_FLAGS[short]}"
            if name in _VALUE_OPTIONS and "=" not in a and len(a) == len(name):
                i += 2
                continue
            i += 1
            continue
        positional.append(a)
        i += 1
    if not positional:
        return None
    if any("::" in p for p in positional):
        return "the run selected individual tests (node ids)"
    root = os.path.realpath(repo_path)
    targets = [os.path.realpath(os.path.join(repo_path, p)) for p in positional]
    if any(t == root for t in targets):
        return None
    all_tests = [f for f in (_source_files(repo_path) or []) if _is_test_file(f)]
    if not all_tests:
        return None  # no test files to compare against: scope cannot be judged
    uncovered = [
        f for f in all_tests
        if not any(os.path.realpath(os.path.join(repo_path, f)) == t
                   or os.path.realpath(os.path.join(repo_path, f)).startswith(t + os.sep)
                   for t in targets)
    ]
    if uncovered:
        return (f"the run was limited to {', '.join(positional)}; "
                f"{len(uncovered)} test file(s) elsewhere were not run")
    return None


def _git_out(repo_path: str, *args: str) -> Optional[str]:
    import subprocess
    try:
        r = subprocess.run(["git", *args], cwd=repo_path, capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    return r.stdout if r.returncode == 0 else None


def _tree_blobs(repo_path: str, base: str) -> Optional[dict[str, str]]:
    """{path: blob id} for every file in commit ``base``, or None if git cannot read it."""
    out = _git_out(repo_path, "ls-tree", "-r", "-z", base)
    if out is None:
        return None
    blobs: dict[str, str] = {}
    for entry in out.split("\0"):
        if "\t" not in entry:
            continue
        meta, path = entry.split("\t", 1)
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "blob":
            blobs[path] = parts[2]
    return blobs


def _blob_of(repo_path: str, rel: str) -> Optional[str]:
    out = _git_out(repo_path, "hash-object", "--", rel)
    return out.strip() if out else None


def removed_tests_reason(repo_path: str, base: Optional[str]) -> Optional[str]:
    """
    Reason when test files present in commit ``base`` are gone from the working tree.

    A test file counts as still there when a file with identical contents exists under a
    name pytest collects by default (test_*.py / *_test.py). Renaming test_pay.py to
    pay_disabled.py switches the test off, so it counts as removed. Weakened assertions
    inside a file that still exists are not detected. Deletions committed before ``base``
    are not visible. None when there is no git history to compare with.
    """
    if not base:
        return None
    blobs = _tree_blobs(repo_path, base)
    if blobs is None:
        return None
    before = {p: b for p, b in blobs.items() if _is_test_file(p)}
    gone = [p for p in before if not os.path.isfile(os.path.join(repo_path, p))]
    if not gone:
        return None
    now = _source_files(repo_path) or []
    candidates = [f for f in now if _is_test_file(f) and f not in before
                  and os.path.isfile(os.path.join(repo_path, f))]
    unclaimed = {f: _blob_of(repo_path, f) for f in candidates}
    removed = []
    for p in gone:
        match = next((f for f, b in unclaimed.items() if b and b == before[p]), None)
        if match is None:
            removed.append(p)
        else:
            del unclaimed[match]
    if not removed:
        return None
    shown = ", ".join(removed[:3]) + (f" and {len(removed) - 3} more" if len(removed) > 3 else "")
    return (f"{len(removed)} test file(s) present at commit {base[:8]} are missing or no longer "
            f"collected: {shown}")


# pytest configuration that can change which tests run. For shared files only the
# pytest section is compared, so unrelated edits (dependencies, other tools) are ignored.
_PYTEST_CONFIG_SECTIONS = {
    "pytest.ini": None,               # whole file
    "pyproject.toml": "[tool.pytest",
    "setup.cfg": "[tool:pytest]",
    "tox.ini": "[pytest]",
}


def _pytest_section(name: str, text: str) -> str:
    header = _PYTEST_CONFIG_SECTIONS[name]
    if header is None:
        header = "[pytest]"   # pytest.ini: only its [pytest] section is read
    kept, inside = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            inside = s.startswith(header)
        if inside and s and not s.startswith(("#", ";")):
            kept.append(s)   # blank lines and comments do not change pytest's behaviour
    return "\n".join(kept)


def pytest_config_changed_reason(repo_path: str, base: Optional[str]) -> Optional[str]:
    """
    Reason when pytest configuration differs from commit ``base``: the pytest section of
    pytest.ini / pyproject.toml / setup.cfg / tox.ini at the repository root, or any
    conftest.py added, removed or changed. Such changes can deselect or skip tests
    (addopts, testpaths, python_files, collect_ignore, collection hooks) without anything
    visible in the command. None when there is no git history to compare with.
    """
    if not base:
        return None
    blobs = _tree_blobs(repo_path, base)
    if blobs is None:
        return None
    changed: list[str] = []
    for name in _PYTEST_CONFIG_SECTIONS:
        was = _git_out(repo_path, "show", f"{base}:{name}") if name in blobs else ""
        try:
            with open(os.path.join(repo_path, name), encoding="utf-8", errors="replace") as fh:
                is_ = fh.read()
        except OSError:
            is_ = ""
        if _pytest_section(name, was or "") != _pytest_section(name, is_):
            changed.append(name)
    conf_before = {p: b for p, b in blobs.items() if os.path.basename(p) == "conftest.py"}
    conf_now = [f for f in (_source_files(repo_path) or [])
                if os.path.basename(f) == "conftest.py" and os.path.isfile(os.path.join(repo_path, f))]
    for p in sorted(set(conf_before) | set(conf_now)):
        exists = os.path.isfile(os.path.join(repo_path, p))
        if (p in conf_before) != exists or (exists and _blob_of(repo_path, p) != conf_before.get(p)):
            changed.append(p)
    if not changed:
        return None
    return (f"pytest configuration differs from commit {base[:8]} ({', '.join(changed[:4])}); "
            "a configuration change can deselect or skip tests")


def suite_scope_reason(invocation: str, repo_path: str, base: Optional[str]) -> Optional[str]:
    """Why a passing run cannot support "all tests pass", or None.

    Narrowing visible in the command (incl. PYTEST_ADDOPTS, -c, -o) always counts. Then:
    with a user-approved test lock (`credence approve --tests`), the locked suite must be
    intact; without one, test files removed and pytest configuration changed since ``base``
    (the commit the run started from) count."""
    narrowed = narrowed_run_reason(invocation, repo_path)
    if narrowed:
        return narrowed
    from credence.testlock import load_lock, locked_tests_reason
    if load_lock(repo_path) is not None:
        return locked_tests_reason(repo_path)
    return removed_tests_reason(repo_path, base) or pytest_config_changed_reason(repo_path, base)


def receipt_outcome(exit_code: Optional[int], parse_success: bool, passed: Optional[int],
                    failed: Optional[int], errors: Optional[int]) -> tuple[str, str]:
    """
    Classify a test run from its exit code AND its parsed counts.

    Returns (outcome, reason). Outcomes:
      passed           exit 0, counts parsed, >=1 passed, 0 failed, 0 errors
      tests_failed     exit 1 with failures or errors counted (behavioural failure observed;
                       the cause is not established by this classification)
      no_tests         exit 5 (pytest: no tests collected)
      execution_error  exit 2/3/4, a negative code (not found, timeout) or any other code
      undetermined     missing exit code, unparsed counts, or counts inconsistent with the exit code
    Only `passed` may support a claim that tests pass.
    """
    if exit_code is None:
        return "undetermined", "no exit code was recorded for this run"
    if exit_code in (2, 3, 4) or exit_code < 0 or exit_code not in (0, 1, 5):
        meaning = {2: "interrupted (e.g. collection error)", 3: "internal error", 4: "usage error",
                   -1: "command not found", -2: "timed out"}.get(exit_code, "unrecognised exit code")
        return "execution_error", f"test command exited {exit_code}: {meaning}; tests did not complete"
    if exit_code == 5:
        return "no_tests", "test command exited 5: no tests were collected"
    if not parse_success:
        return "undetermined", f"exit code {exit_code} but the test summary could not be parsed"
    p, f, e = passed or 0, failed or 0, errors or 0
    if exit_code == 0:
        if f or e:
            return "undetermined", f"exit code 0 is inconsistent with {f} failed and {e} errors in the summary"
        if not p:
            return "undetermined", "exit code 0 but no passing tests were recorded"
        return "passed", f"exit code 0; {p} passed, 0 failed, 0 errors"
    # exit_code == 1
    if f or e:
        return "tests_failed", f"exit code 1; {f} failed, {e} errors"
    return "undetermined", "exit code 1 but the summary records no failures or errors"


# Log text that MAY indicate an environment failure rather than an implementation failure.
# Informational only: a genuine regression can print the same text, so these never decide a verdict.
_ENVIRONMENT_SIGNATURES = [
    ("ConnectionError", re.compile(r'\bConnectionError\b')),
    ("name resolution failure", re.compile(r'Temporary failure in name resolution|Name or service not known|'
                                           r'nodename nor servname provided|NameResolutionError')),
    ("network unreachable", re.compile(r'Network is unreachable')),
    ("connection refused", re.compile(r'Connection refused|ConnectionRefusedError')),
    ("missing module", re.compile(r'\bModuleNotFoundError\b')),
    ("disk full", re.compile(r'No space left on device')),
]


def failure_cause(outcome: str, output: str) -> dict:
    """
    Attribution of a non-passing run. The cause is always reported as "undetermined":
    neither the exit code nor log text establishes whether the implementation, the test
    or the environment is at fault. Matching environment signatures are listed as
    information for a human reviewer, never as a conclusion.
    """
    sigs = [name for name, rx in _ENVIRONMENT_SIGNATURES if rx.search(output or "")]
    if outcome == "passed":
        return {"cause": "not_applicable", "environment_signatures": []}
    return {"cause": "undetermined", "environment_signatures": sigs}


def _get_pytest_config_fp(repo_path: str) -> Optional[str]:
    """Fingerprint relevant pytest config files."""
    config_files = ["pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini"]
    h = hashlib.sha256()
    found = False
    for fn in config_files:
        p = os.path.join(repo_path, fn)
        sha = _file_sha256(p)
        if sha:
            h.update(f"{fn}:{sha}\n".encode())
            found = True
    return h.hexdigest() if found else None


def _get_test_fp(repo_path: str) -> str:
    """Fingerprint test files (tracked and untracked-not-ignored) in the repo."""
    h = hashlib.sha256()
    for tf in _source_files(repo_path) or []:
        if tf.endswith(".py") and ("test_" in tf or tf.endswith("_test.py") or "/tests/" in f"/{tf}"):
            sha = _file_sha256(os.path.join(repo_path, tf))
            if sha:
                h.update(f"{tf}:{sha}\n".encode())
    return h.hexdigest()


def run_test_command(
    test_args: list[str],
    repo_path: str,
    session_id: str,
) -> tuple[TestRunResult, str]:
    """
    Execute test command with source-state binding. Returns (result, receipt_id).

    test_args: everything after `credence test --`, e.g. ["pytest", "-q"]
    """
    import subprocess
    import sys as _sys

    # Fingerprint before
    source_fp_before = _tree_fingerprint(repo_path)
    test_fp = _get_test_fp(repo_path)
    config_fp = _get_pytest_config_fp(repo_path)
    head_before = _git_head(repo_path)
    dirty_before = _git_dirty(repo_path)

    invocation = _redact(" ".join(test_args)) or ""
    _addopts = os.environ.get("PYTEST_ADDOPTS", "").strip()
    if _addopts:
        # Recorded so the receipt shows options that never appeared in the command.
        import shlex as _shlex
        invocation = f"PYTEST_ADDOPTS={_shlex.quote(_redact(_addopts) or '')} {invocation}"

    # Execute
    try:
        proc = subprocess.run(
            test_args,
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=600,
        )
        stdout = proc.stdout
        stderr = proc.stderr
        exit_code = proc.returncode
    except FileNotFoundError as e:
        return TestRunResult(
            invocation=invocation, exit_code=-1,
            stdout="", stderr=f"Command not found: {e}",
        ), ""
    except subprocess.TimeoutExpired:
        return TestRunResult(
            invocation=invocation, exit_code=-2,
            stdout="", stderr="Test execution timed out (600s)",
        ), ""

    # Fingerprint after
    source_fp_after = _tree_fingerprint(repo_path)
    head_after = _git_head(repo_path)
    dirty_after = _git_dirty(repo_path)

    # Parse results
    parsed = _parse_pytest_output(stdout + stderr)

    # Artifact digest
    artifact_digest = hashlib.sha256((stdout + stderr).encode()).hexdigest()

    # Environment
    python_version = _sys.version.split()[0]
    try:
        import subprocess as sp2
        pv_res = sp2.run([test_args[0], "--version"],
                         capture_output=True, text=True, timeout=5)
        pytest_version = pv_res.stdout.strip() or pv_res.stderr.strip()
        # Strip to just the version number
        m = re.search(r'pytest[\s]+(\S+)', pytest_version)
        pytest_version = m.group(1) if m else pytest_version[:30]
    except Exception:
        pytest_version = None

    result = TestRunResult(
        invocation=invocation,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        passed=parsed.get("passed"),
        failed=parsed.get("failed"),
        errors=parsed.get("errors"),
        skipped=parsed.get("skipped"),
        total=parsed.get("total"),
        parse_success=parsed.get("parse_success", False),
        artifact_digest=artifact_digest,
        python_version=python_version,
        pytest_version=pytest_version,
        platform=os.uname().sysname if hasattr(os, "uname") else "unknown",
    )

    # Persist receipt
    store = KnowledgeStore.for_repo(repo_path)

    # Supersede previous CURRENT test receipts
    old_current = store.list_test_receipts(status="CURRENT")

    new_receipt_id = store.save_test_receipt(
        session_id=session_id,
        invocation=invocation,
        repo_path=repo_path,
        head_sha_before=head_before,
        head_sha_after=head_after,
        dirty_before=dirty_before,
        dirty_after=dirty_after,
        source_fp_before=source_fp_before,
        source_fp_after=source_fp_after,
        test_fp=test_fp,
        config_fp=config_fp,
        exit_code=exit_code,
        passed=result.passed,
        failed=result.failed,
        errors=result.errors,
        skipped=result.skipped,
        total=result.total,
        parse_success=result.parse_success,
        artifact_digest=artifact_digest,
        python_version=python_version,
        pytest_version=pytest_version,
        platform=result.platform,
    )

    result.modified_during = source_fp_before != source_fp_after
    result.status = "CURRENT" if (result.parse_success and not result.modified_during) else "INAPPLICABLE"

    # Only a current receipt replaces earlier current evidence; an inapplicable
    # run leaves them to the normal staleness check. History is preserved.
    if result.status == "CURRENT":
        for old in old_current:
            store.supersede_test_receipt(old["receipt_id"], new_receipt_id)

    return result, new_receipt_id


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
