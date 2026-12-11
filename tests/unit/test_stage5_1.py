"""Stage 5.1 acceptance tests: project scoping (P1-1/P1-2), mid-run test receipts
(P1-6/P1-3), resolution semantics (P1-5) and hook degradation warnings (P1-4)."""
from __future__ import annotations

from tests._mcp_compat import tool_fn
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(home: Path, db: Path | None = None) -> dict:
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)   # Windows: Path.home() reads USERPROFILE
    env["PYTHONPATH"] = str(REPO_ROOT)
    for k in ("CREDENCE_DB_PATH", "CREDENCE_DB", "CREDENCE_REGISTRY_PATH", "CREDENCE_SESSION_ID",
              "CREDENCE_HOME"):
        env.pop(k, None)
    if db is not None:
        env["CREDENCE_DB_PATH"] = str(db)
    return env


def _cli(args: list[str], cwd: Path, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "credence", *args], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=120)


def _git_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=path, check=True)
    return path


def _commit_all(path: Path) -> None:
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "c"], cwd=path, check=True)


@pytest.fixture
def credence_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    import credence.integrity as integrity
    monkeypatch.setattr(integrity, "_CREDENCE_DIR", home / ".credence" / "projects")
    return home


# ---------------------------------------------------------------------------
# P1-1 / P1-2 — project scoping
# ---------------------------------------------------------------------------

class TestProjectScoping:

    def test_scope_id_matches_project_id_of_repo_root(self, tmp_path):
        from credence._resolve import resolve_scope_id, project_root
        from credence.integrity import get_project_id
        repo = _git_repo(tmp_path / "a")
        sub = repo / "src" / "pkg"
        sub.mkdir(parents=True)
        assert project_root(str(sub)) == str(repo.resolve())
        assert resolve_scope_id(str(sub)) == get_project_id(str(repo))

    def test_same_text_in_two_projects_is_two_records(self, tmp_path):
        from credence.registry import CredenceRegistry
        reg = CredenceRegistry(str(tmp_path / "r.db"))
        a = reg.register("vendor rate limit is 100 req/min", "s1", scope_id="aaaa")
        b = reg.register("vendor rate limit is 100 req/min", "s2", scope_id="bbbb")
        assert a != b
        assert [c["constraint_id"] for c in reg.get_scoped_constraints("aaaa")] == [a]
        assert [c["constraint_id"] for c in reg.get_scoped_constraints("bbbb")] == [b]

    def test_repeat_in_same_project_is_one_record(self, tmp_path):
        from credence.registry import CredenceRegistry
        reg = CredenceRegistry(str(tmp_path / "r.db"))
        ids = {reg.register("vendor rate limit is 100 req/min", f"s{i}", scope_id="aaaa")
               for i in range(5)}
        assert len(ids) == 1
        assert len(reg.get_scoped_constraints("aaaa")) == 1

    def test_observer_hook_records_scope(self, tmp_path):
        from credence.integrity import get_project_id
        from credence.registry import CredenceRegistry
        repo = _git_repo(tmp_path / "a")
        db = tmp_path / "r.db"
        CredenceRegistry(str(db)).close()
        payload = {"session_id": "s1", "cwd": str(repo), "hook_event_name": "UserPromptSubmit",
                   "prompt": "I think the API rate limit is 100 req/min."}
        r = subprocess.run([sys.executable, "-m", "credence.observer"], input=json.dumps(payload),
                           env=_env(tmp_path, db), capture_output=True, text=True, timeout=30)
        assert r.returncode == 0
        rows = sqlite3.connect(db).execute("SELECT scope_id, content FROM constraints").fetchall()
        assert rows and all(s == get_project_id(str(repo)) for s, _ in rows)

    def test_backlog_and_recall_are_scoped_and_hide_legacy(self, tmp_path):
        from credence._resolve import resolve_scope_id
        from credence.registry import CredenceRegistry
        home = tmp_path / "home"
        home.mkdir()
        a = _git_repo(tmp_path / "proj_a")
        b = _git_repo(tmp_path / "proj_b")
        db = tmp_path / "shared.db"
        reg = CredenceRegistry(str(db))
        reg.register("Alpha vendor says rate limit is 100 req/min", "sa",
                     constraint_type="vendor_claim", scope_id=resolve_scope_id(str(a)))
        reg.register("Legacy row from before scoping, timeout 30s", "old")  # scope_id NULL
        reg.close()
        env = _env(home, db)

        for cmd in (["backlog", "--details"], ["recall"]):
            out_b = _cli(cmd, b, env).stdout
            assert "Alpha vendor" not in out_b, cmd
            assert "Legacy row" not in out_b, cmd
            assert "1 legacy unscoped records hidden" in out_b, cmd
            out_a = _cli(cmd, a, env).stdout
            assert "Alpha vendor" in out_a, cmd
            assert "Legacy row" not in out_a, cmd

    def test_backlog_and_recall_redact_registry_text(self, tmp_path):
        from credence._resolve import resolve_scope_id
        from credence.registry import CredenceRegistry
        home = tmp_path / "home"
        home.mkdir()
        a = _git_repo(tmp_path / "proj_a")
        db = tmp_path / "r.db"
        reg = CredenceRegistry(str(db))
        reg.register("I think the key is " + "sk-" + "ABCDEFGHIJKLMNOPQRSTUV and password: hunter2x", "s",
                     constraint_type="vendor_claim", scope_id=resolve_scope_id(str(a)))
        reg.close()
        out = (_cli(["backlog", "--details"], a, _env(home, db)).stdout
               + _cli(["recall"], a, _env(home, db)).stdout)
        assert "[REDACTED]" in out
        assert "sk-" + "ABCDEFGHIJKLMNOPQRSTUV" not in out and "hunter2x" not in out

    def test_mcp_memory_recall_is_scoped(self, tmp_path, monkeypatch, credence_home):
        from credence._resolve import resolve_scope_id
        from credence.registry import CredenceRegistry
        from credence import mcp_server
        a = _git_repo(tmp_path / "proj_a")
        b = _git_repo(tmp_path / "proj_b")
        db = tmp_path / "shared.db"
        reg = CredenceRegistry(str(db))
        reg.register("Alpha vendor says rate limit is 100 req/min", "sa",
                     constraint_type="vendor_claim", scope_id=resolve_scope_id(str(a)))
        monkeypatch.setattr(mcp_server, "_registry", reg)
        recall = tool_fn(mcp_server.credence_memory_recall)
        monkeypatch.chdir(b)
        assert "Alpha vendor" not in recall(project_id="p", new_session_id="n1")["knowledge_block"]
        monkeypatch.chdir(a)
        assert "Alpha vendor" in recall(project_id="p", new_session_id="n2")["knowledge_block"]


# ---------------------------------------------------------------------------
# P1-6 / P1-3 — test receipts
# ---------------------------------------------------------------------------

def _receipts(home: Path, repo: Path) -> list[dict]:
    from credence.integrity import get_project_id
    db = home / ".credence" / "projects" / get_project_id(str(repo)) / "knowledge.db"
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    return [dict(r) for r in con.execute("SELECT * FROM test_receipts ORDER BY created_at")]


class TestTestReceiptApplicability:

    @pytest.fixture
    def repo(self, tmp_path):
        repo = _git_repo(tmp_path / "proj")
        (repo / "app.py").write_text("x = 1\n")
        _commit_all(repo)
        return repo

    def test_unchanged_source_is_current(self, tmp_path, repo):
        home = tmp_path / "home"
        home.mkdir()
        r = _cli(["test", "--", sys.executable, "-c", "print('3 passed in 0.01s')"], repo, _env(home))
        assert "Modified during execution: no" in r.stdout
        rec = _receipts(home, repo)
        assert [x["status"] for x in rec] == ["CURRENT"]
        assert rec[0]["modified_during"] == 0

    def test_modified_during_run_is_inapplicable(self, tmp_path, repo):
        home = tmp_path / "home"
        home.mkdir()
        code = "open('app.py','a').write('#\\n'); print('3 passed in 0.01s')"
        r = _cli(["test", "--", sys.executable, "-c", code], repo, _env(home))
        assert "Modified during execution: YES" in r.stdout
        assert "INAPPLICABLE" in r.stdout
        rec = _receipts(home, repo)
        assert rec[0]["status"] == "INAPPLICABLE" and rec[0]["modified_during"] == 1

        recall = _cli(["recall"], repo, _env(home)).stdout
        assert "Current test evidence" not in recall
        assert "Inapplicable test runs (1)" in recall
        backlog = _cli(["backlog", "--details"], repo, _env(home)).stdout
        assert "Stale evidence:             1" in backlog
        assert "source changed during the run" in backlog

    def test_inapplicable_run_does_not_supersede_current(self, tmp_path, repo):
        home = tmp_path / "home"
        home.mkdir()
        _cli(["test", "--", sys.executable, "-c", "print('3 passed in 0.01s')"], repo, _env(home))
        code = "open('app.py','a').write('#\\n'); print('3 passed in 0.01s')"
        _cli(["test", "--", sys.executable, "-c", code], repo, _env(home))
        statuses = [x["status"] for x in _receipts(home, repo)]
        # first receipt is now stale (source changed), never "superseded" by a run
        # that did not test the current source
        assert "SUPERSEDED" not in statuses
        assert statuses[1] == "INAPPLICABLE"

    def test_unparsed_output_is_not_current_evidence(self, tmp_path, repo):
        home = tmp_path / "home"
        home.mkdir()
        r = _cli(["test", "--", sys.executable, "-c", "print('ok')"], repo, _env(home))
        assert "could not parse" in r.stdout
        rec = _receipts(home, repo)
        assert rec[0]["status"] == "INAPPLICABLE" and rec[0]["parse_success"] == 0
        recall = _cli(["recall"], repo, _env(home)).stdout
        assert "Current test evidence" not in recall


# ---------------------------------------------------------------------------
# P1-5 — resolution semantics
# ---------------------------------------------------------------------------

class TestResolutionSemantics:

    @pytest.fixture
    def setup(self, tmp_path):
        from credence._resolve import resolve_scope_id
        from credence.registry import CredenceRegistry
        home = tmp_path / "home"
        home.mkdir()
        repo = _git_repo(tmp_path / "proj")
        db = tmp_path / "r.db"
        reg = CredenceRegistry(str(db))
        cid = reg.register("Vendor says rate limit is 100 req/min", "s1",
                           constraint_type="vendor_claim", scope_id=resolve_scope_id(str(repo)))
        reg.close()
        return home, repo, db, cid

    def _row(self, db, cid):
        con = sqlite3.connect(db)
        con.row_factory = sqlite3.Row
        return dict(con.execute("SELECT * FROM constraints WHERE constraint_id=?", (cid,)).fetchone())

    def test_resolve_without_evidence_refuses(self, setup):
        home, repo, db, cid = setup
        r = _cli(["resolve", cid, "--value", "60"], repo, _env(home, db))
        assert r.returncode != 0
        assert "requires --evidence" in r.stdout
        assert self._row(db, cid)["verified"] == 0

    def test_resolve_with_evidence_non_interactive_only_proposes(self, setup):
        # Stage 6: an agent or script running `resolve` supplies its own evidence
        # string; that is recorded as proposed, never as verification.
        home, repo, db, cid = setup
        r = _cli(["resolve", cid, "--evidence", "vendor docs §4.2", "--value", "60"],
                 repo, _env(home, db))
        assert r.returncode == 0, r.stdout + r.stderr
        row = self._row(db, cid)
        assert row["verified"] == 0
        assert row["verified_by"] == "agent_proposed"
        assert row["proposed_value"] == "60" and row["proposed_evidence"] == "vendor docs §4.2"
        assert "credence confirm" in r.stdout
        backlog = _cli(["backlog"], repo, _env(home, db)).stdout
        assert "Agent-proposed evidence:    1" in backlog

    def test_resolve_unknown_id_fails(self, setup):
        home, repo, db, _ = setup
        r = _cli(["resolve", "nope", "--evidence", "x", "--value", "1"], repo, _env(home, db))
        assert r.returncode != 0 and "not found" in r.stdout

    def test_accept_provisional_never_verifies(self, setup, monkeypatch, credence_home):
        home, repo, db, cid = setup
        r = _cli(["accept-provisional", cid, "--reason", "docs unavailable"], repo, _env(home, db))
        assert r.returncode == 0, r.stdout + r.stderr
        row = self._row(db, cid)
        assert row["verified"] == 0
        assert row["validation_status"] == "provisional"

        backlog = _cli(["backlog", "--details"], repo, _env(home, db)).stdout
        assert "Unsupported assumptions:    0" in backlog
        assert "Provisionally accepted (not verified): 1" in backlog
        recall = _cli(["recall"], repo, _env(home, db)).stdout
        assert f"[PROVISIONAL:{cid}]" in recall
        assert f"[UNVERIFIED:{cid}]" not in recall
        assert "NOT verified" in recall

        from credence.registry import CredenceRegistry
        from credence import mcp_server
        monkeypatch.setattr(mcp_server, "_registry", CredenceRegistry(str(db)))
        constraints = tool_fn(mcp_server.credence_constraints)(session_id="s1")
        dump = json.dumps(constraints)
        assert cid in dump
        for item in _iter_dicts(constraints):
            if item.get("constraint_id") == cid:
                assert not item.get("verified")

    def test_reopen_returns_to_unverified(self, setup):
        home, repo, db, cid = setup
        _cli(["accept-provisional", cid, "--reason", "r"], repo, _env(home, db))
        r = _cli(["reopen", cid, "--reason", "new info"], repo, _env(home, db))
        assert r.returncode == 0
        row = self._row(db, cid)
        assert row["verified"] == 0 and row["validation_status"] == "unverified"
        _cli(["resolve", cid, "--evidence", "docs", "--value", "60"], repo, _env(home, db))
        _cli(["reopen", cid, "--reason", "vendor changed terms"], repo, _env(home, db))
        assert self._row(db, cid)["verified"] == 0

    def test_accept_provisional_on_verified_refuses(self, setup):
        home, repo, db, cid = setup
        from credence.registry import CredenceRegistry
        CredenceRegistry(str(db)).verify(cid, "60", evidence="docs", source="user", basis="human_attested")
        r = _cli(["accept-provisional", cid, "--reason", "r"], repo, _env(home, db))
        assert r.returncode != 0 and "already verified" in r.stdout


def _iter_dicts(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _iter_dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_dicts(v)


# ---------------------------------------------------------------------------
# P1-4 — hook degradation is visible
# ---------------------------------------------------------------------------

_FORCE_IMPORT_FAILURE = (
    "import sys; sys.modules['credence.evaluator'] = None; "
    "from credence import {mod}; sys.exit({mod}.main())"
)


class TestHookDegradationWarning:

    def test_pre_hook_warns_when_evaluator_unavailable(self, tmp_path):
        target = tmp_path / "config.yaml"
        payload = {"session_id": "s1", "cwd": str(tmp_path), "hook_event_name": "PreToolUse",
                   "tool_name": "Write",
                   "tool_input": {"file_path": str(target), "content": "timeout: 60\n"}}
        r = subprocess.run([sys.executable, "-c", _FORCE_IMPORT_FAILURE.format(mod="hooks")],
                           input=json.dumps(payload), env=_env(tmp_path), cwd=str(tmp_path),
                           capture_output=True, text=True, timeout=30)
        # Execution failure is reported as exit 1 (not 0), so Claude Code's
        # onFailure policy applies; the degradation message is still shown.
        assert r.returncode == 1
        assert "Credence enforcement inactive" in r.stderr
        assert "requirements were NOT checked" in r.stderr

    def test_post_hook_warns_when_evaluator_unavailable(self, tmp_path):
        target = tmp_path / "config.yaml"
        target.write_text("timeout: 60\n")
        payload = {"session_id": "s1", "cwd": str(tmp_path), "hook_event_name": "PostToolUse",
                   "tool_name": "Write", "tool_input": {"file_path": str(target)}}
        r = subprocess.run([sys.executable, "-c", _FORCE_IMPORT_FAILURE.format(mod="post_hook")],
                           input=json.dumps(payload), env=_env(tmp_path), cwd=str(tmp_path),
                           capture_output=True, text=True, timeout=30)
        assert r.returncode == 0
        assert "Credence post-write verification inactive" in r.stderr

    def test_pre_hook_healthy_path_has_no_warning(self, tmp_path):
        payload = {"session_id": "s1", "cwd": str(tmp_path), "hook_event_name": "PreToolUse",
                   "tool_name": "Write",
                   "tool_input": {"file_path": str(tmp_path / "x.yaml"), "content": "a: 1\n"}}
        r = subprocess.run([sys.executable, "-m", "credence.hooks"], input=json.dumps(payload),
                           env=_env(tmp_path), cwd=str(tmp_path),
                           capture_output=True, text=True, timeout=30)
        assert r.returncode == 0
        assert "inactive" not in r.stderr
