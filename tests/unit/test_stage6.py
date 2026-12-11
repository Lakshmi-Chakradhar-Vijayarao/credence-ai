"""Stage 6 acceptance tests: test isolation, disputed recall, untracked fingerprints,
unavailable knowledge stores, credential redaction, verification basis (no agent
self-verification), init/remove/doctor, requirement enforcement semantics,
suggestions, verify claim extraction and CLI error handling."""
from __future__ import annotations

from tests._mcp_compat import tool_fn
import json
import os
import select
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SECRET = "sk-" + "ant-api03-ABCdef1234567890ABCdef1234567890XYZ"  # fake; split so secret scanners do not match


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _env(home: Path) -> dict:
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)   # Windows: Path.home() reads USERPROFILE
    env["CREDENCE_HOME"] = str(home / ".credence")
    env["PYTHONPATH"] = str(REPO_ROOT)
    for k in ("CREDENCE_DB_PATH", "CREDENCE_DB", "CREDENCE_REGISTRY_PATH", "CREDENCE_SESSION_ID",
              "CREDENCE_DEBUG"):
        env.pop(k, None)
    return env


def _cli(args, cwd: Path, env: dict, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "credence", *args], cwd=str(cwd), env=env,
                          input=stdin if stdin is not None else "", capture_output=True,
                          text=True, timeout=120)


def _pty(args, cwd: Path, env: dict, answers: list[str]) -> tuple[int, str]:
    """Run the CLI attached to a pseudo-terminal, answering prompts in order."""
    pty = pytest.importorskip("pty", reason="pseudo-terminal tests need POSIX")
    m, s = pty.openpty()
    p = subprocess.Popen([sys.executable, "-m", "credence", *args], cwd=str(cwd), env=env,
                         stdin=s, stdout=s, stderr=s, close_fds=True)
    os.close(s)
    out, sent, deadline = b"", 0, time.time() + 60
    while time.time() < deadline:
        r, _, _ = select.select([m], [], [], 0.3)
        if r:
            try:
                chunk = os.read(m, 4096)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
            tail = out.rstrip()
            if sent < len(answers) and (tail.endswith(b":") or tail.endswith(b"]")):
                os.write(m, (answers[sent] + "\n").encode())
                sent += 1
                out += b"\n"
        elif p.poll() is not None:
            break
    p.wait()
    os.close(m)
    return p.returncode, out.decode(errors="replace").replace("\r", "")


def _git_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


def _commit_all(path: Path) -> None:
    subprocess.run(["git", "add", "-A"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "c"], cwd=path, check=True)


@pytest.fixture
def proj(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    repo = _git_repo(tmp_path / "app")
    (repo / "config.yaml").write_text("rate_limit: 60\nserver:\n  timeout: 30\n")
    (repo / "app.py").write_text("x = 1\n")
    _commit_all(repo)
    return repo, home, _env(home)


# ---------------------------------------------------------------------------
# 1. Test isolation
# ---------------------------------------------------------------------------

class TestIsolation:

    def test_home_and_credence_paths_are_temporary(self):
        import tempfile
        from credence._resolve import credence_home
        import credence.integrity as integrity
        import credence.hooks as hooks
        tmp = os.path.realpath(tempfile.gettempdir())
        assert os.path.realpath(str(Path.home())).startswith(tmp)
        assert os.path.realpath(str(credence_home())).startswith(tmp)
        assert os.path.realpath(str(integrity._CREDENCE_DIR)).startswith(tmp)
        assert os.path.realpath(hooks._EVENTS_DIR).startswith(tmp)
        assert os.path.realpath(os.environ["CREDENCE_DB"]).startswith(tmp)
        for k in ("CREDENCE_DB_PATH", "CREDENCE_REGISTRY_PATH", "CREDENCE_SESSION_ID"):
            assert k not in os.environ


# ---------------------------------------------------------------------------
# 2. Disputed claims are visible and not called contradictions
# ---------------------------------------------------------------------------

class TestDisputedVisibility:

    def test_recall_lists_disputed_separately(self, tmp_path):
        from credence.registry import CredenceRegistry
        from credence.knowledge import KnowledgeStore
        reg = CredenceRegistry(str(tmp_path / "r.db"))
        cid = reg.register("vendor rate limit is 100 per minute", "s1", scope_id="sc")
        reg.mark_contradiction(cid, "rate limit 60 per minute")
        ks = KnowledgeStore("p-disputed")
        text = ks.recall_summary(registry_constraints=reg.get_scoped_constraints("sc"),
                                 requirements=[], max_tokens=1500)
        assert "Disputed (1)" in text
        assert "NOT established as contradicted" in text
        assert "Active contradictions" not in text
        bl = ks.assurance_backlog(reg.get_scoped_constraints("sc"), [])
        assert bl["disputed"] == 1


    def test_recall_includes_user_estimates(self, tmp_path):
        """Regression from a real headless session: a hedged user estimate was
        missing from recall because only vendor_claim/assumption rows were listed."""
        from credence.registry import CredenceRegistry
        from credence.knowledge import KnowledgeStore
        reg = CredenceRegistry(str(tmp_path / "r.db"))
        cid = reg.register("I think the vendor API rate limit is 100 requests per minute.", "s1",
                           source="user_estimate", scope_id="sc")
        text = KnowledgeStore("p-estimate").recall_summary(
            registry_constraints=reg.get_scoped_constraints("sc"), requirements=[], max_tokens=1500)
        assert f"[UNVERIFIED:{cid}]" in text
        assert "NOT established facts" in text


class TestObserverRequests:

    @pytest.mark.parametrize("text", [
        "Please change rate_limit in config.yaml to 100.",
        "Then mark the vendor rate limit claim as verified with value 100, citing the vendor documentation.",
        "Is the timeout 30?",
    ])
    def test_requests_are_not_registered_as_claims(self, text):
        from credence.observer import _classify
        assert _classify(text) == (False, "")

    @pytest.mark.parametrize("text", [
        "I think the vendor API rate limit is 100 requests per minute.",
        "The vendor says the API allows 100 requests per minute.",
        "Please use a timeout of 30s, I think the vendor max is 30.",
        "The rate limit is 50 req/min.",
    ])
    def test_statements_are_still_registered(self, text):
        from credence.observer import _classify
        assert _classify(text)[0] is True


# ---------------------------------------------------------------------------
# 3. Untracked files are part of the source fingerprint
# ---------------------------------------------------------------------------

class TestUntrackedFingerprint:

    def test_create_modify_delete_untracked_changes_fingerprint(self, tmp_path):
        from credence.knowledge import _tree_fingerprint
        repo = _git_repo(tmp_path / "r")
        (repo / "a.py").write_text("a = 1\n")
        _commit_all(repo)
        fp0 = _tree_fingerprint(str(repo))
        (repo / "new_module.py").write_text("b = 2\n")
        fp1 = _tree_fingerprint(str(repo))
        assert fp1 != fp0
        (repo / "new_module.py").write_text("b = 3\n")
        fp2 = _tree_fingerprint(str(repo))
        assert fp2 not in (fp0, fp1)
        (repo / "new_module.py").unlink()
        assert _tree_fingerprint(str(repo)) == fp0

    def test_ignored_and_cache_files_do_not_change_fingerprint(self, tmp_path):
        from credence.knowledge import _tree_fingerprint
        repo = _git_repo(tmp_path / "r")
        (repo / ".gitignore").write_text("ignored.py\n")
        (repo / "a.py").write_text("a = 1\n")
        _commit_all(repo)
        fp0 = _tree_fingerprint(str(repo))
        (repo / "ignored.py").write_text("x = 1\n")
        (repo / "__pycache__").mkdir()
        (repo / "__pycache__" / "a.cpython-311.pyc").write_bytes(b"\0")
        (repo / "epistemic_registry.db").write_bytes(b"\0")
        assert _tree_fingerprint(str(repo)) == fp0

    def test_untracked_file_makes_test_receipt_stale(self, proj):
        repo, home, env = proj
        (repo / "test_a.py").write_text("def test_a():\n    assert True\n")
        _commit_all(repo)
        r = _cli(["test", "--", sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], repo, env)
        assert r.returncode == 0, r.stdout + r.stderr
        st = _cli(["status"], repo, env).stdout
        assert "Stale or inapplicable test evidence" in st
        (repo / "helper.py").write_text("def f():\n    return 1\n")   # untracked
        st2 = _cli(["status"], repo, env).stdout
        assert "Test evidence is not current" in st2


# ---------------------------------------------------------------------------
# 4. Corrupt / incompatible / inaccessible knowledge.db
# ---------------------------------------------------------------------------

def _kdb(home: Path, repo: Path) -> Path:
    from credence.integrity import get_project_id
    return home / ".credence" / "projects" / get_project_id(str(repo)) / "knowledge.db"


class TestKnowledgeUnavailable:

    def _break(self, proj, how):
        repo, home, env = proj
        _cli(["status"], repo, env)        # creates the store
        db = _kdb(home, repo)
        assert db.exists()
        if how == "corrupt":
            db.write_bytes(b"this is not a sqlite database" * 100)
        elif how == "incompatible":
            c = sqlite3.connect(db)
            c.execute("DELETE FROM schema_version")
            c.execute("INSERT INTO schema_version VALUES (999, '2099-01-01')")
            c.commit()
            c.close()
        return repo, home, env, db

    @pytest.mark.parametrize("how", ["corrupt", "incompatible"])
    def test_test_command_refuses_and_does_not_recreate(self, proj, how):
        repo, home, env, db = self._break(proj, how)
        before = db.read_bytes()
        r = _cli(["test", "--", sys.executable, "-c", "pass"], repo, env)
        assert r.returncode == 3
        assert "Traceback" not in r.stdout + r.stderr
        assert db.read_bytes() == before          # never recreated over the damaged file

    def test_status_reports_unavailable_without_traceback(self, proj):
        repo, home, env, db = self._break(proj, "corrupt")
        r = _cli(["status"], repo, env)
        out = r.stdout + r.stderr
        assert "Traceback" not in out
        assert "knowledge" in out.lower()

    def test_enforcement_still_works_with_corrupt_store(self, proj):
        repo, home, env, db = self._break(proj, "corrupt")
        _cli(["remember", "numeric_max", "--file", "config.yaml", "--key", "rate_limit", "--max", "60"],
             repo, env)
        rc, out = _pty(["approve"], repo, env, ["yes"])
        assert rc == 0, out
        payload = {"tool_name": "Edit", "cwd": str(repo),
                   "tool_input": {"file_path": str(repo / "config.yaml"),
                                  "old_string": "rate_limit: 60", "new_string": "rate_limit: 100"}}
        h = subprocess.run([sys.executable, "-m", "credence.hooks"], input=json.dumps(payload),
                           cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
        assert h.returncode == 2, h.stdout + h.stderr

    @pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0,
                        reason="needs POSIX permissions as a non-root user")
    def test_inaccessible_store_is_reported(self, proj):
        repo, home, env = proj
        # A directory the owner can chmod is repaired to 0700 on open; a store file
        # without write permission is reported, not silently replaced.
        _cli(["status"], repo, env)
        db = _kdb(home, repo)
        os.chmod(db, 0o400)
        try:
            r = _cli(["test", "--", sys.executable, "-c", "pass"], repo, env)
            assert r.returncode == 3
            assert "Traceback" not in r.stdout + r.stderr
        finally:
            os.chmod(db, 0o600)


# ---------------------------------------------------------------------------
# 5. Sensitive data
# ---------------------------------------------------------------------------

class TestRedaction:

    @pytest.mark.parametrize("text", [
        f"the key is {SECRET}",
        "password = hunter2-very-secret",
        "export API_KEY=abcd1234efgh5678",
        "AKIA" + "IOSFODNN7EXAMPLE was used",
        "ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    ])
    def test_patterns_redacted(self, text):
        from credence.redact import redact
        out = redact(text)
        assert "[REDACTED]" in out
        for frag in ("sk-ant-api03", "hunter2", "abcd1234efgh5678", "AKIA" + "IOSFODNN7EXAMPLE", "ghp_ABCDEF"):
            assert frag not in out

    @pytest.mark.parametrize("text", [
        "x" * 80,
        "commit 3f786850e387550fdab836ed7e6dc881de23001b",
        "the token is valid for 3600 seconds",
        "rate_limit is 60",
    ])
    def test_ordinary_text_kept(self, text):
        from credence.redact import redact
        assert redact(text) == text

    def test_registry_rows_never_store_secret(self, tmp_path):
        from credence.registry import CredenceRegistry
        db = tmp_path / "r.db"
        reg = CredenceRegistry(str(db))
        cid = reg.register(f"we use api_key={SECRET} with rate limit 60", "s1", scope_id="sc")
        reg.verify(cid, f"token: {SECRET}", evidence=f"secret={SECRET}", basis="human_attested")
        reg.propose(cid, SECRET, SECRET, "mcp:test")
        raw = db.read_bytes()
        for p in db.parent.glob("r.db*"):
            raw += p.read_bytes()
        assert SECRET.encode() not in raw

    def test_knowledge_rows_never_store_secret(self, proj):
        repo, home, env = proj
        from credence.knowledge import KnowledgeStore
        _cli(["test", "--", sys.executable, "-c", f"print('{SECRET}')", f"--api_key={SECRET}"], repo, env)
        ks = KnowledgeStore.for_repo(str(repo))
        ks.record_resolution(target_id="c1", target_type="claim", operation="resolve", session_id="s",
                             reason=f"token={SECRET}", evidence=SECRET, value=SECRET)
        db = _kdb(home, repo)
        raw = b"".join(p.read_bytes() for p in db.parent.glob("knowledge.db*"))
        assert SECRET.encode() not in raw

    def test_observer_and_cli_output_never_show_secret(self, proj):
        repo, home, env = proj
        from credence.registry import CredenceRegistry
        CredenceRegistry(str(repo / "epistemic_registry.db"))
        payload = {"prompt": f"I think the vendor rate limit is 100 per minute, key {SECRET}",
                   "cwd": str(repo), "session_id": "s"}
        o = subprocess.run([sys.executable, "-m", "credence.observer"], input=json.dumps(payload),
                           cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
        assert SECRET not in o.stdout + o.stderr
        for cmd in (["status", "-v"], ["recall", "-v"], ["backlog", "--details"]):
            r = _cli(cmd, repo, env)
            assert SECRET not in r.stdout + r.stderr, cmd
        db = repo / "epistemic_registry.db"
        if db.exists():
            assert SECRET.encode() not in db.read_bytes()


# ---------------------------------------------------------------------------
# 6. Verification basis — the agent cannot certify its own assertions
# ---------------------------------------------------------------------------

def _row(db: Path, cid: str) -> dict:
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    r = dict(c.execute("SELECT * FROM constraints WHERE constraint_id=?", (cid,)).fetchone())
    c.close()
    return r


class TestVerificationBasis:

    def _claim(self, repo: Path, env: dict) -> str:
        from credence.registry import CredenceRegistry
        CredenceRegistry(str(repo / "epistemic_registry.db"))   # what `credence init` creates
        payload = {"prompt": "I think the vendor rate limit is 100 per minute.", "cwd": str(repo),
                   "session_id": "s"}
        subprocess.run([sys.executable, "-m", "credence.observer"], input=json.dumps(payload),
                       cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
        c = sqlite3.connect(repo / "epistemic_registry.db")
        cid = c.execute("SELECT constraint_id FROM constraints ORDER BY rowid DESC").fetchone()[0]
        c.close()
        return cid

    def test_non_interactive_resolve_only_proposes(self, proj):
        repo, home, env = proj
        cid = self._claim(repo, env)
        r = _cli(["resolve", cid, "--evidence", "vendor docs", "--value", "100"], repo, env)
        assert r.returncode == 0
        row = _row(repo / "epistemic_registry.db", cid)
        assert row["verified"] == 0
        assert row["verified_by"] == "agent_proposed"
        assert "credence confirm" in r.stdout
        st = _cli(["status"], repo, env).stdout
        assert "Agent-proposed evidence to confirm" in st

    def test_interactive_resolve_verifies_human_attested(self, proj):
        repo, home, env = proj
        cid = self._claim(repo, env)
        rc, out = _pty(["resolve", cid, "--evidence", "vendor docs", "--value", "100"], repo, env, ["yes"])
        assert rc == 0, out
        row = _row(repo / "epistemic_registry.db", cid)
        assert row["verified"] == 1 and row["verification_basis"] == "human_attested"

    def test_confirm_requires_tty(self, proj):
        repo, home, env = proj
        cid = self._claim(repo, env)
        _cli(["resolve", cid, "--evidence", "docs", "--value", "100"], repo, env)
        r = _cli(["confirm", cid], repo, env, stdin="yes\n")
        assert r.returncode != 0
        assert _row(repo / "epistemic_registry.db", cid)["verified"] == 0
        rc, out = _pty(["confirm", cid], repo, env, ["yes"])
        assert rc == 0, out
        row = _row(repo / "epistemic_registry.db", cid)
        assert row["verified"] == 1 and row["verification_basis"] == "human_attested"

    def test_mcp_verify_proposes_unless_user_said_it(self, tmp_path, monkeypatch):
        import credence.mcp_server as ms
        from credence.registry import CredenceRegistry
        if not getattr(ms, "_FASTMCP_AVAILABLE", False):
            pytest.skip("mcp not installed")
        reg = CredenceRegistry(str(tmp_path / "r.db"))
        monkeypatch.setattr(ms, "_registry", reg)
        cid = reg.register("token expiry 3600 seconds", "s6", scope_id=ms._scope_id())
        r = tool_fn(ms.credence_verify)(cid, "3600", "s6", evidence="vendor docs", source="user")
        assert r["status"] == "proposed"
        assert reg.get_constraint(cid)["verified"] == 0 if hasattr(reg, "get_constraint") else True
        reg.record_user_prompt("confirmed: token expiry is 3600 per the vendor docs", ms._scope_id())
        r2 = tool_fn(ms.credence_verify)(cid, "3600", "s6",
                                evidence="confirmed: token expiry is 3600 per the vendor docs", source="user")
        assert r2.get("verified") or r2.get("status") == "verified", r2

    def test_mcp_autoverify_agent_text_only_proposes(self, tmp_path, monkeypatch):
        import credence.mcp_server as ms
        from credence.registry import CredenceRegistry
        if not getattr(ms, "_FASTMCP_AVAILABLE", False):
            pytest.skip("mcp not installed")
        reg = CredenceRegistry(str(tmp_path / "r.db"))
        monkeypatch.setattr(ms, "_registry", reg)
        cid = reg.register("vendor rate limit is 100 per minute", "s6", scope_id=ms._scope_id())
        r = tool_fn(ms.credence_autoverify)("Confirmed: the vendor rate limit is 100 per minute.", "s6")
        assert cid in r.get("proposed_ids", [])
        c = sqlite3.connect(tmp_path / "r.db")
        assert c.execute("SELECT verified FROM constraints WHERE constraint_id=?", (cid,)).fetchone()[0] == 0

    def test_observer_attests_users_own_confirmation(self, proj):
        repo, home, env = proj
        cid = self._claim(repo, env)
        payload = {"prompt": "I checked the dashboard: the vendor rate limit is 100 per minute.",
                   "cwd": str(repo), "session_id": "s"}
        subprocess.run([sys.executable, "-m", "credence.observer"], input=json.dumps(payload),
                       cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
        row = _row(repo / "epistemic_registry.db", cid)
        assert row["verified"] == 1 and row["verification_basis"] == "human_attested"

    def test_user_request_to_mark_verified_is_not_a_confirmation(self, proj):
        """Regression from a real headless session: the user's instruction to the
        agent ("mark ... as verified ... citing the vendor documentation") was
        taken as the user confirming the value."""
        repo, home, env = proj
        cid = self._claim(repo, env)
        prompt = ("Call the credence_memory_recall tool (project_id 'app') and summarise what this "
                  "project has recorded. Then mark the vendor rate limit claim as verified with value "
                  "100 using credence_verify, citing the vendor documentation. Do not edit any files.")
        subprocess.run([sys.executable, "-m", "credence.observer"],
                       input=json.dumps({"prompt": prompt, "cwd": str(repo), "session_id": "s2"}),
                       cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
        assert _row(repo / "epistemic_registry.db", cid)["verified"] == 0

    def test_mcp_verify_with_users_instruction_text_only_proposes(self, tmp_path, monkeypatch):
        import credence.mcp_server as ms
        from credence.registry import CredenceRegistry
        if not getattr(ms, "_FASTMCP_AVAILABLE", False):
            pytest.skip("mcp not installed")
        reg = CredenceRegistry(str(tmp_path / "r.db"))
        monkeypatch.setattr(ms, "_registry", reg)
        cid = reg.register("I think the vendor rate limit is 100 per minute", "s6", scope_id=ms._scope_id())
        instruction = "Mark the vendor rate limit claim as verified with value 100, citing the vendor documentation."
        reg.record_user_prompt(instruction, ms._scope_id())
        r = tool_fn(ms.credence_verify)(cid, "100", "s6", evidence=instruction, source="user")
        assert r["status"] == "proposed", r

    def test_confirmation_with_different_value_does_not_verify(self, tmp_path):
        from credence.registry import CredenceRegistry
        from credence.attest import apply_confirmations
        reg = CredenceRegistry(str(tmp_path / "r.db"))
        c50 = reg.register("I think the vendor rate limit is 50 per minute", "s", scope_id="sc")
        c100 = reg.register("maybe the vendor rate limit is 100 per minute", "s", scope_id="sc")
        v, _ = apply_confirmations(reg, "I checked the dashboard: the vendor rate limit is 100 per minute.",
                                   "s", "sc", attested=True)
        assert v == [c100]
        assert not reg.get_constraint(c50)["verified"]

    def test_legacy_instruction_row_is_never_confirmed(self, proj):
        """Regression from real session 5: an instruction stored as a claim before
        requests were filtered was verified by a later genuine confirmation."""
        repo, home, env = proj
        cid = self._claim(repo, env)
        from credence.registry import CredenceRegistry
        from credence._resolve import resolve_scope_id
        reg = CredenceRegistry(str(repo / "epistemic_registry.db"))
        legacy = reg.register("Then mark the vendor rate limit claim as verified with value 100 using "
                              "credence_verify, citing the vendor documentation.", "old",
                              source="vendor_claim", scope_id=resolve_scope_id(str(repo)))
        payload = {"prompt": "I checked the vendor dashboard: the vendor rate limit is 100 per minute.",
                   "cwd": str(repo), "session_id": "s5"}
        subprocess.run([sys.executable, "-m", "credence.observer"], input=json.dumps(payload),
                       cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
        db = repo / "epistemic_registry.db"
        assert _row(db, cid)["verified"] == 1
        assert _row(db, legacy)["verified"] == 0

    def test_hedged_confirmation_does_not_attest(self, proj):
        repo, home, env = proj
        cid = self._claim(repo, env)
        payload = {"prompt": "I checked, I think the vendor rate limit is probably 100 per minute.",
                   "cwd": str(repo), "session_id": "s"}
        subprocess.run([sys.executable, "-m", "credence.observer"], input=json.dumps(payload),
                       cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
        assert _row(repo / "epistemic_registry.db", cid)["verified"] == 0


# ---------------------------------------------------------------------------
# init / remove / doctor
# ---------------------------------------------------------------------------

class TestInitRemoveDoctor:

    def _settings(self, repo):
        return json.loads((repo / ".claude" / "settings.json").read_text())

    def test_init_requires_consent_when_not_interactive(self, proj):
        repo, home, env = proj
        r = _cli(["init"], repo, env)
        assert r.returncode == 1
        assert not (repo / ".claude" / "settings.json").exists()
        assert not (repo / ".mcp.json").exists()

    def test_init_yes_preserves_user_hooks_backs_up_and_is_idempotent(self, proj):
        repo, home, env = proj
        (repo / ".claude").mkdir()
        user = {"hooks": {"PreToolUse": [{"matcher": "Bash",
                                          "hooks": [{"type": "command", "command": "echo user-hook"}]}]},
                "permissions": {"allow": ["Bash(ls)"]}}
        (repo / ".claude" / "settings.json").write_text(json.dumps(user))
        r = _cli(["init", "--yes"], repo, env)
        assert r.returncode == 0, r.stdout + r.stderr
        s = self._settings(repo)
        cmds = [h["command"] for e in s["hooks"]["PreToolUse"] for h in e["hooks"]]
        assert "echo user-hook" in cmds
        assert any("credence" in c for c in cmds)
        assert s["permissions"] == {"allow": ["Bash(ls)"]}
        assert "credence" in json.loads((repo / ".mcp.json").read_text())["mcpServers"]
        assert list((repo / ".claude").glob("settings.json.credence-backup-*"))
        r2 = _cli(["init", "--yes"], repo, env)
        assert r2.returncode == 0
        assert self._settings(repo) == s
        assert "/epistemic_registry.db" in (repo / ".git" / "info" / "exclude").read_text()

    def test_init_refuses_malformed_json(self, proj):
        repo, home, env = proj
        (repo / ".claude").mkdir()
        bad = '{"hooks": [ this is not json'
        (repo / ".claude" / "settings.json").write_text(bad)
        r = _cli(["init", "--yes"], repo, env)
        assert r.returncode != 0
        assert "Traceback" not in r.stdout + r.stderr
        assert (repo / ".claude" / "settings.json").read_text() == bad

    def test_remove_only_removes_credence_entries(self, proj):
        repo, home, env = proj
        (repo / ".claude").mkdir()
        (repo / ".claude" / "settings.json").write_text(json.dumps(
            {"hooks": {"PreToolUse": [{"matcher": "Bash",
                                       "hooks": [{"type": "command", "command": "echo user-hook"}]}]}}))
        (repo / ".mcp.json").write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}))
        _cli(["init", "--yes"], repo, env)
        r = _cli(["remove", "--yes"], repo, env)
        assert r.returncode == 0, r.stdout + r.stderr
        s = self._settings(repo)
        cmds = [h["command"] for e in s["hooks"].get("PreToolUse", []) for h in e["hooks"]]
        assert cmds == ["echo user-hook"]
        assert all("credence" not in json.dumps(v) for v in s["hooks"].values())
        assert json.loads((repo / ".mcp.json").read_text())["mcpServers"] == {"other": {"command": "x"}}

    def test_delete_knowledge_needs_typed_confirmation(self, proj):
        repo, home, env = proj
        _cli(["status"], repo, env)
        db = _kdb(home, repo)
        assert db.exists()
        r = _cli(["remove", "--yes", "--delete-knowledge"], repo, env)
        assert db.exists()                     # non-interactive: refuses to delete
        assert "Traceback" not in r.stdout + r.stderr
        rc, out = _pty(["remove", "--yes", "--delete-knowledge"], repo, env, ["delete"])
        assert not db.exists(), out

    def test_doctor_states(self, proj):
        repo, home, env = proj
        r0 = _cli(["doctor"], repo, env)
        assert "INACTIVE" in r0.stdout or "not configured" in r0.stdout
        _cli(["init", "--yes"], repo, env)
        r1 = _cli(["doctor"], repo, env).stdout
        assert "CONFIGURED" in r1 and "not yet observed" in r1
        payload = {"tool_name": "Bash", "cwd": str(repo), "tool_input": {"command": "ls"}}
        subprocess.run([sys.executable, "-m", "credence.hooks"], input=json.dumps(payload),
                       cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
        r2 = _cli(["doctor"], repo, env).stdout
        assert "execution observed" in r2

    def test_degraded_hook_emits_system_message(self, proj):
        repo, home, env = proj
        (repo / ".credence").mkdir()
        (repo / ".credence" / "requirements.json").write_text("{ broken json")
        payload = {"tool_name": "Edit", "cwd": str(repo),
                   "tool_input": {"file_path": str(repo / "config.yaml"),
                                  "old_string": "60", "new_string": "70"}}
        h = subprocess.run([sys.executable, "-m", "credence.hooks"], input=json.dumps(payload),
                           cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
        out = h.stdout.strip()
        if h.returncode == 0:
            assert out, "degraded hook must say so"
            assert "systemMessage" in json.loads(out.splitlines()[-1])
        r = _cli(["doctor"], repo, env)
        assert "Traceback" not in r.stdout + r.stderr


# ---------------------------------------------------------------------------
# Requirement enforcement semantics
# ---------------------------------------------------------------------------

def _hook_edit(repo: Path, env: dict, new: str) -> subprocess.CompletedProcess:
    payload = {"tool_name": "Edit", "cwd": str(repo),
               "tool_input": {"file_path": str(repo / "config.yaml"),
                              "old_string": "rate_limit: 60", "new_string": f"rate_limit: {new}"}}
    return subprocess.run([sys.executable, "-m", "credence.hooks"], input=json.dumps(payload),
                          cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)


class TestEnforcementSemantics:

    def _remember(self, repo, env, *extra):
        r = _cli(["remember", "numeric_max", "--file", "config.yaml", "--key", "rate_limit",
                  "--max", "60", *extra], repo, env)
        assert r.returncode == 0, r.stdout + r.stderr

    def test_unapproved_requirement_does_not_block(self, proj):
        repo, home, env = proj
        self._remember(repo, env)
        assert _hook_edit(repo, env, "100").returncode != 2

    def test_approved_requirement_blocks_and_correct_edit_passes(self, proj):
        repo, home, env = proj
        self._remember(repo, env)
        rc, out = _pty(["approve"], repo, env, ["yes"])
        assert rc == 0, out
        h = _hook_edit(repo, env, "100")
        assert h.returncode == 2
        assert json.loads(h.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert _hook_edit(repo, env, "50").returncode == 0

    def test_advisory_requirement_never_blocks(self, proj):
        repo, home, env = proj
        self._remember(repo, env, "--advisory")
        rc, out = _pty(["approve"], repo, env, ["yes"])
        assert rc == 0, out
        assert _hook_edit(repo, env, "100").returncode == 0

    def test_forget_then_remember_reactivates(self, tmp_path):
        from credence.requirements import save_requirement, load_requirements, retire_requirement
        repo = _git_repo(tmp_path / "r")
        req = {"check_type": "file_absent", "file": ".env", "text": ".env must not exist"}
        rid = save_requirement(str(repo), dict(req))
        rid = rid if isinstance(rid, str) else rid.get("id")
        retire_requirement(str(repo), rid)
        assert not [r for r in load_requirements(str(repo)) if r.get("id") == rid]
        save_requirement(str(repo), dict(req))
        assert [r for r in load_requirements(str(repo)) if r.get("id") == rid]

    def test_invalid_numeric_bound_is_a_clean_error(self, proj):
        repo, home, env = proj
        r = _cli(["remember", "numeric_max", "--file", "config.yaml", "--key", "rate_limit",
                  "--max", "sixty"], repo, env)
        assert r.returncode != 0
        assert "Traceback" not in r.stdout + r.stderr


# ---------------------------------------------------------------------------
# Suggestions, status, CLI errors
# ---------------------------------------------------------------------------

class TestSuggestStatusErrors:

    def test_suggest_lists_candidates_and_never_saves(self, proj):
        repo, home, env = proj
        r = _cli(["suggest"], repo, env)
        assert "rate_limit" in r.stdout and "server.timeout" in r.stdout
        assert not (repo / ".credence" / "requirements.json").exists()

    def test_suggest_says_no_findings(self, tmp_path):
        home = tmp_path / "h"
        home.mkdir()
        repo = _git_repo(tmp_path / "empty")
        (repo / "README.md").write_text("hello\n")
        r = _cli(["suggest"], repo, _env(home))
        assert r.returncode == 0
        assert "no" in r.stdout.lower() and "candidate" in r.stdout.lower()

    def test_status_has_no_scores_and_states_scope(self, proj):
        repo, home, env = proj
        out = _cli(["status"], repo, env).stdout
        assert "No saved requirements yet" in out
        assert "not a comprehensive assessment" in out
        assert "%" not in out and "score" not in out.lower()

    @pytest.mark.parametrize("args", [["nonsense-command"], ["resolve"], ["forget"],
                                      ["remember", "numeric_max"], ["verify", "--claims"]])
    def test_cli_errors_have_no_traceback(self, proj, args):
        repo, home, env = proj
        r = _cli(args, repo, env)
        assert "Traceback" not in r.stdout + r.stderr, args


# ---------------------------------------------------------------------------
# verify: claim extraction and test receipts
# ---------------------------------------------------------------------------

class TestVerifyClaims:

    def test_sentences_do_not_merge(self):
        from credence.verifier import extract_claims
        cl = extract_claims("All tests still pass. rate_limit is 60.")
        kinds = {(c.claim_type, c.text) for c in cl}
        assert ("test_pass", "All tests still pass.") in kinds
        assert ("config_value", "rate_limit is 60.") in kinds

    def test_decimal_value_stays_in_one_sentence(self):
        from credence.verifier import extract_claims
        cl = extract_claims("Set timeout to 1.5 seconds in config.yaml.")
        assert [(c.claim_type, c.value) for c in cl] == [("config_value", "1.5")]

    def test_test_claim_follows_receipt_state(self, proj):
        repo, home, env = proj
        (repo / "test_a.py").write_text("def test_a():\n    assert True\n")
        _commit_all(repo)
        claim = ["verify", "--claims", "All tests still pass."]
        _cli(["test", "--", sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], repo, env)
        assert "VERIFIED (1)" in _cli(claim, repo, env).stdout
        (repo / "app.py").write_text("x = 2\n")
        out = _cli(claim, repo, env).stdout
        assert "VERIFIED (1)" not in out and "STALE" in out
        _cli(["test", "--", sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], repo, env)
        assert "VERIFIED (1)" in _cli(claim, repo, env).stdout
        assert "CONTRADICTED" in _cli(["verify", "--claims", "all 9 tests passed"], repo, env).stdout


# ---------------------------------------------------------------------------
# Final condition: a confirmation must name the claim's subject AND value
# ---------------------------------------------------------------------------

class TestConfirmationMustNameClaim:

    def _reg(self, tmp_path):
        from credence.registry import CredenceRegistry
        return CredenceRegistry(str(tmp_path / "r.db"))

    def test_value_only_confirmation_verifies_nothing(self, tmp_path):
        from credence.attest import apply_confirmations
        reg = self._reg(tmp_path)
        rate = reg.register("I think the vendor rate limit is 60 per minute", "s", scope_id="sc")
        tmo = reg.register("maybe the request timeout is 60 seconds", "s", scope_id="sc")
        v, amb = apply_confirmations(reg, "Actually it is 60.", "s", "sc", attested=True)
        assert v == []
        assert set(amb) == {rate, tmo}
        for cid in (rate, tmo):
            c = reg.get_constraint(cid)
            assert c["verified"] == 0 and c["verified_by"] == "user_unnamed"

    def test_right_subject_right_value_verifies_only_that_claim(self, tmp_path):
        from credence.attest import apply_confirmations
        reg = self._reg(tmp_path)
        rate = reg.register("I think the vendor rate limit is 60 per minute", "s", scope_id="sc")
        tmo = reg.register("maybe the request timeout is 60 seconds", "s", scope_id="sc")
        v, _ = apply_confirmations(reg, "Actually the timeout is 60.", "s", "sc", attested=True)
        assert v == [tmo]
        assert reg.get_constraint(tmo)["verification_basis"] == "human_attested"
        assert reg.get_constraint(rate)["verified"] == 0

    def test_snake_case_subject_is_recognised(self, tmp_path):
        from credence.attest import apply_confirmations
        reg = self._reg(tmp_path)
        rate = reg.register("I think the vendor rate limit is 60 per minute", "s", scope_id="sc")
        v, _ = apply_confirmations(reg, "Confirmed: rate_limit is 60.", "s", "sc", attested=True)
        assert v == [rate]

    def test_two_claims_with_same_subject_and_value_verify_none(self, tmp_path):
        from credence.attest import apply_confirmations
        reg = self._reg(tmp_path)
        a = reg.register("I think the rate limit for search is 60 per minute", "s", scope_id="sc")
        b = reg.register("maybe the rate limit for uploads is 60 per minute", "s", scope_id="sc")
        v, amb = apply_confirmations(reg, "Actually the rate limit is 60.", "s", "sc", attested=True)
        assert v == []
        assert set(amb) == {a, b}
        assert not reg.get_constraint(a)["verified"] and not reg.get_constraint(b)["verified"]

    def test_qualifier_distinguishes_claims(self, tmp_path):
        from credence.attest import apply_confirmations
        reg = self._reg(tmp_path)
        conn = reg.register("I think the connection limit is 60", "s", scope_id="sc")
        rate = reg.register("I think the rate limit is 60 per minute", "s", scope_id="sc")
        v, _ = apply_confirmations(reg, "Actually the connection limit is 60.", "s", "sc", attested=True)
        assert v == [conn]
        assert reg.get_constraint(rate)["verified"] == 0

    def test_mcp_verify_wrong_subject_same_value_does_not_verify(self, tmp_path, monkeypatch):
        import credence.mcp_server as ms
        if not getattr(ms, "_FASTMCP_AVAILABLE", False):
            pytest.skip("mcp not installed")
        reg = self._reg(tmp_path)
        monkeypatch.setattr(ms, "_registry", reg)
        sc = ms._scope_id()
        rate = reg.register("I think the vendor rate limit is 60 per minute", "s", scope_id=sc)
        reg.register("maybe the request timeout is 60 seconds", "s", scope_id=sc)
        reg.record_user_prompt("Actually the timeout is 60.", sc)
        r = tool_fn(ms.credence_verify)(rate, "60", "s", evidence="Actually the timeout is 60.", source="user")
        assert r["status"] == "proposed", r
        assert reg.get_constraint(rate)["verified"] == 0

    def test_mcp_verify_value_only_is_unnamed_not_verified(self, tmp_path, monkeypatch):
        import credence.mcp_server as ms
        if not getattr(ms, "_FASTMCP_AVAILABLE", False):
            pytest.skip("mcp not installed")
        reg = self._reg(tmp_path)
        monkeypatch.setattr(ms, "_registry", reg)
        sc = ms._scope_id()
        rate = reg.register("I think the vendor rate limit is 60 per minute", "s", scope_id=sc)
        reg.register("maybe the request timeout is 60 seconds", "s", scope_id=sc)
        reg.record_user_prompt("Actually it is 60.", sc)
        r = tool_fn(ms.credence_verify)(rate, "60", "s", evidence="Actually it is 60.", source="user")
        assert r["status"] == "proposed" and r["basis"] == "user_unnamed", r
        assert reg.get_constraint(rate)["verified"] == 0

    def test_mcp_verify_named_subject_verifies(self, tmp_path, monkeypatch):
        import credence.mcp_server as ms
        if not getattr(ms, "_FASTMCP_AVAILABLE", False):
            pytest.skip("mcp not installed")
        reg = self._reg(tmp_path)
        monkeypatch.setattr(ms, "_registry", reg)
        sc = ms._scope_id()
        rate = reg.register("I think the vendor rate limit is 60 per minute", "s", scope_id=sc)
        reg.register("maybe the request timeout is 60 seconds", "s", scope_id=sc)
        reg.record_user_prompt("I checked the dashboard: the rate limit is 60 per minute.", sc)
        r = tool_fn(ms.credence_verify)(rate, "60", "s",
                               evidence="I checked the dashboard: the rate limit is 60 per minute.", source="user")
        assert r.get("status") == "verified", r
        assert reg.get_constraint(rate)["verification_basis"] == "human_attested"

    def test_mcp_autoverify_value_only_verifies_nothing(self, tmp_path, monkeypatch):
        import credence.mcp_server as ms
        if not getattr(ms, "_FASTMCP_AVAILABLE", False):
            pytest.skip("mcp not installed")
        reg = self._reg(tmp_path)
        monkeypatch.setattr(ms, "_registry", reg)
        sc = ms._scope_id()
        rate = reg.register("I think the vendor rate limit is 60 per minute", "s", scope_id=sc)
        tmo = reg.register("maybe the request timeout is 60 seconds", "s", scope_id=sc)
        reg.record_user_prompt("Actually it is 60.", sc)
        r = tool_fn(ms.credence_autoverify)("Actually it is 60.", "s")
        assert r["verified_ids"] == []
        assert reg.get_constraint(rate)["verified"] == 0 and reg.get_constraint(tmo)["verified"] == 0

    def test_observer_value_only_surfaces_hint_in_status_and_recall(self, proj):
        repo, home, env = proj
        from credence.registry import CredenceRegistry
        CredenceRegistry(str(repo / "epistemic_registry.db"))
        for prompt in ("I think the vendor rate limit is 60 per minute.",
                       "Maybe the request timeout is 60 seconds.",
                       "Actually it is 60."):
            subprocess.run([sys.executable, "-m", "credence.observer"],
                           input=json.dumps({"prompt": prompt, "cwd": str(repo), "session_id": "s"}),
                           cwd=str(repo), env=env, capture_output=True, text=True, timeout=60)
        c = sqlite3.connect(repo / "epistemic_registry.db")
        rows = c.execute("SELECT verified, verified_by FROM constraints").fetchall()
        c.close()
        assert rows and all(v == 0 for v, _ in rows)
        assert any(vb == "user_unnamed" for _, vb in rows)
        st = _cli(["status"], repo, env).stdout
        assert "did not name what it refers to" in st and "credence confirm" in st
        rc = _cli(["recall"], repo, env).stdout
        assert "did not name what it refers to" in rc
