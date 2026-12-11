"""Regression tests for the bounded integrity repair pass (2026-12-09).

C3 enforcement coverage, C4 evaluation-failure handling, C5 context consistency,
M4 mixed messages, scan double-annotation, and the attestation boundaries.
Hook and observer run as real subprocesses (Claude Code hook protocol); the
sandbox from tests/conftest.py is inherited.
"""

from tests._mcp_compat import tool_fn
import hashlib
import json
import os
import subprocess
import sys
import threading
import time

import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ── helpers ──────────────────────────────────────────────────────────────────

def _git_repo(path):
    os.makedirs(path, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return str(path)


def _approve(repo, reqs):
    import credence.integrity as ci
    os.makedirs(os.path.join(repo, ".credence"), exist_ok=True)
    with open(os.path.join(repo, ".credence", "requirements.json"), "w") as f:
        json.dump(reqs, f)
    ci.save_approved_state(repo, reqs)
    assert ci._load_requirements_trusted(repo).trust_state == ci.TrustState.APPROVED


_REQ = {"id": "req-timeout", "text": "timeout must not exceed 30", "check_type": "numeric_max",
        "file": "config.yaml", "key": "timeout", "maximum": 30, "enforced": True, "retired": False}


def _hook(tool, tool_input, cwd, sid="cc-session-1"):
    p = subprocess.run([sys.executable, "-m", "credence.hooks"],
                       input=json.dumps({"tool_name": tool, "tool_input": tool_input,
                                         "session_id": sid, "cwd": cwd}),
                       text=True, capture_output=True, cwd=_REPO, timeout=60)
    return p.returncode, p.stdout, p.stderr


def _observe(msg, cwd, sid="cc-session-1"):
    subprocess.run([sys.executable, "-m", "credence.observer"],
                   input=json.dumps({"prompt": msg, "session_id": sid, "cwd": cwd}),
                   text=True, capture_output=True, cwd=_REPO, timeout=60, check=True)


@pytest.fixture
def protected_repo(tmp_path):
    repo = _git_repo(tmp_path / "repo")
    _approve(repo, [_REQ])
    cfg = os.path.join(repo, "config.yaml")
    with open(cfg, "w") as f:
        f.write("timeout: 20\n")
    return repo, cfg


@pytest.fixture
def registry_db():
    from credence.registry import CredenceRegistry
    CredenceRegistry(os.environ["CREDENCE_DB"]).close()  # hooks only open an existing DB
    return os.environ["CREDENCE_DB"]


# ── C3: every reported bypass is now denied (real hook subprocess) ───────────

_BYPASS_CASES = [
    ("plain Write 60", "Write", lambda c: {"file_path": c, "content": "timeout: 60\n"}),
    ("quoted '60'", "Write", lambda c: {"file_path": c, "content": 'timeout: "60"\n'}),
    ("unit suffix 60s", "Write", lambda c: {"file_path": c, "content": "timeout: 60s\n"}),
    ("key at two paths", "Write", lambda c: {"file_path": c, "content": "timeout: 60\nclient:\n  timeout: 10\n"}),
    ("literal duplicate key", "Write", lambda c: {"file_path": c, "content": "timeout: 60\ntimeout: 20\n"}),
    ("Edit 20->60", "Edit", lambda c: {"file_path": c, "old_string": "timeout: 20", "new_string": "timeout: 60"}),
    ("MultiEdit 20->60", "MultiEdit", lambda c: {"file_path": c, "edits": [{"old_string": "timeout: 20", "new_string": "timeout: 60"}]}),
    ("MultiEdit unreconstructable", "MultiEdit", lambda c: {"file_path": c, "edits": [{"old_string": "nope", "new_string": "x"}]}),
    ("Edit unreconstructable", "Edit", lambda c: {"file_path": c, "old_string": "nope", "new_string": "timeout: 60"}),
    ("Bash sed", "Bash", lambda c: {"command": f"sed -i '' 's/timeout: 20/timeout: 60/' {c}"}),
    ("Bash redirect", "Bash", lambda c: {"command": f"printf 'timeout: 60\\n' > {c}"}),
    ("Bash basename only", "Bash", lambda c: {"command": "cd somewhere && echo x >> config.yaml"}),
    ("NotebookEdit", "NotebookEdit", lambda c: {"notebook_path": c, "new_source": "timeout: 60"}),
    ("invalid YAML", "Write", lambda c: {"file_path": c, "content": "timeout: 60\n  bad: [\n"}),
    ("boolean value", "Write", lambda c: {"file_path": c, "content": "timeout: true\n"}),
]


@pytest.mark.parametrize("name,tool,ti", _BYPASS_CASES, ids=[c[0] for c in _BYPASS_CASES])
def test_reported_bypass_is_denied(protected_repo, name, tool, ti):
    repo, cfg = protected_repo
    rc, out, err = _hook(tool, ti(cfg), repo)
    assert rc == 2 and '"deny"' in out, (name, out, err)
    assert "credence: BLOCKED" in err  # reason also on stderr for exit-code-2 handling


_ALLOWED_CASES = [
    ("compliant Write 20", "Write", lambda c: {"file_path": c, "content": "timeout: 20\n"}),
    ("compliant quoted '25'", "Write", lambda c: {"file_path": c, "content": 'timeout: "25"\n'}),
    ("both paths compliant", "Write", lambda c: {"file_path": c, "content": "timeout: 20\nclient:\n  timeout: 10\n"}),
    ("key absent", "Write", lambda c: {"file_path": c, "content": "retries: 3\n"}),
    ("Bash not naming file", "Bash", lambda c: {"command": "ls -la && python -m pytest -q"}),
    ("Write other file", "Write", lambda c: {"file_path": os.path.join(os.path.dirname(c), "notes.md"), "content": "timeout: 60"}),
]


@pytest.mark.parametrize("name,tool,ti", _ALLOWED_CASES, ids=[c[0] for c in _ALLOWED_CASES])
def test_evaluable_compliant_or_unrelated_change_allowed(protected_repo, name, tool, ti):
    repo, cfg = protected_repo
    rc, out, _ = _hook(tool, ti(cfg), repo)
    assert rc == 0 and '"deny"' not in out, (name, out)


def test_unapproved_requirements_stay_advisory(tmp_path):
    """No approved snapshot: unparseable or violating content is never blocked."""
    repo = _git_repo(tmp_path / "repo")
    os.makedirs(os.path.join(repo, ".credence"))
    with open(os.path.join(repo, ".credence", "requirements.json"), "w") as f:
        json.dump([_REQ], f)
    cfg = os.path.join(repo, "config.yaml")
    for content in ("timeout: 60\n", "timeout: 60\n  bad: [\n", "timeout: 60s\n"):
        rc, out, _ = _hook("Write", {"file_path": cfg, "content": content}, repo)
        assert rc == 0 and '"deny"' not in out


def test_hook_finds_snapshot_from_subdirectory(protected_repo):
    """C5: Claude Code running in a subdirectory must still see the approved snapshot."""
    repo, cfg = protected_repo
    sub = os.path.join(repo, "pkg", "sub")
    os.makedirs(sub)
    rc, out, _ = _hook("Write", {"file_path": cfg, "content": "timeout: 60\n"}, sub)
    assert rc == 2 and '"deny"' in out


# ── C4: evaluation failure ───────────────────────────────────────────────────

def test_non_numeric_bound_blocks_as_unevaluable(tmp_path):
    repo = _git_repo(tmp_path / "repo")
    _approve(repo, [dict(_REQ, maximum="30s")])
    cfg = os.path.join(repo, "config.yaml")
    rc, out, _ = _hook("Write", {"file_path": cfg, "content": "timeout: 20\n"}, repo)
    assert rc == 2 and "UNEVALUABLE" in out


def test_evaluator_exception_blocks_only_in_protected_repo(protected_repo, tmp_path, monkeypatch):
    import credence.evaluator as ev
    repo, cfg = protected_repo
    monkeypatch.setattr(ev, "evaluate_proposed_content",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected")))
    payload = {"tool_input": {"file_path": cfg, "content": "timeout: 20\n"}}
    receipts, err = ev.evaluate_action_safe("pre-action", "Write", payload, "s", repo)
    assert err and receipts and receipts[0].action == "BLOCK" and receipts[0].verdict == "UNEVALUABLE"

    plain = _git_repo(tmp_path / "plain")
    receipts, err = ev.evaluate_action_safe("pre-action", "Write",
                                            {"tool_input": {"file_path": os.path.join(plain, "c.yaml"),
                                                            "content": "x: 1\n"}}, "s", plain)
    assert err and receipts == []


def test_mcp_gate_evaluator_failure(protected_repo, tmp_path, monkeypatch, registry_db):
    import credence.evaluator as ev
    import credence.mcp_server as ms
    repo, cfg = protected_repo
    monkeypatch.setattr(ev, "evaluate_proposed_content",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected")))
    monkeypatch.chdir(repo)
    g = tool_fn(ms.credence_gate)("Write", "edit config", "sid-x", file_path=cfg, proposed_content="timeout: 20\n")
    assert g["proceed"] is False and g["enforcement"]["state"] == "evaluation_failed"

    plain = _git_repo(tmp_path / "plain")
    monkeypatch.chdir(plain)
    g = tool_fn(ms.credence_gate)("Write", "edit config", "sid-x",
                         file_path=os.path.join(plain, "c.yaml"), proposed_content="x: 1\n")
    assert g["proceed"] is True and g["enforcement"]["state"] == "evaluation_failed"
    assert any("evaluation failed" in w.get("content", "") for w in g["warnings"])


def test_mcp_gate_without_content_on_protected_file(protected_repo, monkeypatch, registry_db):
    import credence.mcp_server as ms
    repo, cfg = protected_repo
    monkeypatch.chdir(repo)
    g = tool_fn(ms.credence_gate)("Edit", "change timeout", "sid-y", file_path=cfg)
    assert g["proceed"] is False and g["blocked_by"][0]["verdict"] == "UNEVALUABLE"
    g = tool_fn(ms.credence_gate)("Bash", "sed -i s/20/60/ config.yaml", "sid-y")
    assert g["proceed"] is False
    g = tool_fn(ms.credence_gate)("Bash", "run the unit tests", "sid-y")
    assert g["proceed"] is True and g["enforcement"]["state"] == "not_evaluated"
    g = tool_fn(ms.credence_gate)("Write", "edit config", "sid-y", file_path=cfg, proposed_content="timeout: 60\n")
    assert g["proceed"] is False and g["enforcement"]["state"] == "evaluated"


# ── C5: hooks and MCP tools see the same claims ──────────────────────────────

def test_mcp_tools_see_hook_registered_claim(tmp_path, monkeypatch, registry_db):
    import credence.mcp_server as ms
    repo = _git_repo(tmp_path / "repo")
    _observe("I think the cache TTL is 300 seconds.", repo, sid="cc-uuid-3")
    claude_md_sid = hashlib.md5(repo.encode()).hexdigest()[:8] + "_" + str(int(time.time()))
    monkeypatch.chdir(repo)
    c = tool_fn(ms.credence_constraints)(claude_md_sid)
    assert any("cache TTL" in x["content"] for x in c["constraints"])
    assert c["context"]["scope_id"]
    g = tool_fn(ms.credence_gate)("Write", "set cache ttl 300 seconds in config", claude_md_sid)
    assert g["unverified_count"] >= 1 and g["warnings"]


def test_hook_sees_mcp_registered_claim(tmp_path, monkeypatch, registry_db):
    import credence.mcp_server as ms
    repo = _git_repo(tmp_path / "repo")
    monkeypatch.chdir(repo)
    tool_fn(ms.credence_register)("I think the worker pool size is 48 threads.", "agent-sid-123",
                         source_type="user_estimate")
    rc, out, _ = _hook("Write", {"file_path": os.path.join(repo, "w.py"),
                                 "content": "WORKER_POOL_SIZE = 48  # worker pool threads\n"},
                       repo, sid="cc-other-session")
    assert rc == 0 and "credence WARN" in out


def test_other_repository_claims_not_visible(tmp_path, monkeypatch, registry_db):
    import credence.mcp_server as ms
    a, b = _git_repo(tmp_path / "a"), _git_repo(tmp_path / "b")
    _observe("I think the queue depth is 777 messages.", a, sid="cc-a")
    monkeypatch.chdir(b)
    assert not any("777" in x["content"] for x in tool_fn(ms.credence_constraints)("anything")["constraints"])


# ── M4: mixed confirm + new claim ────────────────────────────────────────────

def test_mixed_message_registers_new_claim(tmp_path, registry_db):
    from credence.registry import CredenceRegistry
    repo = _git_repo(tmp_path / "repo")
    _observe("I think the port is 5432.", repo, sid="cc-5")
    _observe("I checked: the port is 5432. The timeout is probably 45s.", repo, sid="cc-5")
    rows = {r["content"]: r["verified"] for r in CredenceRegistry(registry_db).get_all("cc-5")}
    assert rows.get("I think the port is 5432.") in (1, True)
    assert rows.get("The timeout is probably 45s.") in (0, False)


# ── Attestation boundaries ───────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    'My colleague said "I confirmed the rate limit is 50 req/min."',
    "Bob told me he verified the rate limit is 50 req/min.",
    "According to the vendor, the rate limit is 50 req/min.",
    "Stripe says the rate limit is 50 req/min, confirmed.",
    'The ticket title reads "confirmed: rate limit is 50".',
])
def test_relayed_or_quoted_confirmation_is_not_a_confirmation(text):
    from credence.attest import has_confirmation
    assert not has_confirmation(text)


def test_confirm_one_deny_other_in_same_message(tmp_path):
    from credence.attest import apply_confirmations
    from credence.registry import CredenceRegistry
    reg = CredenceRegistry(str(tmp_path / "r.db"))
    port = reg.register("I think the db port is 5432.", "s", scope_id="sc")
    tmo = reg.register("I think the request timeout is 45 seconds.", "s", scope_id="sc")
    v, _ = apply_confirmations(reg, "I checked, the db port is 5432. The request timeout is not 45 seconds.",
                               "s", "sc", attested=True)
    assert v == [port] and tmo not in v


def test_equal_timestamp_fails_closed():
    from credence.registry import ts_strictly_after
    t = "2026-12-09T09:10:40.123456+00:00"
    assert not ts_strictly_after(t, t)
    # isoformat drops the fraction when microsecond == 0
    assert ts_strictly_after("2026-12-09T09:10:40.000001+00:00", "2026-12-09T09:10:40+00:00")
    assert not ts_strictly_after("2026-12-09T09:10:40+00:00", "2026-12-09T09:10:40.000001+00:00")
    assert not ts_strictly_after(None, t) and not ts_strictly_after("garbage", t)


def test_prompt_with_same_timestamp_as_claim_cannot_attest(tmp_path, monkeypatch):
    from credence.attest import apply_confirmations
    from credence.registry import CredenceRegistry
    fixed = "2026-12-09T09:10:40+00:00"
    monkeypatch.setattr(CredenceRegistry, "_now", staticmethod(lambda: fixed))
    reg = CredenceRegistry(str(tmp_path / "r.db"))
    text = "I checked, the db port is 5432."
    reg.record_user_prompt(text, "sc")
    cid = reg.register("I think the db port is 5432.", "s", scope_id="sc")
    reg._conn.execute("UPDATE constraints SET created_at=? WHERE constraint_id=?", (fixed, cid))
    reg._conn.commit()
    v, _ = apply_confirmations(reg, text, "s", "sc", attested=True,
                               attested_at=reg.prompt_captured_at(text, "sc"))
    assert v == []


def test_agent_text_as_evidence_is_only_proposed(tmp_path, monkeypatch, registry_db):
    import credence.mcp_server as ms
    repo = _git_repo(tmp_path / "repo")
    monkeypatch.chdir(repo)
    cid = tool_fn(ms.credence_register)("I think the token TTL is 3600 seconds.", "agent-sid",
                               source_type="user_estimate")["constraint_id"]
    r = tool_fn(ms.credence_verify)(cid, "3600", "agent-sid",
                           evidence="I checked, the token TTL is 3600 seconds.", source="user")
    assert r["status"] == "proposed"


def test_concurrent_register_and_confirm(tmp_path):
    """Four connections registering claims and applying user confirmations at the
    same time: no errors, each claim is verified by its own later confirmation,
    and only as human_attested. Subjects are unrelated so that no claim disputes
    another (the registry's same-topic/different-number rule)."""
    from credence.attest import apply_confirmations
    from credence.registry import CredenceRegistry
    db = str(tmp_path / "c.db")
    CredenceRegistry(db).close()
    subjects = ["timeout", "port", "quota", "budget", "latency", "capacity",
                "replicas", "workers", "backoff", "interval", "window", "memory"]
    quals = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot",
             "golf", "hotel", "india", "juliet", "kilo", "lima"]
    errors = []

    def writer(i):
        try:
            reg = CredenceRegistry(db)
            for j in range(3):
                k = 3 * i + j
                claim = f"{quals[k]} {subjects[k]} is {1000 + 7 * k}"
                reg.register(claim, f"s{i}", scope_id="sc")
                text = f"I checked, the {claim}."
                reg.record_user_prompt(text, "sc")
                apply_confirmations(reg, text, f"s{i}", "sc", attested=True,
                                    attested_at=reg.prompt_captured_at(text, "sc"))
        except Exception as e:  # pragma: no cover - reported below
            errors.append(repr(e))

    ts = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errors == []
    rows = CredenceRegistry(db).get_scoped_constraints("sc")
    assert len(rows) == 12
    assert all(r["verified"] and r.get("verification_basis") == "human_attested" for r in rows), \
        [(r["content"], r["verified"], r["validation_status"]) for r in rows if not r["verified"]]


# ── Scan: one annotation per line, prose annotated (S32-D1 investigation) ───

def test_scan_annotates_each_line_once():
    from credence.mcp_server import _scan_output
    from credence.registry import CredenceRegistry
    reg = CredenceRegistry(":memory:")
    reg.register(content="[AI-generated:rate_limit] RATE_LIMIT = 100 — Rate limits vary by plan",
                 session_id="s", source="self_probe", constraint_type="config")
    text = "Intro: the limit is 100 here.\n```python\nRATE_LIMIT = 100\n```\nAfter: use 100."
    annotated, hits = _scan_output(text, reg, "s")
    assert "⚠ ⚠" not in annotated
    assert annotated.count("CREDENCE[unverified]") == 3          # intro, code line, after
    assert [h["source"] for h in hits].count("code") == 1
    assert len(hits) == 3 and all(h["line"].count("CREDENCE[") == 1 for h in hits)
    assert "```python\nRATE_LIMIT = 100  # ⚠ CREDENCE[unverified]" in annotated


# ── Opt-in: fail-closed applies only where `credence approve` was run ───────

def test_malformed_requirements_without_snapshot_stays_advisory(tmp_path):
    repo = _git_repo(tmp_path / "repo")
    os.makedirs(os.path.join(repo, ".credence"))
    with open(os.path.join(repo, ".credence", "requirements.json"), "w") as f:
        f.write("{not json")
    cfg = os.path.join(repo, "config.yaml")
    rc, out, _ = _hook("Bash", {"command": "ls && cat config.yaml"}, repo)
    assert rc == 0 and '"deny"' not in out
    rc, out, _ = _hook("Write", {"file_path": cfg, "content": "timeout: 60\n"}, repo)
    assert rc == 0 and '"deny"' not in out


def test_corrupt_snapshot_blocks_bash_in_opted_in_repo(protected_repo):
    import credence.integrity as ci
    repo, _ = protected_repo
    with open(ci.approved_path(repo), "w") as f:
        f.write("{corrupt")
    rc, out, _ = _hook("Bash", {"command": "ls"}, repo)
    assert rc == 2 and "INTEGRITY_ERROR" in out


@pytest.mark.skipif(sys.platform == "win32", reason="chmod cannot make a directory unreadable on Windows")
def test_unreadable_credence_home_is_not_silently_enforcing(tmp_path):
    """An unreadable Credence home cannot be read for a snapshot: Bash is not
    blocked in a repository that never approved anything (reported, not hidden).
    Reported as an execution failure (exit 1): Claude Code proceeds by default and
    blocks only under "onFailure": "block"."""
    repo = _git_repo(tmp_path / "repo")
    home = tmp_path / "locked_home"
    home.mkdir()
    os.chmod(home, 0)
    try:
        env = dict(os.environ, CREDENCE_HOME=str(home))
        p = subprocess.run([sys.executable, "-m", "credence.hooks"],
                           input=json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"},
                                             "session_id": "s", "cwd": repo}),
                           text=True, capture_output=True, cwd=_REPO, timeout=60, env=env)
        assert p.returncode == 1 and '"deny"' not in p.stdout
        assert "requirements were NOT checked" in p.stderr
    finally:
        os.chmod(home, 0o700)


def test_post_write_check_reports_unevaluable_not_contradiction(protected_repo):
    repo, cfg = protected_repo
    with open(cfg, "w") as f:
        f.write("timeout: 60s\n")
    p = subprocess.run([sys.executable, "-m", "credence.post_hook"],
                       input=json.dumps({"tool_name": "Write", "tool_input": {"file_path": cfg},
                                         "session_id": "s", "cwd": repo}),
                       text=True, capture_output=True, cwd=_REPO, timeout=60)
    assert p.returncode == 0
    assert "could not be evaluated" in p.stdout and "contradicts" not in p.stdout


# ── Closure pass: authority boundary for third-party confirmations ───────────

@pytest.mark.parametrize("text,expected", [
    ("The vendor confirmed the rate limit is 50 req/min.", False),   # attributed external claim
    ("Support verified the rate limit is 50.", False),
    ("Stripe checked and the limit is 50.", False),
    ("The rate limit is confirmed at 50.", False),                   # agent unstated: ambiguous
    ("It's confirmed, the rate limit is 50.", False),
    ("I checked and the vendor confirmed it is 50.", False),
    ("The rate limit is 50 req/min and the vendor confirmed.", False),
    ("I checked the vendor documentation. It is 50.", True),         # (first sentence alone)
    ("I checked the docs: the rate limit is 50 req/min.", True),     # user-attested
    ("Confirmed: the rate limit is 50 req/min.", True),
    ("We've verified the rate limit is 50.", True),
    ("I double-checked, the limit is 50.", True),
    ("Actually I just checked — the token expires after 3600 seconds confirmed.", True),
    ("The limit is 50, confirmed.", True),
])
def test_confirmation_requires_the_user_as_agent(text, expected):
    from credence.attest import has_confirmation
    first = text.split(". ")[0] if expected and ". " in text else text
    assert has_confirmation(first) is expected


def test_vendor_confirmation_leaves_claim_unverified(tmp_path):
    from credence.attest import apply_confirmations
    from credence.registry import CredenceRegistry
    reg = CredenceRegistry(str(tmp_path / "r.db"))
    cid = reg.register("I think the stripe rate limit is 50 requests per minute.", "s", scope_id="sc")
    v, _ = apply_confirmations(reg, "The vendor confirmed the stripe rate limit is 50 requests per minute.",
                               "s", "sc", attested=True)
    assert v == [] and not reg.get_constraint(cid)["verified"]


# ── Closure pass: repository-wide visibility properties (limitation D) ───────

def test_previous_session_claim_keeps_provenance_and_survives_reset(tmp_path, monkeypatch, registry_db):
    import credence.mcp_server as ms
    repo = _git_repo(tmp_path / "repo")
    _observe("I think the cache TTL is 300 seconds.", repo, sid="cc-earlier-session")
    monkeypatch.chdir(repo)
    tool_fn(ms.credence_reset)("agent-current-session")            # resets only the current session
    rows = tool_fn(ms.credence_constraints)("agent-current-session")["constraints"]
    hit = [r for r in rows if "cache TTL" in r["content"]]
    assert hit and hit[0]["session_id"] == "cc-earlier-session"   # origin session kept
    assert hit[0].get("source")                                    # origin type kept


def test_repository_warning_is_not_a_violation(tmp_path, monkeypatch, registry_db):
    import credence.mcp_server as ms
    repo = _git_repo(tmp_path / "repo")
    _observe("I think the cache TTL is 300 seconds.", repo, sid="cc-earlier")
    monkeypatch.chdir(repo)
    g = tool_fn(ms.credence_gate)("Write", "set cache ttl 300 seconds in config", "agent-now")
    assert g["proceed"] is True and g["blocked_by"] == [] and g["warnings"]
    assert "advisory" in g["recommendation"].lower() or "caution" in g["recommendation"].lower()
    rc, out, _ = _hook("Write", {"file_path": os.path.join(repo, "c.py"),
                                 "content": "CACHE_TTL = 300  # cache ttl seconds\n"}, repo, sid="cc-now")
    assert rc == 0 and '"deny"' not in out and "advisory" in out


# ── Rust gate deprecation (closure pass 2026-12-09) ──────────────────────────

def test_install_gate_refuses_without_force(capsys, monkeypatch):
    from credence import install_gate
    called = []
    monkeypatch.setattr(install_gate.subprocess, "run", lambda *a, **k: called.append(a))
    assert install_gate.main([]) == 2
    assert "DEPRECATED" in capsys.readouterr().err
    assert called == []
