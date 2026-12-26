"""
test_warn_relevance.py — the advisory registry-overlap warning must be rare and relevant.

Field observation (26 Dec 2026): every warning in a session listed old, unrelated
user instructions registered as claims, repeated on each call, truncated mid-word,
and one hook run stalled for 30 s on a registry that lives on a synced folder.

Covered here:
  1. registration filter: only statements that assert a checkable value are claims
  2. overlap relevance: boilerplate / generic words never match
  3. staleness and repetition
  4. readable output (claim id + word-boundary short form)
  5. time budget: a stalled registry skips the advisory check, never fails the call
"""

import datetime
import json
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from credence import hooks  # noqa: E402
from credence.observer import _classify, is_checkable_claim, observe  # noqa: E402
from credence.registry import CredenceRegistry  # noqa: E402


# ── 1. Registration filter ───────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "I think the rate limit is 50 req/min.",
    "Stripe says tokens expire in 3600s.",
    "we set MAX_RETRIES to 5",
    "The vendor said the quota is roughly 10,000 calls per day.",
    "iirc the token expires in an hour.",
    "Probably the default is maxRetries=3 in client.py.",
    "Please use a timeout of 30s, I think the vendor max is 30.",
])
def test_statements_with_a_checkable_value_are_claims(text):
    assert is_checkable_claim(text)
    assert _classify(text)[0] is True


@pytest.mark.parametrize("text", [
    "wait before we drop in applications lets focus on how we can actually force these",
    "here is the thing i want you to list 20 companies where we can target and PRs to open",
    "probably a race condition in the scheduler",
    "Is the rate limit 50 per minute?",
    "I think we need to send an email to Sun before that",
    "create the v1.3.2 release with that token too",
    "Galileo: LinkedIn notes to Masha Belyi and Robert Friel (you send them)",
    "<ide_opened_file>The user opened the file /a/b/c.py in the IDE</ide_opened_file>",
    "12.5s\t19\tModel loaded. 12.5s\t20\tPhase 1 labeling (2000 items)",
])
def test_requests_plans_questions_and_logs_are_not_claims(text):
    assert not is_checkable_claim(text)
    assert _classify(text)[0] is False


def test_observe_registers_only_the_checkable_sentence(tmp_path):
    db = str(tmp_path / "r.db")
    msg = ("wait before we drop in applications lets focus on the rewrite. "
           "I think the rate limit is 50 req/min. "
           "here is the thing i want you to list 20 companies.")
    assert observe(msg, "s1", db) is True
    rows = CredenceRegistry(db).list_uncertain("s1")
    assert [r["content"] for r in rows] == ["I think the rate limit is 50 req/min."]


def test_observe_registers_nothing_for_a_plan_with_hedge(tmp_path):
    db = str(tmp_path / "r.db")
    assert observe("probably we should wait before we drop in applications", "s1", db) is False


# ── 2. Overlap relevance ─────────────────────────────────────────────────────

_GH_POST = ("Bash gh api repos/org/repo/issues/12/comments -X POST "
            "-f body='Thanks, will do' | jq .html_url > /tmp/out.json && echo done")


@pytest.mark.parametrize("claim", [
    "check the comments on the api body and users in private repos",
    "wait for the gh api repos to echo the jq body into tmp",
])
def test_boilerplate_words_never_overlap(claim):
    assert not hooks._matches(claim, _GH_POST)[0]


def test_single_digit_number_needs_more_than_one_generic_word():
    assert not hooks._matches("I ran the script 3 times on the desktop", "Bash pytest -n 3 tests/")[0]


def test_identifier_in_the_action_matches():
    assert hooks._matches("MAX_RETRIES is probably set in the client config", "MAX_RETRIES = 7")[0]


def test_domain_value_still_matches():
    assert hooks._matches("I think the rate limit is 50 req/min.", "Write config.py RATE_LIMIT = 50")[0]


# ── 3. Staleness and repetition ──────────────────────────────────────────────

def _claim(age_days, session="old-session", content="I think the rate limit is 50 req/min."):
    ts = (datetime.datetime.now(datetime.timezone.utc)
          - datetime.timedelta(days=age_days)).isoformat()
    return {"session_id": session, "created_at": ts, "updated_at": ts, "content": content}


def test_old_claim_from_another_session_does_not_warn():
    assert not hooks._is_current(_claim(30), "now-session", "Write config.py RATE_LIMIT = 50")


def test_recent_claim_current_session_or_shared_file_warns():
    assert hooks._is_current(_claim(2), "now-session", "x")
    assert hooks._is_current(_claim(90, session="now-session"), "now-session", "x")
    old_with_path = _claim(90, content="timeout in src/client.py is 30s")
    assert hooks._is_current(old_with_path, "now-session", "Edit /repo/src/client.py")
    assert not hooks._is_current(old_with_path, "now-session", "Edit /repo/src/other.py")


def test_age_window_is_configurable(monkeypatch):
    monkeypatch.setenv("CREDENCE_WARN_MAX_AGE_DAYS", "60")
    assert hooks._is_current(_claim(30), "now-session", "x")
    monkeypatch.setenv("CREDENCE_WARN_MAX_AGE_DAYS", "1")
    assert not hooks._is_current(_claim(30), "now-session", "x")


def _hook_env(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CREDENCE_")}
    env.update(PYTHONPATH=str(ROOT), CREDENCE_HOME=str(tmp_path / "home"),
               CREDENCE_DB_PATH=str(tmp_path / "r.db"), CREDENCE_SESSION_ID="sess-now")
    env.update(extra)
    return env


def _call(tmp_path, command, **extra):
    import subprocess
    p = subprocess.run([sys.executable, "-I", "-m", "credence.hooks"],
                       input=json.dumps({"tool_name": "Bash", "tool_input": {"command": command},
                                         "session_id": "sess-now", "cwd": str(tmp_path)}),
                       capture_output=True, text=True, cwd=str(tmp_path), timeout=60,
                       env=_hook_env(tmp_path, **extra))
    assert p.returncode == 0, p.stderr
    return p.stdout


def test_a_claim_is_shown_once_per_session_unless_its_exact_value_is_named(tmp_path):
    reg = CredenceRegistry(str(tmp_path / "r.db"))
    reg.register(content="we retry 3 times with a timeout of 30s", session_id="sess-now",
                 j_score=0.0, zone="LOW", source="user_estimate")
    reg._conn.commit()
    first = _call(tmp_path, "echo retry 3 times")
    assert "[credence WARN]" in first
    assert _call(tmp_path, "echo retry 3 times again") == ""            # same claim, same session
    again = _call(tmp_path, "echo retry 3 times with timeout 30s")      # names both values
    assert "[credence WARN]" in again


# ── 4. Readability ───────────────────────────────────────────────────────────

def test_short_form_breaks_at_a_word_boundary():
    text = "We do not attribute the gap to the selection step: a placebo at unselected layers absorbs roughly half of it"
    s = hooks._short(text, 60)
    assert s.endswith("…") and len(s) <= 61
    assert text.startswith(s[:-1].rstrip()) and text[len(s) - 1] == " "   # cut at a space, not mid-word
    assert hooks._short("short claim") == "short claim"


def test_warning_shows_claim_id_and_readable_text(capsys):
    cid = "abcdef0123456789"
    hooks._INACTIVE.clear()
    hooks._NOTES.clear()
    hooks._emit_warn([{"constraint_id": cid, "content": "The rate limit is 50 req/min and " + "x" * 200}],
                     "Bash", "s")
    out = json.loads(capsys.readouterr().out)
    ctx = out["hookSpecificOutput"]["additionalContext"]
    assert "[abcdef01]" in ctx and "rate limit is 50 req/min" in ctx


# ── 5. Time budget ───────────────────────────────────────────────────────────

def test_run_with_budget_gives_up_on_a_stalled_call():
    gate = threading.Event()
    t0 = time.time()
    done, result = hooks._run_with_budget(lambda: gate.wait(5), 0.2)
    gate.set()
    assert done is False and result is None and time.time() - t0 < 2


def test_stalled_registry_skips_the_advisory_check_and_logs_it(tmp_path, monkeypatch):
    db = tmp_path / "r.db"
    CredenceRegistry(str(db)).register(content="rate limit is 50", session_id="s",
                                       j_score=0.0, zone="LOW", source="user_estimate")
    release = threading.Event()

    class Stalled:
        def __init__(self, *a, **k):
            release.wait(5)            # a file read that never returns

    import credence.registry
    monkeypatch.setattr(credence.registry, "CredenceRegistry", Stalled)
    monkeypatch.setenv("CREDENCE_DB_PATH", str(db))
    monkeypatch.setenv("CREDENCE_SESSION_ID", "s")
    monkeypatch.setenv("CREDENCE_ADVISORY_BUDGET_S", "0.3")
    monkeypatch.delenv("CREDENCE_NO_LOG", raising=False)
    monkeypatch.setattr(hooks, "_EVENTS_DIR", str(tmp_path / "ev"))
    monkeypatch.setattr(hooks, "_EVENTS_FILE", str(tmp_path / "ev" / "events.jsonl"))
    monkeypatch.setattr(hooks, "_STUCK", [False])
    t0 = time.time()
    try:
        rc = hooks._main({"tool_name": "Write", "tool_input": {"file_path": str(tmp_path / "x.txt"),
                                                               "content": "rate limit 50"},
                          "session_id": "s", "cwd": str(tmp_path)})
    finally:
        release.set()
    assert rc == 0 and time.time() - t0 < 3
    events = [json.loads(ln) for ln in (tmp_path / "ev" / "events.jsonl").read_text().splitlines()]
    assert any(e["event"] == "advisory_skipped" and e["reason"] == "time_budget" for e in events)
    assert hooks._STUCK[0] is True


def test_locked_database_returns_quickly_instead_of_waiting(tmp_path):
    db = tmp_path / "r.db"
    CredenceRegistry(str(db))
    blocker = sqlite3.connect(str(db), isolation_level=None)
    blocker.execute("BEGIN EXCLUSIVE")
    try:
        t0 = time.time()
        assert hooks._advisory_candidates(str(db), "s", str(tmp_path), "x") is None
        assert time.time() - t0 < 4          # connect timeout is 1 s, not the 5 s default
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()


def test_stalled_advisory_does_not_change_requirement_blocking(tmp_path, monkeypatch):
    """The budget wraps only the advisory registry check; a requirement block is decided
    before it and keeps exit 2."""
    from tests.unit import test_hooks_gate as g
    g._setup_enforced_requirement(tmp_path, key="timeout", maximum=30.0, filename="config.yaml")
    payload = g._write_yaml(tmp_path, "s1", str(tmp_path / "config.yaml"), "timeout: 60\n")
    p = g._run("credence.hooks", payload, tmp_path, CREDENCE_ADVISORY_BUDGET_S="0.05")
    assert p.returncode == 2


# ── 6. credence doctor: registry location ────────────────────────────────────

def test_synced_folder_detection(tmp_path, monkeypatch):
    from credence.__main__ import _synced_folder
    home = tmp_path / "home"
    (home / "Library" / "Mobile Documents" / "com~apple~CloudDocs").mkdir(parents=True)
    (home / "Desktop").mkdir()
    monkeypatch.setattr(os.path, "expanduser", lambda p: str(home) if p == "~" else p)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert "iCloud" in _synced_folder(str(home / "Desktop" / "proj" / "r.db"))
    assert _synced_folder(str(home / ".credence" / "r.db")) is None
    assert _synced_folder(str(home / "Dropbox" / "r.db")) == "Dropbox"
    (home / "Library" / "Mobile Documents" / "com~apple~CloudDocs").rmdir()
    assert _synced_folder(str(home / "Desktop" / "r.db")) is None      # iCloud Drive is off
