"""Assertions migrated from the retired tests/stress_full.py (2026-12-09).

Only checks of behaviour the product still supports are kept, ported to the
current API (no j_score, no compress/unwrap/score tools). Where the contract
changed on purpose, the migrated check asserts the current contract and says so.
Inventory: research/audit/STRESS_SUITE_INVENTORY_2026-12-09.md.
"""

from tests._mcp_compat import tool_fn
import threading
import time

import pytest

import credence.mcp_server as ms
from credence.registry import CredenceRegistry


@pytest.fixture
def repo_cwd(tmp_path, monkeypatch):
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.chdir(repo)
    return str(repo)


# ST-4 — concurrent writes through ONE shared registry (as the MCP server does).
# Was failing on the current code too: unlocked reads raised sqlite3.InterfaceError
# and lost rows. Fixed by serialising the shared connection.
def test_st4_concurrent_shared_registry(tmp_path):
    reg = CredenceRegistry(str(tmp_path / "concurrent.db"))
    errors, ids, lock = [], [], threading.Lock()

    def worker(t):
        for i in range(25):
            try:
                cid = reg.register(f"thread{t}_constraint_{i}_{time.time()}", f"session_thread{t}")
                reg.list_uncertain(f"session_thread{t}")
                with lock:
                    ids.append(cid)
            except Exception as exc:  # pragma: no cover - asserted below
                with lock:
                    errors.append(repr(exc))

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errors == []
    assert reg._conn.execute("SELECT COUNT(*) FROM constraints").fetchone()[0] == 200
    assert len(ids) == 200


# ST-5 — persistence across close / reopen.
def test_st5_persistence(tmp_path):
    db = str(tmp_path / "p.db")
    r = CredenceRegistry(db)
    cid = r.register("timeout is maybe 30 seconds", "s")
    r.close()
    assert any(c["constraint_id"] == cid for c in CredenceRegistry(db).list_uncertain("s"))


# ST-3-E/F/I — empty, unicode and very long input do not crash registration.
def test_st3_boundary_inputs(repo_cwd):
    sid = "st3"
    tool_fn(ms.credence_reset)(sid)
    assert "constraint_id" in tool_fn(ms.credence_register)("おそらく rate limit は 50 req/min です", sid)
    assert "constraint_id" in tool_fn(ms.credence_register)("The rate limit is 50 requests per minute. " * 250, sid)
    t0 = time.perf_counter()
    tool_fn(ms.credence_autoverify)("The rate limit is 50 requests per minute. " * 250, sid)
    assert (time.perf_counter() - t0) < 2.0


# ST-7-B/C/D — degenerate inputs return valid results.
def test_st7_degenerate_inputs(repo_cwd):
    for a, b in (("", ""), ("   ", "\n\t")):
        r = tool_fn(ms.credence_diff)(a, b)
        assert r["contradiction_count"] == 0 and r["etp_version"] == "1.0"
    assert tool_fn(ms.credence_scan_ghosts)("no-such-session").get("ghost_count", 0) == 0


# ST-14-A/B/C/F — credence_diff. ST-14-C was failing on the current code:
# a value present in one text only was counted as a contradiction.
def test_st14_diff(repo_cwd):
    assert tool_fn(ms.credence_diff)("Rate limit is 50 req/min.", "Rate limit is 100 req/min.")["contradiction_count"] >= 1
    assert tool_fn(ms.credence_diff)("Rate limit is 50 req/min.", "Rate limit is 50 req/min.")["contradiction_count"] == 0
    one_sided = tool_fn(ms.credence_diff)("Rate limit is 50 req/min.", "The API has some rate limiting in place.")
    assert one_sided["contradiction_count"] == 0 and one_sided["unmatched"]
    assert tool_fn(ms.credence_diff)("hello 50 world", "hello 100 world")["etp_version"] == "1.0"


# ST-2 — full lifecycle, current contract.
def test_st2_lifecycle(repo_cwd):
    sid, new_sid, proj = "st2_sid", "st2_new", "st2_proj"
    for s in (sid, new_sid):
        tool_fn(ms.credence_reset)(s)
    c1 = tool_fn(ms.credence_register)("rate limit is maybe 50 req/min", sid, source_type="vendor_claim")
    c2 = tool_fn(ms.credence_register)("token expiry approximately 3600 seconds", sid)
    assert "constraint_id" in c1 and "constraint_id" in c2                         # ST-2-A
    gate = tool_fn(ms.credence_gate)("write_file", "write config with rate_limit=50 req/min", sid)
    # ST-2-D, contract changed: registry overlap is WARN-only (VERIFICATION_CONTRACT §4).
    assert gate["proceed"] is True and gate["warnings"]
    scan = tool_fn(ms.credence_scan)("```python\nRATE_LIMIT = 50\n```", sid, 0)
    assert "CREDENCE[" in scan["annotated_output"]                                  # ST-2-E
    assert tool_fn(ms.credence_diff)("limit 50 per min", "limit 100 per min")["contradiction_count"] >= 1  # ST-2-F
    # ST-2-G / ST-2-J, contract changed: agent-supplied evidence is only proposed.
    v = tool_fn(ms.credence_verify)(c1["constraint_id"], "confirmed: 50 req/min per vendor dashboard", sid)
    assert v["status"] == "proposed"
    assert any(c["constraint_id"] == c1["constraint_id"] for c in tool_fn(ms.credence_constraints)(sid)["constraints"])
    av = tool_fn(ms.credence_autoverify)("Actually it's verified: 3600 seconds token expiry.", sid)
    assert av["verified_count"] == 0
    snap = tool_fn(ms.credence_memory_snapshot)(sid, proj)
    assert snap.get("saved_count", snap.get("snapshotted_count", 0)) >= 1          # ST-2-H
    recall = tool_fn(ms.credence_memory_recall)(proj, new_sid)
    assert recall.get("injected_count", 0) >= 1                                     # ST-2-I
    assert tool_fn(ms.credence_session_summary)(sid)["unverified_count"] >= 1                # ST-2-K
    assert tool_fn(ms.credence_audit)(sid).get("constraint_count", 0) >= 1                   # ST-2-L


# ST-16 — memory snapshot → recall → project status, idempotent snapshot.
def test_st16_memory_round_trip(repo_cwd):
    a, b, proj = "mem_a", "mem_b", "mem_proj"
    for s in (a, b):
        tool_fn(ms.credence_reset)(s)
    for i in range(3):
        tool_fn(ms.credence_register)(f"memory constraint {i} value {200 + i} probably", a)
    snap = tool_fn(ms.credence_memory_snapshot)(a, proj)
    assert snap.get("saved_count", snap.get("snapshotted_count", 0)) == 3
    recall = tool_fn(ms.credence_memory_recall)(proj, b)
    assert recall.get("injected_count", 0) == 3 and len(recall.get("system_block", "")) > 10
    assert tool_fn(ms.credence_constraints)(b)["count"] >= 3
    ps = tool_fn(ms.credence_project_status)(proj)
    assert ps["epistemic_debt"] >= 3
    tool_fn(ms.credence_memory_snapshot)(a, proj)
    assert tool_fn(ms.credence_project_status)(proj)["total_constraints"] == ps["total_constraints"]
