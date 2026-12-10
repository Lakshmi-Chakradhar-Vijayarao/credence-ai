"""The MCP server over the stdio transport, as Claude Code runs it.

Uses only the public `mcp` client SDK (a dependency of every fastmcp release)
and a separate server process, so it does not depend on fastmcp internals.
Runs in a temporary HOME, database and git repository.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_TOOLS = {
    "credence_register", "credence_verify", "credence_constraints",
    "credence_gate", "credence_autoverify", "credence_scan",
    "credence_self_probe", "credence_memory_snapshot", "credence_memory_recall",
}


def _payload(result) -> dict:
    # mcp 1.x names the flag isError; mcp 2.x names it is_error.
    flag = getattr(result, "is_error", None)
    if flag is None:
        flag = getattr(result, "isError")
    assert not flag, result
    text = "".join(getattr(c, "text", "") for c in result.content)
    return json.loads(text)


async def _session_run(params: StdioServerParameters) -> dict:
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            reg = _payload(await session.call_tool("credence_register", {
                "content": "Vendor says the rate limit is 50 req/min",
                "session_id": "stdio_s1",
                "source_type": "vendor_claim",
            }))
            listed = _payload(await session.call_tool(
                "credence_constraints", {"session_id": "stdio_s1"}))
            gate = _payload(await session.call_tool("credence_gate", {
                "tool_name": "Write",
                "arguments_summary": "write rate limit config",
                "session_id": "stdio_s1",
            }))
            return {"names": names, "reg": reg, "listed": listed, "gate": gate}


def test_stdio_server_lists_and_calls_tools(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)

    env = {k: v for k, v in os.environ.items()
           if not k.startswith("CREDENCE_")}
    env.update({
        "HOME": str(home),
        "PYTHONPATH": str(REPO_ROOT),
        "CREDENCE_DB_PATH": str(tmp_path / "stdio.db"),
    })
    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", "from credence.mcp_server import main; main()"],
        env=env,
        cwd=str(repo),
    )

    out = asyncio.run(asyncio.wait_for(_session_run(params), timeout=60))

    assert EXPECTED_TOOLS <= out["names"], EXPECTED_TOOLS - out["names"]
    assert "rate limit" in json.dumps(out["listed"])
    assert "proceed" in out["gate"]
