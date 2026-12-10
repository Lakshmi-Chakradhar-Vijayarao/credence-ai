"""Test-only access to the plain function behind an ``@mcp.tool()`` object.

fastmcp 1.x, 3.x and 4.x return the decorated function itself; fastmcp 2.x
returns a ``FunctionTool`` whose public ``fn`` field holds that function. Tests
call tools directly, so they go through ``tool_fn`` to work on every line.
Production code is unaffected.
"""
from __future__ import annotations

from typing import Any, Callable


def tool_fn(tool: Any) -> Callable[..., Any]:
    fn = getattr(tool, "fn", tool)
    if not callable(fn):
        raise TypeError(f"not a callable MCP tool: {tool!r}")
    return fn
