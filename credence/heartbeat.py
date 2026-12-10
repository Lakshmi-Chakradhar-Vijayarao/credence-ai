"""Hook execution heartbeats, so `credence doctor` can report observed execution
rather than inferring protection from configuration alone.

One small JSON file per project: <CREDENCE_HOME>/projects/<project-id>/integration.json
  {"observer": {"last_run": ts, "status": "ok"|"inactive", "detail": "..."},
   "pre_hook": {...}, "post_hook": {...}, "inactive_events": [{ts, hook, detail}, ...]}
Writes are best-effort and never raise.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile

HOOKS = ("observer", "pre_hook", "post_hook")
_MAX_EVENTS = 20


def _path(cwd: str | None) -> str:
    from credence._resolve import credence_home, resolve_scope_id
    return str(credence_home() / "projects" / resolve_scope_id(cwd) / "integration.json")


def read(cwd: str | None) -> dict:
    try:
        with open(_path(cwd)) as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def record(hook: str, cwd: str | None, status: str = "ok", detail: str = "") -> None:
    if os.environ.get("CREDENCE_NO_HEARTBEAT"):
        return
    try:
        path = _path(cwd)
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        data = read(cwd)
        ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        data[hook] = {"last_run": ts, "status": status, "detail": detail[:200]}
        if status != "ok":
            ev = data.setdefault("inactive_events", [])
            ev.append({"ts": ts, "hook": hook, "detail": detail[:200]})
            data["inactive_events"] = ev[-_MAX_EVENTS:]
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".integration.")
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except Exception:
        pass


def age_seconds(ts: str) -> float | None:
    try:
        t = _dt.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)
        return (_dt.datetime.now(_dt.timezone.utc) - t).total_seconds()
    except (TypeError, ValueError):
        return None


def describe_age(seconds: float | None) -> str:
    if seconds is None:
        return "unknown time"
    if seconds < 90:
        return "just now"
    if seconds < 5400:
        return f"{int(seconds // 60)} min ago"
    if seconds < 172800:
        return f"{int(seconds // 3600)} h ago"
    return f"{int(seconds // 86400)} days ago"
