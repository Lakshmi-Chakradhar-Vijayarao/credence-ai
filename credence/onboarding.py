"""Consent-based integration with Claude Code: init, remove, integration health.

Credence owns only entries whose command runs one of its hook modules
(credence.observer / credence.hooks / credence.post_hook, or the credence-gate
binary) and the "credence" MCP server entry. Everything else in the user's
configuration is left exactly as found.

Files touched (project scope, inside the repository):
  .claude/settings.json   hooks
  .mcp.json               MCP server entry
  .git/info/exclude       local ignore line for the registry database
Each existing file is backed up to <file>.credence-backup-<timestamp> before a write.
"""
from __future__ import annotations

import difflib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

HOOK_MODULES = {
    "UserPromptSubmit": "credence.observer",
    "PreToolUse": "credence.hooks",
    "PostToolUse": "credence.post_hook",
}
HOOK_MATCHERS = {
    "UserPromptSubmit": None,
    "PreToolUse": "Write|Edit|MultiEdit|NotebookEdit|Bash",
    "PostToolUse": "Write|Edit|MultiEdit|Bash",
}
HOOK_LABELS = {
    "UserPromptSubmit": ("observer", "Observer hook (assumptions)"),
    "PreToolUse": ("pre_hook", "Pre-action hook (enforcement)"),
    "PostToolUse": ("post_hook", "Post-action hook (checks)"),
}
_OWNED_MARKERS = ("credence.observer", "credence.hooks", "credence.post_hook", "credence-gate")
REGISTRY_FILE = "epistemic_registry.db"
OBSERVED_WINDOW_S = 7 * 86400


class ConfigError(Exception):
    """An existing configuration file cannot be safely modified."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def repo_root(path: str) -> Optional[str]:
    try:
        r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path,
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dir(root: str) -> Optional[str]:
    try:
        r = subprocess.run(["git", "rev-parse", "--absolute-git-dir"], cwd=root,
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            text = f.read()
    except OSError as e:
        raise ConfigError(f"{path}: cannot read ({e})") from e
    if not text.strip():
        return {}
    try:
        data = json.loads(text)
    except ValueError as e:
        raise ConfigError(f"{path}: not valid JSON ({e}). Fix or move it aside; Credence will not overwrite it.") from e
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level is not a JSON object; Credence will not overwrite it.")
    return data


def _dump(data: dict) -> str:
    return json.dumps(data, indent=2) + "\n"


def is_owned_command(cmd: str) -> bool:
    return any(m in cmd for m in _OWNED_MARKERS)


def _hook_command(module: str, python: str) -> str:
    return f'"{python}" -m {module}' if " " in python else f"{python} -m {module}"


def _command_python(cmd: str) -> Optional[str]:
    """Interpreter path at the start of a hook command, if any."""
    cmd = cmd.strip()
    if cmd.startswith('"'):
        end = cmd.find('"', 1)
        return cmd[1:end] if end > 0 else None
    first = cmd.split()[0] if cmd.split() else ""
    return first or None


def interpreter_ok(python: Optional[str]) -> tuple[bool, str]:
    """Can this interpreter import credence? Resolves bare names on PATH."""
    if not python:
        return False, "no interpreter in command"
    exe = python if os.path.isabs(python) else shutil.which(python)
    if not exe or not os.path.exists(exe):
        return False, f"interpreter not found: {python}"
    try:
        r = subprocess.run([exe, "-c", "import credence"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"interpreter failed: {e}"
    if r.returncode != 0:
        return False, f"{python} cannot import credence"
    return True, exe


def owned_commands(settings: dict, event: str) -> list[str]:
    out = []
    for group in (settings.get("hooks") or {}).get(event, []) or []:
        if not isinstance(group, dict):
            continue
        for h in group.get("hooks", []) or []:
            cmd = h.get("command", "") if isinstance(h, dict) else ""
            if cmd and is_owned_command(cmd):
                out.append(cmd)
    return out


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------

@dataclass
class FileChange:
    path: str
    before: Optional[str]          # None = file does not exist
    after: str
    description: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return self.before != self.after

    def diff(self, root: str) -> str:
        try:
            rel = os.path.relpath(self.path, root)
        except ValueError:   # Windows: e.g. user settings on C: and the repository on D:
            rel = self.path
        a = (self.before or "").splitlines(keepends=True)
        b = self.after.splitlines(keepends=True)
        return "".join(difflib.unified_diff(a, b, f"a/{rel}" if self.before is not None else "/dev/null",
                                            f"b/{rel}"))


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read()
    except FileNotFoundError:
        return None


def plan_init(root: str, python: Optional[str] = None) -> tuple[list[FileChange], list[str]]:
    """Changes needed to integrate Credence. Returns (changes, notes)."""
    python = python or sys.executable
    notes: list[str] = []
    changes: list[FileChange] = []

    settings_path = os.path.join(root, ".claude", "settings.json")
    before = _read_text(settings_path)
    settings = _load_json(settings_path)
    new = json.loads(json.dumps(settings))
    hooks = new.setdefault("hooks", {})
    if not isinstance(hooks, dict):
        raise ConfigError(f"{settings_path}: \"hooks\" is not an object; Credence will not overwrite it.")
    desc = []
    for event, module in HOOK_MODULES.items():
        groups = hooks.setdefault(event, [])
        if not isinstance(groups, list):
            raise ConfigError(f"{settings_path}: hooks.{event} is not a list; Credence will not overwrite it.")
        want = _hook_command(module, python)
        existing = owned_commands(new, event)
        label = HOOK_LABELS[event][1]
        if existing:
            ok, why = interpreter_ok(_command_python(existing[0]))
            if ok:
                # Upgrade the matcher of Credence's own group (e.g. 1.3.2 adds Bash to
                # PostToolUse). A group shared with other hooks is never changed.
                want_m = HOOK_MATCHERS[event]
                updated = False
                for g in groups:
                    hs = [h for h in (g.get("hooks", []) or []) if isinstance(h, dict)]
                    if not any(is_owned_command(h.get("command", "")) for h in hs):
                        continue
                    if not want_m or g.get("matcher") == want_m:
                        continue
                    if all(is_owned_command(h.get("command", "")) for h in hs):
                        g["matcher"] = want_m
                        desc.append(f"{label}: update matcher to \"{want_m}\"")
                        updated = True
                    else:
                        notes.append(f"{label}: matcher is \"{g.get('matcher')}\"; expected \"{want_m}\" "
                                     f"(group is shared with other hooks, so not changed)")
                if not updated:
                    notes.append(f"{label}: already configured")
                continue
            # Repair Credence's own broken entry in place; never touch others.
            for g in groups:
                for h in g.get("hooks", []) or []:
                    if isinstance(h, dict) and is_owned_command(h.get("command", "")):
                        h["command"] = want
            desc.append(f"{label}: repair existing Credence hook ({why})")
            continue
        entry = {"hooks": [{"type": "command", "command": want, "timeout": 30}]}
        if HOOK_MATCHERS[event]:
            entry = {"matcher": HOOK_MATCHERS[event], **entry}
        groups.append(entry)
        desc.append(f"{label}: add {event} hook → {module}")
    after = _dump(new)
    if desc or before is None:
        changes.append(FileChange(settings_path, before, after if (desc or before is None) else before, desc))

    mcp_path = os.path.join(root, ".mcp.json")
    mbefore = _read_text(mcp_path)
    mcp = _load_json(mcp_path)
    servers = mcp.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ConfigError(f"{mcp_path}: \"mcpServers\" is not an object; Credence will not overwrite it.")
    if "credence" in servers:
        notes.append("Recall project knowledge (MCP server): already configured")
    else:
        servers["credence"] = {"command": python, "args": ["-m", "credence", "server"]}
        changes.append(FileChange(mcp_path, mbefore, _dump(mcp),
                                  ["Recall project knowledge: add MCP server \"credence\" (.mcp.json)"]))

    gd = _git_dir(root)
    if gd:
        ex_path = os.path.join(gd, "info", "exclude")
        ex_before = _read_text(ex_path)
        lines = (ex_before or "").splitlines()
        if REGISTRY_FILE not in lines and f"/{REGISTRY_FILE}" not in lines:
            add = (ex_before or "")
            if add and not add.endswith("\n"):
                add += "\n"
            add += f"/{REGISTRY_FILE}\n"
            changes.append(FileChange(ex_path, ex_before, add,
                                      [f"Keep the local registry out of git: add /{REGISTRY_FILE} to .git/info/exclude (local only, not committed)"]))
    return [c for c in changes if c.changed], notes


def plan_remove(root: str) -> list[FileChange]:
    changes: list[FileChange] = []
    settings_path = os.path.join(root, ".claude", "settings.json")
    before = _read_text(settings_path)
    if before is not None:
        settings = _load_json(settings_path)
        new = json.loads(json.dumps(settings))
        hooks = new.get("hooks")
        desc = []
        if isinstance(hooks, dict):
            for event in list(hooks):
                groups = hooks[event]
                if not isinstance(groups, list):
                    continue
                kept_groups = []
                for g in groups:
                    if not isinstance(g, dict):
                        kept_groups.append(g)
                        continue
                    hs = g.get("hooks", []) or []
                    keep = [h for h in hs if not (isinstance(h, dict) and is_owned_command(h.get("command", "")))]
                    if len(keep) != len(hs):
                        desc.append(f"remove Credence {event} hook")
                    if keep:
                        kept_groups.append({**g, "hooks": keep})
                    elif not hs:
                        kept_groups.append(g)
                if kept_groups:
                    hooks[event] = kept_groups
                else:
                    del hooks[event]
            if not hooks:
                del new["hooks"]
        if desc:
            changes.append(FileChange(settings_path, before, _dump(new), desc))
    mcp_path = os.path.join(root, ".mcp.json")
    mbefore = _read_text(mcp_path)
    if mbefore is not None:
        mcp = _load_json(mcp_path)
        servers = mcp.get("mcpServers")
        if isinstance(servers, dict) and "credence" in servers:
            del servers["credence"]
            changes.append(FileChange(mcp_path, mbefore, _dump(mcp), ["remove MCP server \"credence\""]))
    return [c for c in changes if c.changed]


def apply(changes: list[FileChange]) -> list[str]:
    """Write changes atomically, backing up each existing file first. Returns backup paths."""
    ts = time.strftime("%Y%m%d-%H%M%S")
    backups = []
    for c in changes:
        os.makedirs(os.path.dirname(c.path), exist_ok=True)
        if c.before is not None:
            bk = f"{c.path}.credence-backup-{ts}"
            shutil.copy2(c.path, bk)
            backups.append(bk)
        tmp = c.path + ".credence-tmp"
        with open(tmp, "w") as f:
            f.write(c.after)
        os.replace(tmp, c.path)
    return backups


def ensure_registry(root: str) -> str:
    """Create the project registry so the observer has somewhere to write."""
    from credence._resolve import resolve_db_path
    from credence.registry import CredenceRegistry
    path = resolve_db_path({"cwd": root})
    if not os.path.exists(path):
        CredenceRegistry(path).close()
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


# ---------------------------------------------------------------------------
# integration health
# ---------------------------------------------------------------------------

@dataclass
class Component:
    key: str            # observer | pre_hook | post_hook | mcp
    label: str
    state: str          # observed | unconfirmed | degraded | inactive | unsupported
    detail: str = ""


def integration_state(root: str) -> dict:
    """Configured vs observed, per component. Never infers protection from config alone."""
    from credence import heartbeat
    result: dict = {"components": [], "errors": [], "settings_files": []}
    beats = heartbeat.read(root)
    settings: dict = {}
    for name in ("settings.json", "settings.local.json"):
        p = os.path.join(root, ".claude", name)
        if os.path.exists(p):
            result["settings_files"].append(p)
            try:
                s = _load_json(p)
                for ev, groups in (s.get("hooks") or {}).items():
                    settings.setdefault("hooks", {}).setdefault(ev, []).extend(groups if isinstance(groups, list) else [])
            except ConfigError as e:
                result["errors"].append(str(e))
    for event, (key, label) in HOOK_LABELS.items():
        cmds = owned_commands(settings, event)
        if not cmds:
            result["components"].append(Component(key, label, "inactive", "not configured"))
            continue
        ok, why = interpreter_ok(_command_python(cmds[0]))
        if not ok:
            result["components"].append(Component(key, label, "degraded", why))
            continue
        b = beats.get(key) or {}
        age = heartbeat.age_seconds(b.get("last_run")) if b else None
        if b and b.get("status") != "ok":
            result["components"].append(Component(key, label, "degraded",
                                                  f"last run {heartbeat.describe_age(age)} reported: {b.get('detail','')}"))
        elif age is not None and age <= OBSERVED_WINDOW_S:
            result["components"].append(Component(key, label, "observed", f"last run {heartbeat.describe_age(age)}"))
        else:
            result["components"].append(Component(key, label, "unconfirmed",
                                                  "no run seen yet — start an agent session in this repo" if age is None
                                                  else f"last run {heartbeat.describe_age(age)}"))
    mcp_cfg = None
    for p in (os.path.join(root, ".mcp.json"),):
        try:
            servers = _load_json(p).get("mcpServers") or {}
            if "credence" in servers:
                mcp_cfg = servers["credence"]
        except ConfigError as e:
            result["errors"].append(str(e))
    if mcp_cfg is None:
        result["components"].append(Component("mcp", "MCP server (recall)", "inactive", "not configured"))
    else:
        cmd = mcp_cfg.get("command", "") if isinstance(mcp_cfg, dict) else ""
        if cmd and (os.path.isabs(cmd) and not os.path.exists(cmd)):
            result["components"].append(Component("mcp", "MCP server (recall)", "degraded", f"command not found: {cmd}"))
        else:
            result["components"].append(Component("mcp", "MCP server (recall)", "unconfirmed",
                                                  "configured in .mcp.json; the agent calls it voluntarily"))
    result["inactive_events"] = beats.get("inactive_events", [])[-5:]
    pre = next(c for c in result["components"] if c.key == "pre_hook")
    if pre.state == "observed":
        overall = "ACTIVE"
    elif pre.state == "unconfirmed":
        overall = "CONFIGURED — not yet observed"
    elif pre.state == "degraded":
        overall = "DEGRADED"
    else:
        overall = "INACTIVE"
    result["overall"] = overall
    return result
