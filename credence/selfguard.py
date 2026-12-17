"""
credence/selfguard.py
=====================
Flags agent tool calls that would change Credence's own state:

  - <repo>/.credence/            (requirements, local state)
  - the Credence home            (CREDENCE_HOME, else ~/.credence: approved snapshots, knowledge, events)

Claude Code itself protects .claude/ (writes there prompt the user in normal permission
modes), so the hooks settings are left to the harness rather than blocked here.

Write / Edit / MultiEdit / NotebookEdit are judged by their target path. Bash is judged by
a pattern check on the command text: redirections (> >>), tee, sed -i, rm, mv, cp (its
destination only), truncate, git clean -x, and PowerShell's Set-Content family; deleting a
directory that contains the state counts too. It is not a sandbox: a script, an interpreter
one-liner or an unusual tool can still write these paths. For OS-level enforcement use
Claude Code's permission deny rules and Bash sandbox (`credence doctor` shows the snippet).

Mode (CREDENCE_SELFGUARD): "warn" (default) tells the agent and logs a would-be block;
"block" denies the call; "off" disables the check. CREDENCE_ALLOW_STATE_WRITES=1 is the
same as "off".
"""
from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import Optional

_SEPARATORS = re.compile(r"&&|\|\||[;|\n&]")
_REDIRECT = re.compile(r"(?:^|[^<>&0-9])(?:[0-9]?>>?|&>>?)\s*(\"[^\"]*\"|'[^']*'|[^\s;&|<>]+)")
_ALL_ARG_WRITERS = {"rm", "mv", "truncate", "tee", "unlink", "shred", "chmod", "chown", "touch",
                    "del", "erase", "rename", "ren",
                    "set-content", "add-content", "out-file", "remove-item", "move-item",
                    "rename-item", "clear-content", "new-item"}
_LAST_ARG_WRITERS = {"cp", "copy-item", "ln", "install", "rsync"}
# Commands that remove their arguments: deleting a parent directory removes what it contains.
_DELETERS = {"rm", "mv", "del", "erase", "remove-item", "move-item", "rename", "ren", "rename-item"}


def _without_heredoc_bodies(command: str) -> str:
    kept, terminator = [], None
    for line in command.split("\n"):
        if terminator is not None:
            if line.strip() == terminator:
                terminator = None
            continue
        kept.append(line)
        m = re.search(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1", line)
        if m:
            terminator = m.group(2)
    return "\n".join(kept)


def _without_quoted_prose(command: str) -> str:
    """Quoted strings with whitespace become empty; shell operators inside other quoted
    strings are neutralised (a quoted '>' is text, not a redirect)."""
    def repl(m: re.Match) -> str:
        q = m.group(0)
        return '""' if re.search(r"\s", q) else re.sub(r"[<>|;&]", "_", q)
    return re.sub(r"\"(?:[^\"\\]|\\.)*\"|'[^']*'", repl, command)


def _split(segment: str) -> list[str]:
    """Shell words of one simple command. On Windows, backslashes are path separators, not
    escapes, so POSIX splitting would mangle C:\\Users\\... paths."""
    try:
        if os.name == "nt":
            return [w[1:-1] if len(w) > 1 and w[0] == w[-1] and w[0] in "\"'" else w
                    for w in shlex.split(segment, posix=False)]
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


def bash_write_targets(command: str) -> list[str]:
    """Paths a shell command would write, as far as the command text shows."""
    text = _without_quoted_prose(_without_heredoc_bodies(command))
    targets: list[str] = [m.group(1).strip("\"'") for m in _REDIRECT.finditer(text)]
    for segment in _SEPARATORS.split(text):
        seg = _REDIRECT.sub(" ", segment)
        tokens = _split(seg)
        while tokens and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[0]):
            tokens = tokens[1:]            # leading VAR=value assignments
        while tokens and tokens[0] in ("sudo", "command", "env", "nohup", "time"):
            tokens = tokens[1:]
        if not tokens:
            continue
        cmd = os.path.basename(tokens[0]).lower()
        args = [t for t in tokens[1:] if not t.startswith("-")]
        if cmd == "git" and len(tokens) > 1 and tokens[1] == "clean" and any(
                re.fullmatch(r"-[a-zA-Z]*[xX][a-zA-Z]*", x) for x in tokens[2:]):
            targets.append(".credence")   # -x / -X also deletes ignored files such as .credence/
        elif cmd == "sed":
            if any(t == "-i" or re.fullmatch(r"-[a-zA-Z]*i[a-zA-Z]*|--in-place(=.*)?|-i.+", t)
                   for t in tokens[1:]):
                targets.extend(args[1:] if args else [])
        elif cmd in _ALL_ARG_WRITERS:
            targets.extend(("\0" + x) if cmd in _DELETERS else x for x in args)
        elif cmd in _LAST_ARG_WRITERS and args:
            targets.append(args[-1])
    return [t for t in targets if t]


def _resolve(path: str, cwd: str) -> Path:
    p = os.path.expandvars(os.path.expanduser(path))
    if not os.path.isabs(p):
        p = os.path.join(cwd, p)
    return Path(os.path.normpath(p))


def _within(p: Path, root: Path) -> bool:
    """True when p is root or inside it. Case-insensitive where the OS is (Windows)."""
    a = os.path.normcase(os.path.normpath(str(p)))
    r = os.path.normcase(os.path.normpath(str(root)))
    return a == r or a.startswith(r.rstrip("\\/") + os.sep)


def protected_reason(path: str, cwd: str, repo_path: str, deletes: bool = False) -> Optional[str]:
    """What the path is, if it is Credence state; else None.
    With ``deletes`` (rm, mv, ...), a directory that *contains* protected state counts too
    (`rm -rf ~` removes the Credence home)."""
    from credence._resolve import credence_home
    p = _resolve(path, cwd)
    home = Path(os.path.normpath(os.path.expanduser(str(credence_home()))))
    if deletes:
        repo = Path(os.path.normpath(repo_path))
        for protected, what in ((home, f"a directory containing Credence's per-user state ({home})"),
                                (repo / ".credence", "a directory containing Credence's project state")):
            if not _within(p, protected) and _within(protected, p):
                return what
    if _within(p, home):
        return f"Credence's per-user state ({home})"
    if _within(p, Path(os.path.normpath(repo_path)) / ".credence"):
        return "Credence's project state (.credence/)"
    return None


def mode() -> str:
    """warn (default), block or off."""
    if os.environ.get("CREDENCE_ALLOW_STATE_WRITES") == "1":
        return "off"
    m = os.environ.get("CREDENCE_SELFGUARD", "warn").strip().lower()
    return m if m in ("warn", "block", "off") else "warn"


def check_tool_call(tool_name: str, tool_input: dict, cwd: str, repo_path: str) -> Optional[str]:
    """Reason a tool call would change Credence's state, else None (also None when off)."""
    if mode() == "off":
        return None
    if not isinstance(tool_input, dict):
        return None
    tool = tool_name.lower()
    if tool in ("write", "edit", "multiedit", "notebookedit"):
        path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
        if isinstance(path, str) and path:
            what = protected_reason(path, cwd, repo_path)
            if what:
                return f"{tool_name} would change {what}."
        return None
    if tool == "bash":
        command = tool_input.get("command", "")
        if not isinstance(command, str) or not command:
            return None
        for target in bash_write_targets(command):
            deletes = target.startswith("\0")
            target = target.lstrip("\0")
            what = protected_reason(target, cwd, repo_path, deletes=deletes)
            if what:
                return f"this command would write to {what} (target: {target})."
    return None
