"""
credence/evaluator.py
======================
Unified pre/post-action evaluator.

Called by all three enforcement paths (MCP gate, Python hook, CLI) to
evaluate proposed content against trusted requirements before and after
tool execution.

VERIFICATION_CONTRACT §4 enforcement policy:
  BLOCK:  CONTRADICTED  + is_enforced_requirement=True
  WARN:   CONTRADICTED  + is_enforced_requirement=False
  WARN:   UNVERIFIED    + is_enforced_requirement=True
  ALLOW:  everything else (record only)

Registry word-overlap without a formal requirement produces WARN-only
(additionalContext), never BLOCK. Formal requirement contradiction on an
enforced requirement is the only condition that produces BLOCK.

Public API:
    reconstruct_edit_content(file_path, old_string, new_string, replace_all)
                                                       → str | None
    evaluate_proposed_content(file_path, proposed_text, repo_path)
                                                       → list[ActionReceipt]
    evaluate_action(phase, tool_name, payload, session_id, repo_path)
                                                       → list[ActionReceipt]
    format_receipt(receipt)                            → str
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class ActionReceipt:
    """Result of evaluating a single requirement against proposed content."""
    phase: str               # "pre-action" | "post-action"
    requirement_id: str
    requirement_text: str
    verdict: str             # VerificationStatus value as string
    action: str              # "BLOCK" | "WARN" | "ALLOW" | "RECORD"
    file_path: Optional[str]
    found_key: Optional[str]
    found_value: Optional[float]
    claimed_value: Optional[float]
    evidence_path: Optional[str]
    scope_note: str = ""
    constraint_id: Optional[str] = None  # registry constraint ID if applicable


def reconstruct_edit_content(
    file_path: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
) -> Optional[str]:
    """
    Reconstruct the file content that will result from an Edit operation.

    Returns the resulting text, or None when the edit cannot be applied
    unambiguously (old_string absent, or multiple occurrences without
    replace_all=True).  Callers must treat None as "unevaluable" and
    skip enforcement rather than guessing.
    """
    try:
        with open(file_path, encoding="utf-8", errors="replace") as f:
            current = f.read()
    except OSError:
        return None

    count = current.count(old_string)
    if count == 0:
        return None
    if count > 1 and not replace_all:
        return None  # ambiguous — do not guess

    return current.replace(old_string, new_string) if replace_all else current.replace(old_string, new_string, 1)


def _parse_proposed_text(file_path: str, proposed_text: str):
    """
    Parse proposed file content into a synthetic ConfigFile.

    Returns a ConfigFile-like object (path, format, numeric_values) if the
    content is parseable YAML / TOML / JSON, else None.  The returned object
    has the same interface as credence.inspect.ConfigFile and can be passed
    directly to _resolve_config_key.
    """
    from credence.inspect import ConfigFile, _flatten_dict

    ext = os.path.splitext(file_path)[1].lower()
    numerics: dict[str, float] = {}

    if ext in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
            data = yaml.safe_load(proposed_text)
            if isinstance(data, dict):
                _flatten_dict(data, "", numerics)
                return ConfigFile(path=file_path, format="yaml", numeric_values=numerics)
        except Exception:
            pass

    elif ext == ".toml":
        try:
            try:
                import tomllib
            except ImportError:
                import tomli as tomllib  # type: ignore
            import io
            data = tomllib.load(io.BytesIO(proposed_text.encode()))
            if isinstance(data, dict):
                _flatten_dict(data, "", numerics)
                return ConfigFile(path=file_path, format="toml", numeric_values=numerics)
        except Exception:
            pass

    elif ext == ".json":
        try:
            import json
            data = json.loads(proposed_text)
            if isinstance(data, dict):
                _flatten_dict(data, "", numerics)
                return ConfigFile(path=file_path, format="json", numeric_values=numerics)
        except Exception:
            pass

    return None


# ---------------------------------------------------------------------------
# Enforcement boundary (bounded integrity repair, 2026-12-09)
#
# A *protected file* is one named by an enforced numeric requirement in an
# approved (or recovered) snapshot. For a protected file, every situation in
# which Credence cannot evaluate the change produces an explicit BLOCK receipt
# with verdict UNEVALUABLE, never a silent allow:
#   - proposed content does not parse, or contains duplicate keys;
#   - the enforced key holds a value that is not a plain number ("60s", true);
#   - the requirement's own bound is not a number;
#   - an Edit / MultiEdit cannot be reconstructed;
#   - a Bash command or NotebookEdit names the protected file (not interpreted);
#   - the evaluator itself raises (evaluate_action_safe).
# Files no approved enforced requirement names keep the advisory behaviour.
# ---------------------------------------------------------------------------

UNEVALUABLE = "UNEVALUABLE"
_NUMERIC_TYPES = ("numeric_max", "numeric_min", "numeric_exact")


class _DuplicateKey(ValueError):
    pass


def _yaml_load_strict(text: str):
    import yaml  # type: ignore

    class _StrictLoader(yaml.SafeLoader):
        pass

    def _construct_mapping(loader, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            k = loader.construct_object(key_node, deep=deep)
            if k in seen:
                raise _DuplicateKey(f"duplicate key '{k}'")
            seen.add(k)
        return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)

    _StrictLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
    return yaml.load(text, Loader=_StrictLoader)  # noqa: S506 (SafeLoader subclass)


def _json_load_strict(text: str):
    import json

    def _pairs(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise _DuplicateKey(f"duplicate key '{k}'")
            d[k] = v
        return d
    return json.loads(text, object_pairs_hook=_pairs)


def _flatten_scalars(obj, prefix: str, out: dict, depth: int = 0) -> None:
    """Like inspect._flatten_dict, but keeps every leaf (strings, bools, None),
    so a key whose value is not numeric is seen as present, not absent."""
    if depth > 6:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten_scalars(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
    elif isinstance(obj, list):
        for i, item in enumerate(obj[:10]):
            _flatten_scalars(item, f"{prefix}[{i}]", out, depth + 1)
    else:
        out[prefix] = obj


def _parse_config_strict(file_path: str, text: str):
    """Return (scalars, error). scalars is None when the content cannot be evaluated."""
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext in (".yaml", ".yml"):
            data = _yaml_load_strict(text)
        elif ext == ".toml":
            try:
                import tomllib
            except ImportError:
                import tomli as tomllib  # type: ignore
            data = tomllib.loads(text)
        elif ext == ".json":
            data = _json_load_strict(text)
        else:
            return None, f"file type '{ext or '(none)'}' is not a supported config format"
    except _DuplicateKey as e:
        return None, f"{e} (parsers disagree on which value applies)"
    except Exception as e:  # syntax error of any parser
        return None, f"content does not parse as {ext.lstrip('.').upper()}: {type(e).__name__}"
    if data is None:
        data = {}
    if not isinstance(data, dict):
        return None, "top level of the document is not a mapping"
    out: dict = {}
    _flatten_scalars(data, "", out)
    return out, None


_PLAIN_NUMBER_RE = __import__("re").compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


def _as_number(raw) -> Optional[float]:
    """A plain number, or a string holding only a plain number. Anything else
    (unit suffixes, bools, None, lists) is None: not evaluable, never guessed."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str) and _PLAIN_NUMBER_RE.match(raw.strip()):
        return float(raw.strip())
    return None


def _file_matches(file_path: str, target_file: str) -> bool:
    return bool(target_file) and (
        file_path.endswith(target_file)
        or os.path.basename(file_path) == os.path.basename(target_file))


def _trusted(repo_path: str):
    from credence.integrity import _load_requirements_trusted
    return _load_requirements_trusted(repo_path)


def _is_trusted_state(trusted) -> bool:
    from credence.integrity import TrustState
    return trusted.trust_state in (TrustState.APPROVED, TrustState.RECOVERED)


def opted_in(repo_path: str) -> bool:
    """True when this repository has an approved snapshot file (`credence approve`
    was run here; other components create the per-project directory, so only the
    file counts). Fail-closed behaviour applies only to opted-in repositories, so a
    malformed requirements.json in a repository that never approved anything stays
    advisory. os.path.* never raises: an unreadable Credence home reads as not opted in
    (enforcement is then reported inactive, not silently assumed)."""
    try:
        from credence.integrity import approved_path
        p = approved_path(repo_path)
    except Exception:
        return False
    return os.path.lexists(str(p))


def _integrity_receipts(repo_path: str, file_path: Optional[str], for_file: bool) -> list:
    """INTEGRITY_ERROR: BLOCK in an opted-in repository; elsewhere a WARN for file
    writes and nothing for Bash / NotebookEdit (requirements there are advisory)."""
    if opted_in(repo_path):
        return [_integrity_block(file_path)]
    if not for_file:
        return []
    r = _integrity_block(file_path)
    r.action = "WARN"
    r.scope_note = ("requirements.json cannot be read, and no approved snapshot exists for this "
                    "repository, so requirements are advisory here. Fix the file or run "
                    "`credence approve`.")
    return [r]


def protected_requirements(repo_path: str, trusted=None) -> list[dict]:
    """Enforced numeric requirements with an explicit file, from a trusted snapshot."""
    trusted = trusted or _trusted(repo_path)
    if not _is_trusted_state(trusted):
        return []
    return [r for r in trusted.requirements
            if r.get("check_type") in _NUMERIC_TYPES and r.get("enforced")
            and r.get("file") and not r.get("retired")]


def _unevaluable(req: Optional[dict], file_path: Optional[str], why: str,
                 enforced: bool = True) -> ActionReceipt:
    return ActionReceipt(
        phase="pre-action",
        requirement_id=(req or {}).get("id", "evaluation"),
        requirement_text=(req or {}).get("text", ""),
        verdict=UNEVALUABLE,
        action="BLOCK" if enforced else "WARN",
        file_path=file_path,
        found_key=(req or {}).get("key"),
        found_value=None,
        claimed_value=None,
        evidence_path=None,
        scope_note=f"Credence could not evaluate this change: {why}. "
                   + ("Not assuming compliance." if enforced else "Advisory only."),
    )


def _integrity_block(file_path: Optional[str]) -> ActionReceipt:
    from credence.verifier import VerificationStatus
    return ActionReceipt(
        phase="pre-action",
        requirement_id="integrity-error",
        requirement_text="Requirements integrity check failed",
        verdict=VerificationStatus.INTEGRITY_ERROR.value,
        action="BLOCK",
        file_path=file_path,
        found_key=None, found_value=None, claimed_value=None, evidence_path=None,
        scope_note=(
            "The requirements snapshot cannot be loaded or has been tampered with. "
            "Blocking to prevent bypass. Run `credence approve` to re-establish a "
            "trusted snapshot."
        ),
    )


def evaluate_proposed_content(
    file_path: str,
    proposed_text: str,
    repo_path: str,
) -> list[ActionReceipt]:
    """Check proposed file content against trusted numeric requirements.

    See the enforcement-boundary note above: for a protected file, content that
    cannot be evaluated yields a BLOCK receipt (verdict UNEVALUABLE). Every
    path that matches the enforced key is checked; any violation is
    CONTRADICTED. A key absent from the content is not evaluated (no receipt).
    An INTEGRITY_ERROR snapshot yields a single BLOCK receipt.
    """
    from credence.integrity import TrustState
    from credence.inspect import ConfigFile, _resolve_config_key
    from credence.verifier import VerificationStatus, enforcement_action

    trusted = _trusted(repo_path)
    if trusted.trust_state == TrustState.INTEGRITY_ERROR:
        return _integrity_receipts(repo_path, file_path, for_file=True)
    if not trusted.requirements:
        return []

    applicable = [r for r in trusted.requirements
                  if r.get("check_type") in _NUMERIC_TYPES and not r.get("retired")
                  and (not r.get("file") or _file_matches(file_path, r.get("file", "")))]
    if not applicable:
        return []
    trusted_state = _is_trusted_state(trusted)
    protected = [r for r in applicable
                 if r.get("file") and r.get("enforced") and trusted_state]

    scalars, err = _parse_config_strict(file_path, proposed_text)
    if scalars is None:
        return [_unevaluable(r, file_path, err) for r in protected]

    cf = ConfigFile(path=file_path, format="config", numeric_values=scalars)
    receipts: list[ActionReceipt] = []
    for req in applicable:
        is_enforced = bool(req.get("enforced", False)) and trusted_state
        target_key = req.get("key", "")
        matches, _ = _resolve_config_key([cf], target_key, req.get("file", ""))
        if not matches:
            continue  # key absent from proposed content

        check_type = req["check_type"]
        bound_field = {"numeric_max": "maximum", "numeric_min": "minimum",
                       "numeric_exact": "value"}[check_type]
        threshold = _as_number(req.get(bound_field, 0))
        if threshold is None:
            receipts.append(_unevaluable(
                req, file_path,
                f"the requirement's {bound_field} {req.get(bound_field)!r} is not a number",
                enforced=is_enforced))
            continue

        values = [(kp, raw, _as_number(raw)) for _, kp, raw in matches]
        bad = [(kp, raw) for kp, raw, v in values if v is None]
        if bad:
            kp, raw = bad[0]
            receipts.append(_unevaluable(
                req, file_path,
                f"{kp} = {raw!r} is not a plain number (units and strings are not converted)",
                enforced=is_enforced))
            continue

        if check_type == "numeric_max":
            ok_fn, compare_desc = (lambda v: v <= threshold), f"<= {threshold}"
        elif check_type == "numeric_min":
            ok_fn, compare_desc = (lambda v: v >= threshold), f">= {threshold}"
        else:
            ok_fn, compare_desc = (lambda v: abs(v - threshold) < 0.01), f"== {threshold}"

        violations = [(kp, v) for kp, _, v in values if not ok_fn(v)]
        key_path, actual_val = violations[0] if violations else (values[0][0], values[0][2])
        where = f" ({len(values)} paths match)" if len(values) > 1 else ""
        if violations:
            verdict_enum = VerificationStatus.CONTRADICTED
            scope = f"Proposed {key_path} = {actual_val}{where}. Requirement: {compare_desc}. VIOLATED."
        else:
            verdict_enum = VerificationStatus.VERIFIED
            scope = f"Proposed {key_path} = {actual_val}{where}. Requirement: {compare_desc}. ✓"

        receipts.append(ActionReceipt(
            phase="pre-action",
            requirement_id=req.get("id", "?"),
            requirement_text=req.get("text", ""),
            verdict=verdict_enum.value,
            action=enforcement_action(verdict_enum, "requirement", is_enforced),
            file_path=file_path,
            found_key=key_path,
            found_value=actual_val,
            claimed_value=threshold,
            evidence_path=file_path,
            scope_note=scope,
        ))
    return receipts


def _mentions_file(text: str, target_file: str) -> bool:
    import re as _re
    names = {target_file, os.path.basename(target_file)}
    return any(n and _re.search(r"(?<![\w-])" + _re.escape(n) + r"(?![\w-])", text) for n in names)


def apply_multiedit(file_path: str, edits: list) -> Optional[str]:
    """Apply MultiEdit edits in order, in memory. None if any edit cannot be applied."""
    try:
        with open(file_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    if not isinstance(edits, list) or not edits:
        return None
    for e in edits:
        if not isinstance(e, dict):
            return None
        old, new = e.get("old_string", ""), e.get("new_string", "")
        n = text.count(old) if old else 0
        if n == 0 or (n > 1 and not e.get("replace_all")):
            return None
        text = text.replace(old, new) if e.get("replace_all") else text.replace(old, new, 1)
    return text


def evaluate_named_paths(file_path: str, text: str, repo_path: str) -> list[ActionReceipt]:
    """For a gate request with no proposed content: BLOCK (UNEVALUABLE) when the
    request names a protected file, INTEGRITY_ERROR when the snapshot is bad."""
    from credence.integrity import TrustState
    if _trusted(repo_path).trust_state == TrustState.INTEGRITY_ERROR:
        return _integrity_receipts(repo_path, file_path or None, for_file=bool(file_path))
    return [_unevaluable(r, file_path or r["file"],
                         "no proposed_content was supplied for a change that names this "
                         "protected file")
            for r in protected_requirements(repo_path)
            if (file_path and _file_matches(file_path, r["file"])) or _mentions_file(text, r["file"])]


def evaluate_action_safe(phase: str, tool_name: str, payload: dict, session_id: str,
                         repo_path: str) -> tuple[list[ActionReceipt], Optional[str]]:
    """evaluate_action, with evaluator failure handled per the enforcement boundary.

    Returns (receipts, error). On an exception, a repository with an approved
    enforced requirement gets a BLOCK (UNEVALUABLE) receipt; otherwise no
    receipt, and the error is returned so the caller reports enforcement as
    inactive. If even the snapshot cannot be consulted, BLOCK.
    """
    try:
        return evaluate_action(phase, tool_name, payload, session_id, repo_path), None
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        try:
            protected = bool(protected_requirements(repo_path))
        except Exception:
            protected = opted_in(repo_path)  # cannot read requirements: block only if opted in
        if protected:
            return [_unevaluable(None, None, f"the evaluator failed ({msg[:120]})")], msg
        return [], msg


def evaluate_action(
    phase: str,
    tool_name: str,
    payload: dict,
    session_id: str,
    repo_path: str,
) -> list[ActionReceipt]:
    """
    Unified evaluator entry point for all enforcement paths.

    Write / Edit / MultiEdit: the post-change content is reconstructed and
    evaluated. NotebookEdit / Bash: not interpreted; if they name a protected
    file the result is BLOCK (UNEVALUABLE). Other tools: no receipts.

    payload structure follows Claude Code hook protocol:
      {"tool_name": "...", "tool_input": {"file_path": "...", "content": "..."}}
    or the flattened form used by the MCP gate:
      {"file_path": "...", "content": "..."}
    """
    from credence.integrity import TrustState

    tool_input = payload.get("tool_input", payload)
    if not isinstance(tool_input, dict):
        tool_input = {}
    tool_lower = tool_name.lower()
    if not repo_path or tool_lower not in ("write", "edit", "multiedit", "notebookedit", "bash"):
        return []

    def _protected_for(path: str) -> list[dict]:
        return [r for r in protected_requirements(repo_path) if _file_matches(path, r["file"])]

    if tool_lower == "write":
        file_path = tool_input.get("file_path", "")
        proposed_text = tool_input.get("content", "")
        if not file_path or proposed_text is None:
            return []
        return evaluate_proposed_content(file_path, proposed_text, repo_path)

    if tool_lower in ("edit", "multiedit"):
        file_path = tool_input.get("file_path", "")
        if not file_path:
            return []
        if tool_lower == "edit":
            proposed_text = reconstruct_edit_content(
                file_path, tool_input.get("old_string", ""), tool_input.get("new_string", ""),
                bool(tool_input.get("replace_all", False)))
        else:
            proposed_text = apply_multiedit(file_path, tool_input.get("edits", []))
        if proposed_text is None:
            if _trusted(repo_path).trust_state == TrustState.INTEGRITY_ERROR:
                return _integrity_receipts(repo_path, file_path, for_file=True)
            return [_unevaluable(r, file_path, f"the {tool_name} could not be reconstructed "
                                 "(old_string absent or ambiguous)") for r in _protected_for(file_path)]
        return evaluate_proposed_content(file_path, proposed_text, repo_path)

    # NotebookEdit and Bash are never interpreted.
    if _trusted(repo_path).trust_state == TrustState.INTEGRITY_ERROR:
        return _integrity_receipts(repo_path, None, for_file=False)
    if tool_lower == "notebookedit":
        path = tool_input.get("notebook_path", "") or tool_input.get("file_path", "")
        return [_unevaluable(r, path, "NotebookEdit changes are not evaluated")
                for r in _protected_for(path)] if path else []
    command = tool_input.get("command", "")
    if not isinstance(command, str) or not command:
        return []
    return [_unevaluable(r, r["file"],
                         f"Bash commands that name {r['file']} are not interpreted. "
                         "Use Read to read it and Write/Edit to change it, so the change can be checked")
            for r in protected_requirements(repo_path) if _mentions_file(command, r["file"])]


def format_receipt(receipt: ActionReceipt) -> str:
    """
    Format one receipt per VERIFICATION_CONTRACT §9.

    Example output:
        [pre-action] CONTRADICTED
          Claim:    "timeout must not exceed 30" (req-a1b2, enforced)
          Found:    api.yaml:timeout = 60.0
          Action:   BLOCK
          Scope:    Proposed timeout = 60.0. Requirement: <= 30.0. VIOLATED.
    """
    lines = [f"[{receipt.phase}] {receipt.verdict}"]
    if receipt.requirement_text:
        lines.append(f'  Claim:    "{receipt.requirement_text}" ({receipt.requirement_id})')
    if receipt.found_key and receipt.found_value is not None:
        fp = os.path.basename(receipt.file_path) if receipt.file_path else "?"
        lines.append(f"  Found:    {fp}:{receipt.found_key} = {receipt.found_value}")
    lines.append(f"  Action:   {receipt.action}")
    if receipt.scope_note:
        lines.append(f"  Scope:    {receipt.scope_note}")
    return "\n".join(lines)
