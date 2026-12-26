"""
credence/__main__.py
=====================
Entry point for: python -m credence  /  credence demo

Run without any setup, any API key, any configuration.
Shows the core product moment in under 30 seconds.
"""

from __future__ import annotations
import os
import sys
import tempfile
import time


def _hr(char: str = "─", width: int = 62) -> None:
    print(char * width)


def _banner() -> None:
    _hr("═")
    print("  Credence — epistemic guard for AI-generated code")
    print("  Every unverified value is flagged before it ships.")
    _hr("═")


def run_demo() -> None:
    """
    30-second smoke test. No API key. No config. No existing session.

    Shows:
      1. A value stated as uncertain in conversation → registered
      2. AI generates code containing that value + stale patterns
      3. credence_self_probe extracts all domain values
      4. credence_scan annotates the output
      5. credence_gate blocks the write
      6. User confirms the value → gate clears
    """
    import re
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        demo_db = tf.name
    os.environ["CREDENCE_DB"] = demo_db

    try:
        from credence.temporal_patterns import scan_temporal, scan_domain_assignments, TEMPORAL_J_SCORES
        from credence.mcp_server import _scan_output, _get_registry, _expand_tokens, _CE_STOPWORDS

        reg = _get_registry()
        SESSION = "credence_demo"

        _banner()
        print()

        # ── Turn 1: user states an uncertain value ──────────────────────────
        print("  💬  You:   I think Stripe's rate limit is around 100 req/min.")
        print()
        time.sleep(0.3)

        cid = reg.register(
            content         = "I think Stripe rate limit is around 100 req/min",
            session_id      = SESSION,
            j_score         = 0.30,
            zone            = "LOW",
            source          = "user_stated",
            constraint_type = "vendor_claim",
        )
        print("  ⚙  credence_register → registered as UNVERIFIED")
        print(f"     id: {cid}  |  source: user_stated  |  state: unverified")
        print()
        time.sleep(0.3)

        # ── Turn 2: AI generates code ───────────────────────────────────────
        generated = '''\
```python
class StripeClient:
    BASE_URL    = "https://api.stripe.com/v1"
    API_VERSION = "2023-10-16"
    RATE_LIMIT  = 100
    TOKEN_EXPIRY = 3600
    MAX_RETRIES  = 3
    TIMEOUT_MS   = 5000
```'''

        print("  🤖  Agent generates StripeClient code...")
        print("      (before Credence intercepts it)")
        print()
        time.sleep(0.4)

        # ── self_probe ──────────────────────────────────────────────────────
        t_hits = scan_temporal(generated)
        d_hits = scan_domain_assignments(generated)

        for h in t_hits:
            reg.register(
                content=h.constraint_content, session_id=SESSION,
                j_score=TEMPORAL_J_SCORES.get(h.pattern_name, 0.20), zone="LOW",
                source="temporal_scan", constraint_type="vendor_claim",
            )
        for h in d_hits:
            reg.register(
                content=h.constraint_content, session_id=SESSION,
                j_score=0.0, zone="LOW",
                source="self_probe", constraint_type="config",
            )

        total = len(t_hits) + len(d_hits)
        print(f"  ⚙  credence_self_probe → {total} values extracted")
        print(f"     {len(t_hits)} stale (temporal patterns)  |  "
              f"{len(d_hits)} domain-uncertain")
        print("     Unknown = unverified. No confidence scoring.")
        print()
        time.sleep(0.4)

        # ── scan → annotated output ─────────────────────────────────────────
        annotated, hits = _scan_output(generated, reg, SESSION, turn=0)

        print("  ⚙  credence_scan → annotated output:")
        print()
        for line in annotated.splitlines():
            print(f"     {line}")
        print()
        time.sleep(0.4)

        # ── gate: blocks write ──────────────────────────────────────────────
        uncertain = reg.list_uncertain(SESSION)
        action = "write stripe_client rate limit token expiry timeout version"
        raw    = set(re.sub(r"[^\w\s]", " ", action.lower()).split()) - _CE_STOPWORDS
        tokens = _expand_tokens(raw)
        blocked = [
            c for c in uncertain
            if len(tokens & _expand_tokens(
                set(re.sub(r"[^\w\s]", " ", c["content"].lower()).split()) - _CE_STOPWORDS
            )) >= 2
        ]

        _hr()
        print("  ⚙  credence_gate  →  proceed: False")
        print(f"     {len(blocked)} constraint(s) block writing stripe_client.py:")
        def _clean(s: str) -> str:
            s = re.sub(r'^\[stale:[^\]]+\]\s*', '', s)
            s = re.sub(r'^\[AI-generated:[^\]]+\]\s*', '', s)
            return s
        for b in blocked[:4]:
            print(f"     ⚠  {_clean(b['content'])[:130]}")
        print()
        time.sleep(0.4)

        # ── user confirms ───────────────────────────────────────────────────
        print("  💬  You:   Confirmed — rate limit is 100 req/min per stripe.com/docs")
        print()
        time.sleep(0.3)

        confirm = "confirmed rate limit is 100 per stripe docs"
        confirm_tokens = set(re.sub(r"[^\w\s]", " ", confirm.lower()).split()) - _CE_STOPWORDS
        verified = 0
        for c in reg.list_uncertain(SESSION):
            c_tokens = set(re.sub(r"[^\w\s]", " ", c["content"].lower()).split()) - _CE_STOPWORDS
            if len(confirm_tokens & c_tokens) >= 2:
                reg.verify(c["constraint_id"], "confirmed: stripe.com/docs")
                verified += 1

        print(f"  ⚙  credence_autoverify → {verified} constraint(s) verified")
        print()
        time.sleep(0.3)

        # ── gate re-check ───────────────────────────────────────────────────
        uncertain_after = reg.list_uncertain(SESSION)
        blocked_after = [
            c for c in uncertain_after
            if len(tokens & _expand_tokens(
                set(re.sub(r"[^\w\s]", " ", c["content"].lower()).split()) - _CE_STOPWORDS
            )) >= 2
        ]

        _hr()
        remaining = len(uncertain_after)
        if len(blocked_after) < len(blocked):
            print("  ⚙  credence_gate  →  proceed: True  ✓")
            print(f"     Rate limit verified. {remaining} value(s) still annotated in code.")
        else:
            print(f"  ⚙  credence_gate  →  proceed: False  ({len(blocked_after)} still blocked)")
        print()

        # ── summary ─────────────────────────────────────────────────────────
        _hr("═")
        all_c = reg._conn.execute(
            "SELECT content, verified, source FROM constraints WHERE session_id=?",
            (SESSION,)
        ).fetchall()
        v_count = sum(1 for r in all_c if r["verified"])
        u_count = sum(1 for r in all_c if not r["verified"])

        print(f"  Session summary:  {v_count} verified  |  {u_count} still unverified")
        print()
        print("  This is Credence.")
        print("  Every value that flows from conversation into code")
        print("  is tracked and must be verified before it ships.")
        print()
        print('  Install:  pip install credence-guard')
        print("  Docs:     github.com/Lakshmi-Chakradhar-Vijayarao/credence-ai")
        _hr("═")

    finally:
        try:
            os.unlink(demo_db)
        except OSError:
            pass


def run_feedback(tag: str) -> None:
    """Tag the last gate block in ~/.credence/events.jsonl as useful/noise/skip."""
    import json as _json
    events_file = os.path.join(os.environ.get("CREDENCE_HOME") or os.path.expanduser("~/.credence"), "events.jsonl")

    if not os.path.exists(events_file):
        print("No gate events recorded yet. Run credence in a real session first.")
        return

    with open(events_file) as fh:
        lines = fh.readlines()

    # Find last block event with no feedback
    for i in range(len(lines) - 1, -1, -1):
        try:
            ev = _json.loads(lines[i])
        except Exception:
            continue
        if ev.get("event") == "block" and ev.get("feedback") is None:
            label = {"1": "true_positive", "2": "false_positive", "3": "skip"}.get(tag, "skip")
            ev["feedback"] = label
            lines[i] = _json.dumps(ev) + "\n"
            with open(events_file, "w") as fh:
                fh.writelines(lines)
            print(f"  Logged: last gate block → {label}")
            return

    print("No unfeedback'd block found. All recent blocks already tagged.")


def run_stats() -> None:
    """Print false-positive rate from ~/.credence/events.jsonl."""
    import json as _json
    events_file = os.path.join(os.environ.get("CREDENCE_HOME") or os.path.expanduser("~/.credence"), "events.jsonl")

    if not os.path.exists(events_file):
        print("No events yet. Install the hook and use Credence in a real session.")
        return

    blocks = allows = tp = fp = skip = untagged = 0
    with open(events_file) as fh:
        for line in fh:
            try:
                ev = _json.loads(line)
            except Exception:
                continue
            if ev.get("event") == "block":
                blocks += 1
                fb = ev.get("feedback")
                if fb == "true_positive":
                    tp += 1
                elif fb == "false_positive":
                    fp += 1
                elif fb == "skip":
                    skip += 1
                else:
                    untagged += 1
            elif ev.get("event") == "allow":
                allows += 1

    tagged = tp + fp
    fpr = (fp / tagged * 100) if tagged else None

    _hr("═")
    print("  Credence — field signal report")
    _hr()
    print(f"  Gate fires (blocks) : {blocks}")
    print(f"  Pass-throughs       : {allows}")
    print(f"  Tagged by user      : {tagged}  (true_pos={tp}, false_pos={fp}, skip={skip})")
    print(f"  Untagged            : {untagged}")
    print()
    if fpr is not None:
        flag = "✓ signal is clean" if fpr <= 20 else ("⚠ needs filter tightening" if fpr <= 40 else "✗ too noisy")
        print(f"  False positive rate : {fpr:.1f}%  {flag}")
    else:
        print("  False positive rate : — (tag gate blocks with `credence feedback 1|2|3`)")
    _hr("═")


def run_inspect(repo_path: str, verbose: bool = False) -> None:
    """credence inspect [--verbose] [PATH]
    Show what changed, what test artifacts exist, and evidence freshness.
    """
    from credence.inspect import inspect_repo, find_evidence

    state = inspect_repo(repo_path)
    evidence = find_evidence(repo_path, state.changed_files)

    _hr("═")
    print("  Credence Inspect")
    _hr()

    # Git state
    if state.single_commit:
        print(f"  Repo:    {repo_path}  (single-commit — no diff available)")
    elif state.head_sha:
        short = state.head_sha[:7]
        parent = state.parent_sha[:7] if state.parent_sha else "—"
        print(f"  Repo:    {repo_path}")
        print(f"  HEAD:    {short}  parent: {parent}")

    staged = [f for f in state.changed_files if f.staged]
    unstaged = [f for f in state.changed_files if not f.staged]
    print(f"  Changes: {len(staged)} staged, {len(unstaged)} unstaged/untracked")

    if state.changed_files and verbose:
        print()
        print("  Changed files:")
        for f in state.changed_files[:20]:
            tag = "staged" if f.staged else f.status
            print(f"    {tag:10s}  {f.path}")
        if len(state.changed_files) > 20:
            print(f"    ... and {len(state.changed_files) - 20} more")

    # Test artifacts
    print()
    if evidence.test_artifacts:
        print(f"  Test artifacts ({len(evidence.test_artifacts)}):")
        for ta in evidence.test_artifacts:
            if getattr(ta, "source_binding", "unbound") == "unbound":
                binding = "  [not source-bound"
                if ta.is_fresh is True:
                    binding += "; written after HEAD commit by mtime only"
                elif ta.is_fresh is False:
                    binding += "; mtime earlier than HEAD commit, likely stale"
                binding += "]"
            else:
                binding = f"  [bound: {ta.source_binding}]"
            if ta.failed or ta.errors:
                status = f"FAIL ({ta.failed} failed, {ta.errors} errors)"
            elif not ta.passed:
                status = "NO PASSING TESTS RECORDED"
            else:
                status = "no failures recorded"
            print(f"    {status:30s}  {ta.passed} passed  {ta.path}{binding}")
    else:
        print("  Test artifacts: none found")

    # Config files
    if evidence.config_files:
        print()
        print(f"  Config files ({len(evidence.config_files)}):")
        for cf in evidence.config_files:
            n_vals = len(cf.numeric_values)
            print(f"    {cf.path}  ({n_vals} numeric value{'s' if n_vals != 1 else ''})")
            if verbose and cf.numeric_values:
                for k, v in list(cf.numeric_values.items())[:5]:
                    print(f"      {k}: {v}")

    # Lockfile changes
    if evidence.lockfile_changes:
        print()
        print(f"  Lockfile changes ({len(evidence.lockfile_changes)}):")
        for lc in evidence.lockfile_changes:
            print(f"    {lc.path}  +{len(lc.added)} added, -{len(lc.removed)} removed, ~{len(lc.changed)} changed")

    _hr("═")


def run_verify(repo_path: str, claims_text: str | None = None, verbose: bool = False) -> None:
    """credence verify [--claims TEXT]
    Verify agent claims against repo evidence. If no claims text given, run
    all saved requirements instead.
    """
    from credence.inspect import inspect_repo, find_evidence
    from credence.verifier import extract_claims, verify_claims, verify_requirements

    state = inspect_repo(repo_path)
    evidence = find_evidence(repo_path, state.changed_files)
    trusted = None  # set in requirements branch; None for claims_text branch

    _hr("═")
    print("  Credence Verify")
    _hr()

    if claims_text:
        claims = extract_claims(claims_text)
        if not claims:
            if len(claims_text.split()) > 10:
                print("  WARNING: 0 claims evaluated — no verifiable claims found in the provided text.")
                print("  This does NOT mean all agent claims were verified —")
                print("  it means none matched Credence extraction patterns.")
                print("  Check the text manually or use `credence remember` to add explicit requirements.")
            else:
                print("  No verifiable claims found in the provided text. 0 claims evaluated.")
            _hr("═")
            return
        print(f"  Extracted {len(claims)} claim(s) from text:")
        results = verify_claims(claims, evidence, state)
        _apply_test_receipts(results, claims, repo_path)
    else:
        from credence.integrity import _load_requirements_trusted, TrustState
        trusted = _load_requirements_trusted(repo_path)
        if trusted.trust_state == TrustState.INTEGRITY_ERROR:
            print("  INTEGRITY ERROR:")
            for change in trusted.changes:
                print(f"    ! {change}")
            _hr("═")
            sys.exit(1)
        if trusted.trust_state == TrustState.RECOVERED:
            print("  INTEGRITY WARNING — using approved snapshot (disk was tampered):")
            for change in trusted.changes:
                print(f"    ! {change}")
            print()
        if trusted.trust_state == TrustState.UNAPPROVED and trusted.requirements:
            print("  NOTICE: No approved snapshot yet. Run `credence approve` to establish the reference.")
            print()
        reqs = trusted.requirements
        if not reqs:
            print("  No saved requirements. Add one with: credence remember")
            _hr("═")
            return
        print(f"  Checking {len(reqs)} saved requirement(s):")
        results = verify_requirements(reqs, evidence, state)  # type: ignore[possibly-undefined]

    print()
    # Group by status
    from credence.verifier import VerificationStatus
    contradicted = [r for r in results if r.status == VerificationStatus.CONTRADICTED]
    integrity_errors = [r for r in results if r.status == VerificationStatus.INTEGRITY_ERROR]
    stale = [r for r in results if r.status == VerificationStatus.STALE]
    unverified = [r for r in results if r.status == VerificationStatus.UNVERIFIED]
    ext_unverifiable = [r for r in results if r.status == VerificationStatus.EXTERNALLY_UNVERIFIABLE]
    verified = [r for r in results if r.status == VerificationStatus.VERIFIED]
    abstained = [r for r in results if r.status == VerificationStatus.ABSTAIN]
    na = [r for r in results if r.status == VerificationStatus.NOT_APPLICABLE]

    if integrity_errors:
        print(f"  INTEGRITY ERROR ({len(integrity_errors)}) — trusted evidence unreadable:")
        for r in integrity_errors:
            print(f"    !  {r.claim_text}")
            print(f"       {r.evidence_detail}")

    if contradicted:
        print(f"  CONTRADICTED ({len(contradicted)}):")
        for r in contradicted:
            print(f"    ✗  {r.claim_text}")
            print(f"       {r.evidence_detail}")
            if r.evidence_path:
                print(f"       evidence: {r.evidence_path}")

    def _from_receipt(r) -> bool:
        return str(r.evidence_path or "").startswith("credence test receipt")

    if stale:
        print(f"  STALE ({len(stale)}) — evidence no longer matches the current source:")
        for r in stale:
            print(f"    ~  {r.claim_text}")
            if verbose or _from_receipt(r):
                print(f"       {r.evidence_detail}")

    if unverified:
        print(f"  UNVERIFIED ({len(unverified)}) — not established by the available evidence:")
        for r in unverified:
            print(f"    ?  {r.claim_text}")
            if verbose or _from_receipt(r):
                print(f"       {r.evidence_detail}")

    if ext_unverifiable:
        print(f"  EXTERNALLY UNVERIFIABLE ({len(ext_unverifiable)}) — no local evidence possible:")
        for r in ext_unverifiable:
            print(f"    ⊘  {r.claim_text}")
            if verbose:
                print(f"       {r.evidence_detail}")

    if verified:
        print(f"  VERIFIED ({len(verified)}):")
        for r in verified:
            ev_path = f"  [{r.evidence_path}]" if r.evidence_path else ""
            print(f"    ✓  {r.claim_text}{ev_path}")

    if abstained:
        print(f"  DEFERRED ({len(abstained)}) — provisional or conditional claims:")
        for r in abstained:
            print(f"    ·  {r.claim_text}")
            if verbose:
                print(f"       {r.evidence_detail}")

    if na:
        print(f"  NOT APPLICABLE ({len(na)})")

    print()
    total = len(results)
    ok = len(verified)
    bad = len(contradicted) + len(integrity_errors)
    open_count = len(unverified) + len(stale) + len(ext_unverifiable)
    _hr()
    if bad:
        print(f"  {bad}/{total} CONTRADICTED — agent claims conflict with evidence.")
    elif ok == total and total > 0:
        from credence.integrity import TrustState
        if trusted is not None and trusted.trust_state != TrustState.APPROVED:
            print(f"  All {total} claim(s) VERIFIED (requirements not yet approved — run `credence approve`).")
        else:
            print(
                f"  All {total} claim(s) VERIFIED. "
                "All evaluated claims are supported within their stated verification scope."
            )
    else:
        parts = []
        if ok:
            parts.append(f"{ok} verified")
        if open_count:
            parts.append(f"{open_count} open")
        if abstained:
            parts.append(f"{len(abstained)} deferred")
        print(f"  {', '.join(parts) if parts else 'No results'}.")
    _hr("═")


def run_remember(repo_path: str, args: list[str]) -> None:
    """credence remember <check_type> [options]
    Save a project requirement. These are verified on every future run.

    Examples:
      credence remember numeric_max --file config.yaml --key timeout --max 30
      credence remember numeric_exact --file .env --key MAX_RETRIES --value 3
      credence remember file_absent --file .env
      credence remember dependency_absent --package openssl
      credence remember dependency_present --package httpx
      credence remember file_exists --file src/auth.py
    """
    if not args:
        print("Usage: credence remember <check_type> [options]")
        print()
        print("  check_type: numeric_max | numeric_min | numeric_exact |")
        print("              file_exists | file_absent |")
        print("              dependency_absent | dependency_present")
        print()
        print("  Options (use -- prefix):")
        print("    --file FILE      config file or required file path")
        print("    --key KEY        config key name (for numeric checks)")
        print("    --max MAX        maximum allowed value")
        print("    --min MIN        minimum required value")
        print("    --value VALUE    exact required value")
        print("    --package PKG    package name (for dependency checks)")
        print("    --text TEXT      human-readable description (optional)")
        return

    check_type = args[0]
    # Parse --key value pairs
    opts: dict[str, str] = {}
    i = 1
    while i < len(args):
        if args[i] == "--advisory":
            i += 1
        elif args[i].startswith("--") and i + 1 < len(args):
            key = args[i][2:]
            opts[key] = args[i + 1]
            i += 2
        else:
            i += 1

    advisory = "--advisory" in args
    req: dict = {"check_type": check_type, "enforced": not advisory}
    for k in ("file", "key", "package", "text", "max", "min", "value"):
        if k in opts:
            req[k] = opts[k]

    # Rename --max/--min to match schema field names
    try:
        if "max" in req:
            req["maximum"] = float(req.pop("max"))
        if "min" in req:
            req["minimum"] = float(req.pop("min"))
    except ValueError:
        print("  Error: --max / --min must be numbers.")
        sys.exit(1)
    if "value" in req and check_type == "numeric_exact":
        req["value"] = req["value"]  # keep as string; check_requirement converts

    # Build auto-text if not provided
    if "text" not in req:
        if check_type == "numeric_max" and "key" in req:
            req["text"] = f"{req['key']} must not exceed {req.get('maximum')}"
        elif check_type == "numeric_min" and "key" in req:
            req["text"] = f"{req['key']} must be at least {req.get('minimum')}"
        elif check_type == "numeric_exact" and "key" in req:
            req["text"] = f"{req['key']} must equal {req.get('value')}"
        elif check_type == "file_exists" and "file" in req:
            req["text"] = f"File {req['file']} must exist"
        elif check_type == "file_absent" and "file" in req:
            req["text"] = f"File {req['file']} must not exist"
        elif check_type == "dependency_absent" and "package" in req:
            req["text"] = f"Package {req['package']} must not be a dependency"
        elif check_type == "dependency_present" and "package" in req:
            req["text"] = f"Package {req['package']} must be a dependency"
        else:
            req["text"] = f"{check_type} requirement"

    from credence.requirements import save_requirement
    try:
        req_id = save_requirement(repo_path, req)
        print(f"  Saved requirement: {req['text']}")
        print(f"  ID: {req_id}")
        print(f"  Stored in: {os.path.join(repo_path, '.credence/requirements.json')}")
        if advisory:
            print("  Advisory: violations are reported, never blocked.")
        else:
            print("  Run `credence approve` in your terminal to start enforcing it.")
    except ValueError as e:
        print(f"  Error: {e}")
        sys.exit(1)


def run_forget(repo_path: str, req_id: str) -> None:
    """credence forget <req-id>
    Retire a saved requirement (keeps history, stops checking it).
    """
    from credence.requirements import retire_requirement, load_requirements
    from credence.integrity import _load_requirements_trusted, TrustState
    trusted = _load_requirements_trusted(repo_path)
    if trusted.trust_state == TrustState.INTEGRITY_ERROR:
        print("  INTEGRITY ERROR:")
        for change in trusted.changes:
            print(f"    ! {change}")
        sys.exit(1)
    # Search in disk reqs (not approved snapshot) so we can retire what's there
    reqs = load_requirements(repo_path)
    match = next((r for r in reqs if r.get("id") == req_id or r.get("id", "").startswith(req_id)), None)
    if not match:
        print(f"  No requirement with id '{req_id}' found.")
        print("  Use `credence list` to see current requirement IDs.")
        sys.exit(1)
    retire_requirement(repo_path, match["id"])
    print(f"  Retired: {match.get('text', match['id'])}")
    print(f"  ID: {match['id']}")
    print("  Run `credence approve` to enforce this change.")


def run_list(repo_path: str, verbose: bool = False) -> None:
    """credence list
    Show all saved requirements and their current verification status.
    """
    from credence.integrity import _load_requirements_trusted, TrustState
    from credence.inspect import inspect_repo, find_evidence
    from credence.verifier import verify_requirements, VerificationStatus

    trusted = _load_requirements_trusted(repo_path)

    _hr("═")
    print("  Credence — Saved Requirements")
    _hr()

    if trusted.trust_state == TrustState.INTEGRITY_ERROR:
        print("  INTEGRITY ERROR:")
        for change in trusted.changes:
            print(f"    ! {change}")
        _hr("═")
        sys.exit(1)

    if trusted.trust_state == TrustState.RECOVERED:
        print("  INTEGRITY WARNING — using approved snapshot:")
        for change in trusted.changes:
            print(f"    ! {change}")
        print()

    reqs = trusted.requirements

    if not reqs:
        print("  No saved requirements.")
        print()
        print("  Add one with: credence remember <check_type> [options]")
        _hr("═")
        return

    state = inspect_repo(repo_path)
    evidence = find_evidence(repo_path, state.changed_files)
    results = verify_requirements(reqs, evidence, state)

    status_icons = {
        VerificationStatus.VERIFIED: "✓",
        VerificationStatus.CONTRADICTED: "✗",
        VerificationStatus.UNVERIFIED: "?",
        VerificationStatus.STALE: "~",
        VerificationStatus.NOT_APPLICABLE: "-",
        VerificationStatus.ABSTAIN: "·",
        VerificationStatus.EXTERNALLY_UNVERIFIABLE: "⊘",
        VerificationStatus.INTEGRITY_ERROR: "!",
    }

    for req, result in zip(reqs, results):
        icon = status_icons.get(result.status, "?")
        print(f"  {icon}  [{req['id'][:8]}]  {req['text']}")
        if verbose:
            print(f"       Status: {result.status.value}  — {result.evidence_detail}")
            if result.evidence_path:
                print(f"       Evidence: {result.evidence_path}")

    print()
    contradicted = sum(1 for r in results if r.status == VerificationStatus.CONTRADICTED)
    verified = sum(1 for r in results if r.status == VerificationStatus.VERIFIED)
    unverified = sum(1 for r in results if r.status == VerificationStatus.UNVERIFIED)
    _hr()
    print(f"  {len(reqs)} requirement(s):  {verified} verified  {contradicted} contradicted  {unverified} unverified")
    _hr("═")


def run_approve(repo_path: str) -> None:
    """credence approve
    Approve current on-disk requirements as the trusted reference.
    Requires an interactive terminal; prevents automated agent invocation.
    Subsequent runs detect any unauthorized changes to requirements.
    """
    from credence.integrity import approve_current_state
    approve_current_state(repo_path)


def run_postcheck(repo_path: str, file_path: str, verbose: bool = False) -> None:
    """credence postcheck <file> [--verbose]
    Advisory post-write verification: read the named file and check it against
    trusted requirements.  Equivalent to what the PostToolUse hook does, but
    callable manually from the CLI.

    Exits 0 always (findings are advisory).  CONTRADICTED findings are printed
    with a prominent warning so the developer can correct them before shipping.
    """
    from credence.evaluator import evaluate_proposed_content, format_receipt

    if not os.path.isabs(file_path):
        file_path = os.path.join(repo_path, file_path)

    if not os.path.exists(file_path):
        print(f"  Error: file not found: {file_path}")
        sys.exit(1)

    ext = os.path.splitext(file_path)[1].lower()
    if ext not in (".yaml", ".yml", ".toml", ".json"):
        print(f"  Skipped: {file_path} — not a parseable config format (yaml/toml/json).")
        return

    try:
        with open(file_path, encoding="utf-8", errors="replace") as f:
            actual_text = f.read()
    except OSError as e:
        print(f"  Error reading {file_path}: {e}")
        sys.exit(1)

    receipts = evaluate_proposed_content(file_path, actual_text, repo_path)

    _hr("═")
    try:
        shown = os.path.relpath(file_path, repo_path)
    except ValueError:   # Windows: file and repository on different drives
        shown = file_path
    print(f"  Credence PostCheck — {shown}")
    _hr()

    if not receipts:
        print("  No applicable requirements for this file.")
        _hr("═")
        return

    for r in receipts:
        if verbose:
            print(format_receipt(r))
            print()
        else:
            icon = {"ALLOW": "✓", "WARN": "⚠", "BLOCK": "✗", "RECORD": "·"}.get(r.action, "?")
            print(f"  {icon}  [{r.requirement_id[:8]}] {r.scope_note[:100]}")

    uneval_count = sum(1 for r in receipts if r.action == "BLOCK" and r.verdict == "UNEVALUABLE")
    block_count = sum(1 for r in receipts if r.action == "BLOCK") - uneval_count
    warn_count  = sum(1 for r in receipts if r.action == "WARN")
    ok_count    = sum(1 for r in receipts if r.action == "ALLOW")

    _hr()
    if block_count:
        print(
            f"  {block_count} CONTRADICTED — written file violates enforced requirement(s). "
            "Correct before shipping."
        )
    if uneval_count:
        print(
            f"  {uneval_count} UNEVALUABLE — file could not be evaluated against enforced "
            "requirement(s); compliance is not established."
        )
    elif warn_count:
        print(f"  {warn_count} advisory warning(s). {ok_count} requirement(s) satisfied.")
    elif ok_count > 0:
        print(f"  All {ok_count} evaluated requirement(s) satisfied.")
    else:
        print("  0 requirements evaluated — no applicable requirements for this file.")
    _hr("═")


def _load_scoped_constraints(repo_path: str) -> tuple[list[dict], int]:
    """Registry rows observed in this repository, plus the count of legacy rows
    that carry no repository scope (never attributed to the current project)."""
    import os as _os
    from credence._resolve import resolve_db_path, resolve_scope_id
    from credence.registry import CredenceRegistry
    db_path = resolve_db_path({"cwd": repo_path})
    if not _os.path.exists(db_path):
        return [], 0
    try:
        reg = CredenceRegistry(db_path)
        return reg.get_scoped_constraints(resolve_scope_id(repo_path)), reg.count_unscoped()
    except Exception:
        return [], 0


def _open_registry(repo_path: str):
    import os as _os
    from credence._resolve import resolve_db_path
    from credence.registry import CredenceRegistry
    db_path = resolve_db_path({"cwd": repo_path})
    if not _os.path.exists(db_path):
        return None
    return CredenceRegistry(db_path)


def run_test(repo_path: str, test_args: list[str], session_id: str = "") -> None:
    """credence test -- <test-command>
    Run tests with source-state binding. Records a persistent receipt.
    Supports pytest only initially.
    """
    from credence.knowledge import run_test_command
    import hashlib
    import time

    if not test_args:
        print("Usage: credence test -- pytest [options]")
        print("  Example: credence test -- pytest -q")
        print("  Example: credence test -- pytest tests/unit/ -v")
        sys.exit(1)

    if not session_id:
        import os as _os
        session_id = hashlib.md5(_os.getcwd().encode()).hexdigest()[:8] + "_" + str(int(time.time()))
    _open_knowledge(repo_path)  # refuse to run if results could not be recorded
    if "pytest" not in " ".join(test_args):
        print("  Note: only pytest output is parsed. Other runners are recorded as")
        print("  INAPPLICABLE (no parsed test counts).")

    print(f"  Running: {' '.join(test_args)}")
    print(f"  Session: {session_id}")
    print()

    result, receipt_id = run_test_command(test_args, repo_path, session_id)

    # Show output
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr and result.stderr.strip():
        print(result.stderr, end="", file=sys.stderr)

    print()
    _hr("─")
    print("  Credence test receipt")
    _hr("─")
    if receipt_id:
        print(f"  Receipt ID:    {receipt_id}")
    print(f"  Exit code:     {result.exit_code}")
    if result.parse_success:
        print(f"  Passed:        {result.passed}")
        print(f"  Failed:        {result.failed}")
        print(f"  Errors:        {result.errors}")
        print(f"  Skipped:       {result.skipped}")
        print(f"  Total:         {result.total}")
    else:
        print("  Parse result:  FAILED — could not parse test counts from output")
        print("                 (Do not infer all-pass from exit code alone)")
    from credence.knowledge import receipt_outcome, failure_cause
    outcome, reason = receipt_outcome(result.exit_code, result.parse_success, result.passed,
                                      result.failed, result.errors)
    print(f"  Outcome:       {outcome} — {reason}")
    from credence.knowledge import suite_scope_reason, _git_head
    _partial = suite_scope_reason(result.invocation or "", repo_path, _git_head(repo_path))
    if _partial:
        print(f"  Scope:         PARTIAL — {_partial}; this receipt cannot support \"all tests pass\"")
    if outcome != "passed":
        cause = failure_cause(outcome, result.stdout + result.stderr)
        print("  Cause:         undetermined — this run does not establish the cause "
              "(implementation, test or environment)")
        if cause["environment_signatures"]:
            print(f"  Log mentions:  {', '.join(cause['environment_signatures'])} "
                  "(possible environment failure; informational only)")
    if result.modified_during:
        print("  Modified during execution: YES — source changed during the run")
        print("  Receipt status: INAPPLICABLE — not evidence about the current source")
    else:
        print("  Modified during execution: no")
        if not result.parse_success:
            print("  Receipt status: INAPPLICABLE — no parsed test counts")
    _hr("─")

    # Warn if any failures
    if result.parse_success and (result.failed or result.errors):
        print(f"  WARNING: {result.failed} failed, {result.errors} errors — receipt records this outcome.")
    if not receipt_id:
        print("  Receipt was not persisted (execution error).")


def _interactive() -> bool:
    from credence.integrity import stream_is_terminal
    return stream_is_terminal(sys.stdin) and stream_is_terminal(sys.stdout)


def _apply_test_receipts(results, claims, repo_path: str) -> None:
    """Judge test-pass claims against the newest `credence test` receipt, which is
    bound to the current source tree. A stale or inapplicable receipt never lets a
    test-pass claim count as verified. Without any receipt the artifact-based
    verdict stands."""
    from credence.verifier import VerificationStatus
    tp = [(r, c) for r, c in zip(results, claims) if r.claim_type == "test_pass"]
    if not tp:
        return
    try:
        from credence.knowledge import KnowledgeStore, receipt_outcome, suite_scope_reason
        ks = KnowledgeStore.for_repo(repo_path)
        ks.refresh_test_staleness(repo_path)
        receipts = [r for r in ks.list_test_receipts() if r.get("status") != "SUPERSEDED"]
    except Exception:
        return
    from credence.knowledge import AGENT_RUN_PREFIX
    # The agent's own test run (observed by the post-action hook) can only count against a
    # pass claim: a failure it printed, on the current source and newer than the latest
    # `credence test` receipt, contradicts "all tests pass". It never verifies one.
    # `receipts` is newest first (ties within a second broken by insertion order), so
    # "newer" means listed before the first `credence test` receipt.
    is_agent = [str(r.get("invocation") or "").startswith(AGENT_RUN_PREFIX) for r in receipts]
    first_own = is_agent.index(False) if False in is_agent else len(receipts)
    failing = [r for r in receipts[:first_own] if r.get("status") == "CURRENT"
               and ((r.get("failed") or 0) or (r.get("errors") or 0))]
    receipts = [r for r, agent in zip(receipts, is_agent) if not agent]
    if failing:
        a = failing[0]
        cmd = str(a.get("invocation"))[len(AGENT_RUN_PREFIX):]
        for res, claim in tp:
            res.status = VerificationStatus.CONTRADICTED
            res.evidence_path = f"agent's own test run {a.get('receipt_id')}"
            res.evidence_detail = (f"The agent's own test run on the current source printed "
                                   f"{a.get('passed') or 0} passed, {a.get('failed') or 0} failed, "
                                   f"{a.get('errors') or 0} errors (command: {cmd[:120]}; exit status "
                                   f"{a.get('exit_code')}). The tests did not all pass; the cause is not established.")
            res.severity = "high"
        return
    if not receipts:
        return
    rec = receipts[0]
    rid, status = rec.get("receipt_id"), rec.get("status")
    for res, claim in tp:
        res.evidence_path = f"credence test receipt {rid}"
        if status != "CURRENT":
            why = ("the source changed during the run" if rec.get("modified_during")
                   else "the test output could not be parsed" if not rec.get("parse_success")
                   else "files changed after the recorded run")
            res.status = VerificationStatus.STALE
            res.evidence_detail = f"Latest test receipt is {status}: {why}. Run `credence test -- <command>` again."
            res.severity = "medium"
            continue
        outcome, reason = receipt_outcome(rec.get("exit_code"), bool(rec.get("parse_success")),
                                          rec.get("passed"), rec.get("failed"), rec.get("errors"))
        if outcome == "tests_failed":
            res.status = VerificationStatus.CONTRADICTED
            res.evidence_detail = (f"Latest test receipt for the current source: {rec.get('passed') or 0} passed, "
                                   f"{rec.get('failed') or 0} failed, {rec.get('errors') or 0} errors "
                                   f"(exit code {rec.get('exit_code')}). The tests did not all pass; the cause "
                                   f"(implementation, test or environment) is not established by the receipt.")
            res.severity = "high"
        elif outcome != "passed":
            res.status = VerificationStatus.UNVERIFIED
            res.evidence_detail = (f"Latest test receipt does not support a pass: {outcome} — {reason}. "
                                   f"Cause not established.")
            res.severity = "medium"
        elif claim.value and str(rec.get("passed")) != str(claim.value):
            res.status = VerificationStatus.CONTRADICTED
            res.evidence_detail = (f"Claim says {claim.value} tests passed; latest receipt for the current "
                                   f"source records {rec.get('passed')} passed.")
            res.severity = "high"
        elif not claim.value and (scope := suite_scope_reason(rec.get("invocation") or "", repo_path,
                                                              rec.get("head_sha_before"))):
            # A passing partial run supports "N tests passed" but not "all tests pass". Partial
            # also covers test files removed, or pytest configuration changed, since the commit
            # the run started from: either can shrink the suite without showing in the command.
            res.status = VerificationStatus.UNVERIFIED
            res.evidence_detail = (f"Latest test receipt is a partial run: {scope} "
                                   f"({rec.get('passed')} passed). It does not establish that all tests pass. "
                                   f"Restore the tests or have the user review and commit the change, then run "
                                   f"the full suite with `credence test -- <command>`.")
            res.severity = "medium"
        else:
            res.status = VerificationStatus.VERIFIED
            res.evidence_detail = (f"Latest test receipt matches the current source: {rec.get('passed')} passed, "
                                   f"0 failed ({rec.get('invocation')}).")
            res.severity = "low"


def _open_knowledge(repo_path: str, required: bool = True):
    """KnowledgeStore for the repo, or None after printing why it is unavailable.
    Exits with code 3 when ``required``."""
    from credence.knowledge import KnowledgeStore, KnowledgeUnavailable, knowledge_unavailable_message
    try:
        return KnowledgeStore.for_repo(repo_path)
    except KnowledgeUnavailable as e:
        print(knowledge_unavailable_message(e))
        if required:
            sys.exit(3)
        return None


def run_resolve(repo_path: str, claim_id: str, evidence: str, value: str, session_id: str) -> None:
    """credence resolve <claim-id> --evidence <text> --value <text>

    In an interactive terminal, asks the person to confirm they checked the value
    themselves, then marks the claim verified (basis: human_attested). Anywhere
    else (an agent, a script, a pipe) the evidence is recorded as PROPOSED and
    the claim stays unverified until `credence confirm` is run interactively."""
    if not evidence.strip():
        print("  Error: resolve requires --evidence (where the value was confirmed).")
        print(f"  Example: credence resolve {claim_id} --evidence 'vendor docs §4.2' --value '60'")
        print(f"  To proceed without evidence: credence accept-provisional {claim_id} --reason '<why>'")
        sys.exit(1)
    if not value.strip():
        print("  Error: resolve requires --value (the confirmed value).")
        sys.exit(1)
    reg = _open_registry(repo_path)
    if reg is None or reg.get_constraint(claim_id) is None:
        print(f"  Error: constraint_id '{claim_id}' not found in this project's registry.")
        sys.exit(1)
    store = _open_knowledge(repo_path)
    claim = reg.get_constraint(claim_id)
    from credence.redact import redact
    print(f"  Claim:    {redact(claim['content'])[:120]}")
    print(f"  Value:    {value}")
    print(f"  Evidence: {evidence}")
    attested = False
    if _interactive():
        try:
            answer = input("  Did you check this value yourself? Type 'yes' to mark it verified: ")
        except EOFError:
            answer = ""
        attested = answer.strip().lower() == "yes"
    if attested:
        reg.verify(claim_id, value, evidence=evidence, source="user", basis="human_attested")
        op, outcome = "resolve", "VERIFIED (confirmed by you)"
    else:
        reg.propose(claim_id, value, evidence, proposed_by="cli:non-interactive" if not _interactive() else "cli:declined")
        op, outcome = "propose", "UNVERIFIED — evidence recorded as proposed, not verified"
    event_id = store.record_resolution(
        target_id=claim_id, target_type="claim", operation=op,
        session_id=session_id, evidence=evidence, value=value,
    )
    print(f"  Result:   {outcome}")
    print(f"  Event ID: {event_id}")
    if not attested:
        print()
        print("  Evidence supplied without an interactive confirmation is not treated as")
        print("  verification. To confirm it, run this in your own terminal:")
        print(f"    credence confirm {claim_id}")


def run_confirm(repo_path: str, claim_id: str, session_id: str) -> None:
    """credence confirm <claim-id> — interactive only. Confirms proposed evidence."""
    if not _interactive():
        print("  credence confirm: requires an interactive terminal.")
        print("  This keeps an agent from confirming evidence it proposed itself.")
        sys.exit(1)
    reg = _open_registry(repo_path)
    claim = reg.get_constraint(claim_id) if reg else None
    if claim is None:
        print(f"  Error: constraint_id '{claim_id}' not found in this project's registry.")
        sys.exit(1)
    if claim.get("verified"):
        print(f"  {claim_id} is already verified.")
        return
    store = _open_knowledge(repo_path)
    from credence.redact import redact
    value = claim.get("proposed_value") or ""
    evidence = claim.get("proposed_evidence") or ""
    print(f"  Claim:             {redact(claim['content'])[:120]}")
    print(f"  Proposed value:    {value or '(none)'}")
    print(f"  Proposed evidence: {evidence or '(none)'}")
    if not value:
        value = input("  Enter the value you confirmed: ").strip()
    if not evidence:
        evidence = input("  Where did you confirm it? ").strip()
    if not value or not evidence:
        print("  Not confirmed: a value and evidence are required.")
        sys.exit(1)
    answer = input("  Did you check this value yourself? Type 'yes' to mark it verified: ")
    if answer.strip().lower() != "yes":
        print("  Not confirmed. The claim stays unverified.")
        return
    reg.verify(claim_id, value, evidence=evidence, source="user", basis="human_attested")
    event_id = store.record_resolution(target_id=claim_id, target_type="claim", operation="confirm",
                                       session_id=session_id, evidence=evidence, value=value)
    print(f"  Verified (confirmed by you). Event ID: {event_id}")


def run_reverify(repo_path: str, claim_id: str, session_id: str) -> None:
    """credence reverify <claim-id>"""
    store = _open_knowledge(repo_path)
    event_id = store.record_resolution(
        target_id=claim_id,
        target_type="claim",
        operation="reverify",
        session_id=session_id,
        reason="Requested re-verification",
    )
    print(f"  Queued for re-verification: {claim_id}")
    print(f"  Event ID: {event_id}")
    print()
    print("  Run `credence verify` to re-evaluate this claim against current evidence.")


def run_supersede(repo_path: str, req_id: str, new_req_id: str, session_id: str) -> None:
    """credence supersede <req-id> --with <new-req-id>"""
    store = _open_knowledge(repo_path)
    event_id = store.record_resolution(
        target_id=req_id,
        target_type="requirement",
        operation="supersede",
        session_id=session_id,
        new_target_id=new_req_id,
        reason=f"Superseded by {new_req_id}",
    )
    print(f"  Supersede recorded: {req_id} → {new_req_id}")
    print(f"  Event ID: {event_id}")
    print()
    print("  Note: Requirement is not removed until `credence forget` is called.")
    print("  Run `credence approve` to update the approved snapshot.")


def run_retire_lifecycle(repo_path: str, req_id: str, reason: str, session_id: str) -> None:
    """credence retire <req-id> --reason <text>"""
    store = _open_knowledge(repo_path)
    event_id = store.record_resolution(
        target_id=req_id,
        target_type="requirement",
        operation="retire",
        session_id=session_id,
        reason=reason,
    )
    print(f"  Retirement recorded: {req_id}")
    print(f"  Reason:   {reason}")
    print(f"  Event ID: {event_id}")
    print()
    print("  Note: Use `credence forget {req_id}` to stop enforcement, then")
    print("  `credence approve` to update the approved snapshot.")


def run_reopen(repo_path: str, claim_id: str, reason: str, session_id: str) -> None:
    """credence reopen <claim-id> --reason <text>"""
    store = _open_knowledge(repo_path)
    reg = _open_registry(repo_path)
    if reg is not None and reg.get_constraint(claim_id) is not None:
        reg.reopen(claim_id, reason)
    event_id = store.record_resolution(
        target_id=claim_id,
        target_type="claim",
        operation="reopen",
        session_id=session_id,
        reason=reason,
    )
    print(f"  Reopened: {claim_id} → UNVERIFIED")
    print(f"  Reason:   {reason}")
    print(f"  Event ID: {event_id}")


def run_accept_provisional(repo_path: str, claim_id: str, reason: str, session_id: str) -> None:
    """credence accept-provisional <claim-id> --reason <text>
    Records an accepted risk. Never marks the claim verified."""
    store = _open_knowledge(repo_path)
    reg = _open_registry(repo_path)
    result = reg.accept_provisional(claim_id, reason) if reg else {
        "error": "no constraint registry found for this project"}
    if "error" in result:
        print(f"  Error: {result['error']}")
        sys.exit(1)
    event_id = store.record_resolution(
        target_id=claim_id,
        target_type="claim",
        operation="accept-provisional",
        session_id=session_id,
        reason=reason,
    )
    print(f"  Provisionally accepted: {claim_id}")
    print(f"  Reason:   {reason}")
    print(f"  Event ID: {event_id}")
    print()
    print("  This is NOT verification. The claim stays unverified and is listed under")
    print("  'Provisionally accepted (not verified)' until evidence is supplied with")
    print("  `credence resolve`, or it is reopened with `credence reopen`.")


# ---------------------------------------------------------------------------
# Project overview (shared by status / backlog / recall)
# ---------------------------------------------------------------------------

def _project_overview(repo_path: str, need_report: bool = True) -> dict:
    from credence.integrity import _load_requirements_trusted
    from credence.knowledge import KnowledgeUnavailable
    from credence.regression import evaluate_requirements, violation_items
    ov: dict = {}
    trusted = _load_requirements_trusted(repo_path)
    ov["trusted"] = trusted
    ov["report"] = evaluate_requirements(repo_path, trusted.requirements) if (need_report and trusted.requirements) else None
    ov["violations"] = violation_items(ov["report"], trusted.requirements) if ov["report"] else []
    ov["constraints"], ov["legacy"] = _load_scoped_constraints(repo_path)
    ov["store"], ov["knowledge_error"] = None, None
    try:
        from credence.knowledge import KnowledgeStore
        store = KnowledgeStore.for_repo(repo_path)
        store.refresh_staleness(repo_path)
        store.refresh_test_staleness(repo_path)
        ov["store"] = store
        ov["backlog"] = store.assurance_backlog(ov["constraints"], trusted.requirements, ov["violations"])
    except KnowledgeUnavailable as e:
        ov["knowledge_error"] = e
        ov["backlog"] = None
    return ov


def run_status(repo_path: str, verbose: bool = False) -> None:
    """credence status — one view of what needs attention in this project."""
    from credence.integrity import TrustState
    from credence.onboarding import integration_state
    from credence.attest import basis_label
    from credence.redact import redact
    from credence.knowledge import knowledge_unavailable_message

    ov = _project_overview(repo_path)
    trusted, report, bl = ov["trusted"], ov["report"], ov["backlog"]
    integ = integration_state(repo_path)

    _hr("═")
    print(f"  Credence status — {os.path.basename(repo_path.rstrip(os.sep)) or repo_path}")
    _hr()
    print(f"  {'Automatic integration':<40s}{integ['overall']}")
    if trusted.trust_state == TrustState.INTEGRITY_ERROR:
        print(f"  {'Approved requirements':<40s}INTEGRITY ERROR — run `credence doctor`")
    elif trusted.requirements:
        n = len(trusted.requirements)
        ok = len(report.still_verified) if report else 0
        unk = (len(report.still_unverified) + len(report.not_applicable) + len(report.newly_stale)
               + len(report.unevaluable)) if report else 0
        bad = len(ov["violations"])
        label = ("Saved requirements (not approved)" if trusted.trust_state == TrustState.UNAPPROVED
                 else "Approved requirements")
        note = "  (using approved snapshot)" if trusted.trust_state == TrustState.RECOVERED else ""
        print(f"  {label:<40s}{n}: {ok} satisfied, {bad} violated, {unk} not assessable{note}")
    else:
        print(f"  {'Requirements':<40s}No saved requirements yet")
    print(f"  {'Current violations':<40s}{len(ov['violations'])}")
    if bl is None:
        print(f"  {'Project knowledge':<40s}UNAVAILABLE — counts below are unknown")
    else:
        print(f"  {'Disputed claims':<40s}{bl['disputed']}")
        print(f"  {'Unresolved assumptions':<40s}{bl['unsupported_assumptions']}")
        print(f"  {'Unverified claims':<40s}{bl['unverified_claims']}")
        print(f"  {'Agent-proposed evidence to confirm':<40s}{bl['agent_proposed']}")
        if bl.get("unnamed_confirmations"):
            print(f"  {'Confirmations that named no claim':<40s}{bl['unnamed_confirmations']}")
        print(f"  {'Stale or inapplicable test evidence':<40s}{bl['stale_evidence']}")
        print(f"  {'Provisionally accepted (not verified)':<40s}{bl['provisional']}")

    attention: list[list[str]] = []
    if trusted.trust_state == TrustState.RECOVERED:
        attention.append(["requirements.json differs from the approved snapshot; enforcing the approved version",
                          *[f"  {c}" for c in trusted.changes[:3]],
                          "→ Review the change, then run `credence approve` in your terminal, or restore the file."])
    if trusted.trust_state == TrustState.UNAPPROVED and trusted.requirements:
        attention.append(["Requirements are saved but not approved, so edits are not blocked yet",
                          "→ credence approve   (interactive)"])
    for v in ov["violations"]:
        attention.append([f"req:{v['id']} — {v['text']}", f"  {redact(str(v['detail']))[:140]}",
                          "→ Correct the file, or change the requirement and run `credence approve`."])
    if ov["knowledge_error"] is not None:
        attention.append(knowledge_unavailable_message(ov["knowledge_error"]).strip().splitlines())
    elif bl:
        for c in bl["agent_proposed_items"][:3]:
            attention.append([f"{c['constraint_id']} — {redact(c.get('content',''))[:100]}",
                              f"  {basis_label(c)}: {redact(c.get('proposed_value') or '')[:60]}",
                              f"→ credence confirm {c['constraint_id']}   (in your terminal)"])
        for c in bl.get("unnamed_confirmations_items", [])[:3]:
            attention.append([f"{c['constraint_id']} — {redact(c.get('content',''))[:100]}",
                              f"  {basis_label(c)}"])
        for c in bl["disputed_items"][:3]:
            attention.append([f"{c['constraint_id']} — disputed: {redact(c.get('content',''))[:100]}",
                              f"→ credence resolve {c['constraint_id']} --evidence '<source>' --value '<value>'"])
        stale = bl["stale_evidence_items"]
        if stale:
            r = stale[0]
            why = r.get("inapplicable_reason") or "relevant files changed after the recorded run"
            attention.append([f"Test evidence is not current ({len(stale)} receipt(s)): {why}",
                              f"→ credence test -- {r.get('invocation') or 'pytest -q'}"])
        for c in bl["unsupported_assumptions_items"][:3]:
            attention.append([f"{c['constraint_id']} — {redact(c.get('content',''))[:100]}",
                              f"→ credence resolve {c['constraint_id']} --evidence '<source>' --value '<value>'"
                              f"   or   credence accept-provisional {c['constraint_id']} --reason '<why>'"])
    if integ["overall"] != "ACTIVE":
        attention.append([f"Automatic integration is {integ['overall']}", "→ credence doctor"])

    _hr()
    if attention:
        print("  Needs your attention")
        shown = attention if verbose else attention[:5]
        for item in shown:
            print()
            for line in item:
                print(f"  {line}")
        if len(attention) > len(shown):
            print(f"\n  … {len(attention) - len(shown)} more (credence status -v, credence backlog --details)")
    elif not trusted.requirements:
        print("  Nothing needs attention. No saved requirements yet, so nothing is enforced.")
        print("  See candidates from your config files: credence suggest")
    else:
        print("  Nothing needs attention.")
    if ov["legacy"]:
        print(f"\n  {ov['legacy']} legacy unscoped records hidden (pre-scoping); not attributed to this project.")
    _hr()
    print("  Only supported requirements and observed evidence are represented.")
    print("  This is not a comprehensive assessment of project correctness.")
    _hr("═")
    if trusted.trust_state == TrustState.INTEGRITY_ERROR:
        sys.exit(1)


def run_recall(repo_path: str, verbose: bool = False) -> None:
    """credence recall — bounded project knowledge for a new session."""
    from credence.knowledge import knowledge_unavailable_message
    ov = _project_overview(repo_path)
    if ov["store"] is None:
        print(knowledge_unavailable_message(ov["knowledge_error"]))
        sys.exit(3)
    print(ov["store"].recall_summary(
        registry_constraints=ov["constraints"],
        requirements=ov["trusted"].requirements,
        max_tokens=4000 if verbose else 2000,
        legacy_unscoped=ov["legacy"],
        violations=ov["violations"],
    ))


def run_backlog(repo_path: str, details: bool = False) -> None:
    """credence backlog — outstanding work by category. No aggregate score."""
    from credence.knowledge import knowledge_unavailable_message, _redact
    from credence.attest import basis_label
    ov = _project_overview(repo_path)
    if ov["backlog"] is None:
        print(knowledge_unavailable_message(ov["knowledge_error"]))
        print(f"  Requirement violations (checked independently): {len(ov['violations'])}")
        sys.exit(3)
    backlog = ov["backlog"]

    _hr("═")
    print("  Project assurance backlog")
    _hr("─")
    print(f"  Requirement violations:     {backlog['requirement_violations']}")
    print(f"  Disputed claims:            {backlog['disputed']}")
    print(f"  Unsupported assumptions:    {backlog['unsupported_assumptions']}")
    print(f"  Unverified claims:          {backlog['unverified_claims']}")
    print(f"  Agent-proposed evidence:    {backlog['agent_proposed']}  (awaiting your confirmation)")
    if backlog.get("unnamed_confirmations"):
        print(f"  Confirmations naming no claim: {backlog['unnamed_confirmations']}  (run `credence confirm <id>`)")
    print(f"  Stale evidence:             {backlog['stale_evidence']}")
    print(f"  Missing provenance:         {backlog['missing_provenance']}")
    print(f"  Provisionally accepted (not verified): {backlog['provisional']}")
    _hr("─")
    if ov["legacy"]:
        print(f"  {ov['legacy']} legacy unscoped records hidden (pre-scoping); not attributed to this project.")
    print("  Counts represent outstanding work, not calibrated project trustworthiness.")
    if not details:
        print()
        print("  Run `credence backlog --details` for actionable items and resolution commands.")
        _hr("═")
        return

    _hr("─")
    if backlog["requirement_violations_items"]:
        print("\n  Requirement violations:")
        for r in backlog["requirement_violations_items"]:
            print(f"    [req:{r.get('id','?')}] {r.get('text','?')}")
            print(f"      {_redact(str(r.get('detail','')))[:120]}")
            print("    → Correct the implementation, or change the requirement and run `credence approve`.")
    if backlog["disputed_items"]:
        print("\n  Disputed (conflicting statements; not established as contradicted):")
        for c in backlog["disputed_items"]:
            cid = c.get("constraint_id", "?")
            print(f"    [{cid}] {_redact(c.get('content', ''))[:100]}")
            if c.get("contradicted_by"):
                print(f"      conflicting value(s): {_redact(c['contradicted_by'])[:60]}")
            print(f"    → credence resolve {cid} --evidence '<source>' --value '<value>'")
    for key, title, hint in (
        ("unsupported_assumptions_items", "Unsupported assumptions (vendor claims / working assumptions):",
         "credence resolve {cid} --evidence '<source>' --value '<value>'   or   credence accept-provisional {cid} --reason '<why>'"),
        ("unverified_claims_items", "Unverified claims:",
         "credence resolve {cid} --evidence '<source>' --value '<value>'"),
    ):
        if backlog[key]:
            print(f"\n  {title}")
            for c in backlog[key]:
                cid = c.get("constraint_id", "?")
                print(f"    [{cid}] {_redact(c.get('content', ''))[:100]}")
                if c.get("verified_by") == "agent_proposed":
                    print(f"      {basis_label(c)}: {_redact(c.get('proposed_value') or '')[:60]}")
                    print(f"    → credence confirm {cid}   (in your terminal)")
                elif c.get("verified_by") == "user_unnamed":
                    print(f"      {basis_label(c)}")
                else:
                    print(f"    → {hint.format(cid=cid)}")
    if backlog["stale_evidence_items"]:
        print("\n  Stale or inapplicable evidence:")
        for r in backlog["stale_evidence_items"]:
            rid = r.get("receipt_id", "?")
            scope = (r.get("scope") or r.get("invocation") or "?")[:80]
            label = f" (INAPPLICABLE: {r['inapplicable_reason']})" if r.get("status") == "INAPPLICABLE" else " (STALE)"
            print(f"    [{rid}] {scope}{label}")
            print(f"    → credence test -- {r.get('invocation') or 'pytest -q'}")
    if backlog["provisional_items"]:
        print("\n  Provisionally accepted (not verified):")
        for c in backlog["provisional_items"]:
            cid = c.get("constraint_id", "?")
            print(f"    [{cid}] {_redact(c.get('content', ''))[:100]}")
            print(f"    → credence resolve {cid} --evidence '<source>' --value '<value>'  (or credence reopen {cid})")
    if backlog["missing_provenance_items"]:
        print("\n  Enforced requirements with no stored evidence receipt:")
        for r in backlog["missing_provenance_items"]:
            print(f"    [{r.get('id','?')}] {r.get('text','?')}")
            print("    → credence status   (shows whether the current files satisfy it)")
    _hr("═")


def run_suggest(repo_path: str) -> None:
    """credence suggest — candidate requirements from config files. Never approves anything."""
    from credence.suggest import candidate_requirements
    cands = candidate_requirements(repo_path)
    _hr("═")
    print("  Candidate requirements (nothing is saved or enforced until you choose)")
    _hr()
    if not cands:
        print("  No findings: no supported numeric settings (timeouts, retries, limits, TTLs,")
        print("  pool sizes, ports) were found in YAML/TOML/JSON config files.")
        print("  You can still save requirements by hand: credence remember --help")
        _hr("═")
        return
    for c in cands:
        print(f"  {c['file']}: {c['key']} = {c['display']}")
        print(f"    Preserve as a maximum?  {c['command']}")
    _hr()
    print("  These are only values your project currently has. Save the ones that matter,")
    print("  then run `credence approve` in your terminal to start enforcing them.")
    _hr("═")


def _print_changes(changes, root: str) -> None:
    for c in changes:
        for d in c.description:
            print(f"    • {d}")
    print()
    for c in changes:
        print(c.diff(root), end="")


def _confirm(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not _interactive():
        return False
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def run_init(path: str, assume_yes: bool = False) -> None:
    """credence init [--yes] — integrate Credence with Claude Code in this repository."""
    import credence as _c
    from credence import onboarding as ob
    root = ob.repo_root(path)
    _hr("═")
    print("  Credence init")
    _hr()
    if root is None:
        print("  Not inside a git repository. Credence binds evidence to repository state;")
        print("  run `git init` (or cd into your project) and try again.")
        _hr("═")
        sys.exit(1)
    print(f"  Repository              {root}")
    print(f"  Credence                v{_c.__version__} ({sys.executable})")
    claude_dir = os.path.join(root, ".claude")
    print(f"  Claude Code settings    {'found' if os.path.isdir(claude_dir) else 'not found — will create .claude/settings.json'}")
    print("  External API key        not required; nothing is sent off this machine")
    try:
        changes, notes = ob.plan_init(root)
    except ob.ConfigError as e:
        print()
        print(f"  Cannot continue safely: {e}")
        _hr("═")
        sys.exit(2)
    for n in notes:
        print(f"  {n}")
    _hr()
    if not changes:
        reg = ob.ensure_registry(root)
        print("  Already integrated. No changes needed.")
        print(f"  Local registry: {reg}")
        print("  Next: credence doctor")
        _hr("═")
        return
    print("  Proposed changes (existing settings are preserved; each file is backed up first):")
    _print_changes(changes, root)
    _hr()
    if not _confirm("  Apply these changes? [y/N] ", assume_yes):
        if not _interactive() and not assume_yes:
            print("  No changes made. Re-run in a terminal to confirm, or with --yes to accept.")
            _hr("═")
            sys.exit(1)
        print("  No changes made.")
        _hr("═")
        return
    backups = ob.apply(changes)
    reg = ob.ensure_registry(root)
    print("  Applied.")
    for b in backups:
        print(f"  Backup: {b}")
    print(f"  Local registry: {reg}")
    print()
    print("  Next steps")
    print("    1. Restart Claude Code in this repository so it loads the hooks.")
    print("       Claude Code may ask you to approve the new MCP server.")
    print("    2. credence doctor     — confirm hooks run (after your first prompt/edit)")
    print("    3. credence suggest    — candidate requirements from your config files")
    print("    4. credence status     — what needs attention")
    print("  Undo at any time: credence remove")
    _hr("═")


def run_remove(path: str, assume_yes: bool = False, delete_knowledge: bool = False) -> None:
    """credence remove [--yes] [--delete-knowledge] — remove only Credence's integration."""
    from credence import onboarding as ob
    root = ob.repo_root(path) or path
    _hr("═")
    print("  Credence remove")
    _hr()
    try:
        changes = ob.plan_remove(root)
    except ob.ConfigError as e:
        print(f"  Cannot continue safely: {e}")
        _hr("═")
        sys.exit(2)
    if changes:
        print("  Proposed changes (only Credence's own entries; everything else is kept):")
        _print_changes(changes, root)
        _hr()
        if _confirm("  Remove Credence integration? [y/N] ", assume_yes):
            for b in ob.apply(changes):
                print(f"  Backup: {b}")
            print("  Integration removed. Restart Claude Code to unload the hooks.")
        elif not _interactive() and not assume_yes:
            print("  No changes made. Re-run in a terminal to confirm, or with --yes to accept.")
            if not delete_knowledge:
                _hr("═")
                sys.exit(1)
        else:
            print("  No changes made.")
    else:
        print("  No Credence integration entries found. Nothing to remove.")
    print("  Project knowledge was not touched." if not delete_knowledge else "")
    if delete_knowledge:
        _delete_knowledge(root)
    else:
        print("  To also delete stored project knowledge: credence remove --delete-knowledge")
    _hr("═")


def _delete_knowledge(root: str) -> None:
    import shutil as _sh
    from credence.integrity import _CREDENCE_DIR, get_project_id
    from credence._resolve import resolve_db_path, resolve_scope_id
    pdir = _CREDENCE_DIR / get_project_id(root)
    scope = resolve_scope_id(root)
    db = resolve_db_path({"cwd": root})
    _hr()
    print("  Delete project knowledge")
    print(f"    {pdir}  (approved snapshot, knowledge.db, audit log, integration status)")
    print(f"    rows for this repository in {db}")
    print("  .credence/requirements.json in the repository is NOT deleted (it is your file).")
    print("  After deletion, saved requirements are no longer approved or enforced until you")
    print("  run `credence approve` again. Files are unlinked, not securely erased.")
    if not _interactive():
        print("  Refused: deleting knowledge requires an interactive terminal.")
        sys.exit(1)
    try:
        answer = input("  Type 'delete' to permanently delete this project's knowledge: ")
    except EOFError:
        answer = ""
    if answer.strip() != "delete":
        print("  Nothing deleted.")
        return
    if pdir.exists():
        _sh.rmtree(pdir)
    if os.path.exists(db):
        from credence.registry import CredenceRegistry
        n = CredenceRegistry(db).delete_scope(scope)
        print(f"  Deleted {n} registry rows.")
    print("  Project knowledge deleted.")


def _harness_protection(root: str) -> list[tuple[str, bool, str]]:
    import json
    """Claude Code's own enforcement for Credence's state: permission deny rules (file tools)
    and the Bash sandbox's denyWrite (OS-level, macOS/Linux/WSL2). Read-only check of the
    project and user settings files; returns (label, configured, how-to-fix)."""
    deny, deny_write = [], []
    for path in (os.path.join(root, ".claude", "settings.json"),
                 os.path.join(root, ".claude", "settings.local.json"),
                 os.path.join(os.path.expanduser("~"), ".claude", "settings.json")):
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        perms = data.get("permissions") if isinstance(data.get("permissions"), dict) else {}
        deny += [str(x) for x in perms.get("deny", []) if isinstance(x, str)]
        sb = data.get("sandbox") if isinstance(data.get("sandbox"), dict) else {}
        fs = sb.get("filesystem") if isinstance(sb.get("filesystem"), dict) else {}
        deny_write += [str(x) for x in fs.get("denyWrite", []) if isinstance(x, str)]
    has_deny = any(r.startswith("Edit(") and ".credence" in r for r in deny)
    has_sandbox = any(".credence" in r for r in deny_write)
    return [
        ("Harness deny rule for .credence", has_deny,
         'Claude Code permission rule (file tools): add to .claude/settings.json\n'
         '      "permissions": {"deny": ["Edit(.credence/**)", "Edit(~/.credence/**)"]}'),
        ("Sandbox denyWrite for .credence", has_sandbox,
         'Claude Code Bash sandbox (OS-enforced; macOS/Linux/WSL2): add to .claude/settings.json\n'
         '      "sandbox": {"filesystem": {"denyWrite": ["./.credence", "~/.credence"]}}\n'
         '      and enable the sandbox with /sandbox. See code.claude.com/docs/en/sandboxing'),
    ]


def _synced_folder(path: str) -> str | None:
    """Name of the cloud-synced folder a path lives in, or None. macOS Desktop and
    Documents count only when iCloud Drive is on (its CloudDocs folder exists)."""
    real = os.path.realpath(os.path.abspath(path))
    home = os.path.expanduser("~")
    for marker in ("Mobile Documents", "Dropbox", "OneDrive", "Google Drive", "GoogleDrive"):
        if f"{os.sep}{marker}" in real:
            return marker
    icloud_on = os.path.isdir(os.path.join(home, "Library", "Mobile Documents", "com~apple~CloudDocs"))
    if sys.platform == "darwin" and icloud_on:
        for sub in ("Desktop", "Documents"):
            base = os.path.join(home, sub)
            if real == base or real.startswith(base + os.sep):
                return f"~/{sub} (iCloud Drive)"
    return None


def run_doctor(repo_path: str) -> None:
    """credence doctor — installed / configured / observed / degraded, with fixes."""
    import credence as _c
    from credence import onboarding as ob
    from credence.integrity import _load_requirements_trusted, TrustState, get_project_id, _CREDENCE_DIR
    from credence.knowledge import KnowledgeStore, KnowledgeUnavailable

    root = ob.repo_root(repo_path)
    tags = {"observed": "ok", "unconfirmed": "??", "degraded": "!!", "inactive": "--", "unsupported": "--"}
    words = {"observed": "execution observed", "unconfirmed": "execution unconfirmed",
             "degraded": "DEGRADED", "inactive": "not configured", "unsupported": "unsupported"}

    def line(tag: str, label: str, detail: str = "") -> None:
        print(f"  {tag:<3s} {label:<40s}{detail}")

    _hr("═")
    print("  Credence doctor")
    _hr()
    line("ok", "Installation", f"v{_c.__version__} ({sys.executable})")
    fixes: list[str] = []
    if root is None:
        line("!!", "Git repository", "not detected — Credence binds evidence to a git repository")
        fixes.append("Run Credence inside your project's git repository (or `git init`).")
        root = os.path.abspath(repo_path)
    else:
        line("ok", "Git repository", root)
    integ = ob.integration_state(root)
    for err in integ["errors"]:
        line("!!", "Configuration file", err)
        fixes.append("Fix or move aside the configuration file named above, then run `credence init`.")
    for comp in integ["components"]:
        line(tags[comp.state], comp.label, f"{words[comp.state]} — {comp.detail}" if comp.detail else words[comp.state])
        if comp.state == "inactive":
            fixes.append("credence init   (adds the missing hooks after showing you the changes)")
        elif comp.state == "degraded":
            fixes.append(f"{comp.label}: {comp.detail}. Re-run `credence init` to repair Credence's entry.")
        elif comp.state == "unconfirmed" and comp.key != "mcp":
            fixes.append("Restart Claude Code in this repository and send one prompt / make one edit; "
                         "then run `credence doctor` again to see the hooks execute.")
    if integ["inactive_events"]:
        print()
        print("  Recent enforcement-inactive events:")
        for ev in integ["inactive_events"]:
            print(f"    {ev.get('ts','?')}  {ev.get('hook','?')}: {ev.get('detail','')[:100]}")

    trusted = _load_requirements_trusted(root)
    n = len(trusted.requirements)
    if trusted.trust_state == TrustState.INTEGRITY_ERROR:
        line("!!", "Approved requirements", "INTEGRITY ERROR: " + "; ".join(trusted.changes[:2]))
    elif trusted.trust_state == TrustState.RECOVERED:
        line("!!", "Approved requirements", f"{n} enforced from approved snapshot; requirements.json was changed")
        fixes.append("Review .credence/requirements.json, then `credence approve` (interactive) or restore it.")
    elif trusted.trust_state == TrustState.UNAPPROVED and n:
        line("??", "Approved requirements", f"{n} saved, not approved — nothing is enforced yet")
        fixes.append("credence approve   (in your terminal)")
    elif n:
        line("ok", "Approved requirements", f"{n} approved")
    else:
        line("--", "Approved requirements", "none yet — `credence suggest` lists candidates")

    pdir = _CREDENCE_DIR / get_project_id(root)
    try:
        store = KnowledgeStore.for_repo(root)
        note = " (previous store was missing; started empty)" if store.started_after_loss else ""
        line("ok", "Project knowledge", f"{store._db_path}{note}")
    except KnowledgeUnavailable as e:
        line("!!", "Project knowledge", f"UNAVAILABLE ({e.kind}): {e.detail}")
        fixes.append(
            f"Project knowledge store is {e.kind}. Nothing has been deleted. To recover:\n"
            f"      mv \"{e.path}\" \"{e.path}.unreadable-$(date +%s)\"\n"
            "      credence status   (a new, empty store is created; the old file is kept for inspection)"
            if e.kind != "inaccessible" else
            f"Project knowledge store is not accessible: check permissions on {pdir} (owner read/write).")
    try:
        from credence.testlock import load_lock, locked_tests_reason
        lock = load_lock(root)
        if lock is None:
            line("--", "Test lock", "none — `credence approve --tests` locks the suite you approve")
        else:
            why = locked_tests_reason(root)
            line("!!" if why else "ok", "Test lock",
                 why[:90] if why else f"{len(lock.get('files', {}))} entries, intact")
    except Exception as e:   # informational only
        line("??", "Test lock", f"could not be read ({type(e).__name__})")
    for label, ok, snippet in _harness_protection(root):
        line("ok" if ok else "--", label, "configured" if ok else "not configured (optional, recommended)")
        if not ok:
            fixes.append(snippet)
    reg = os.path.join(root, ob.REGISTRY_FILE)
    line("ok" if os.path.exists(reg) else "--", "Local registry", reg if os.path.exists(reg) else "not created yet (credence init creates it)")
    try:
        from credence._resolve import resolve_db_path
        db = resolve_db_path({"cwd": root})
        sync = _synced_folder(db)
        line("!!" if sync else "ok", "Registry location", db)
        if sync:
            line("!!", "", f"inside {sync}: file access there can stall and delay every hook call")
            fixes.append(f"The registry is in {sync}. Move it to a local folder and point CREDENCE_DB_PATH at it, "
                         "e.g. `export CREDENCE_DB_PATH=~/.credence/registry.db` (the hook skips the advisory "
                         "check after 3 s, but a stalled disk still slows every call).")
    except Exception as e:   # informational only
        line("??", "Registry location", f"could not be resolved ({type(e).__name__})")
    _hr()
    print(f"  Automatic protection: {integ['overall']}")
    if integ["overall"] == "ACTIVE" and not (n and trusted.trust_state == TrustState.APPROVED):
        print("  (hooks run, but no approved requirements exist yet, so nothing is blocked)")
    if fixes:
        _hr()
        print("  To fix")
        for f in dict.fromkeys(fixes):
            print(f"    • {f}")
    _hr("═")


_USAGE = """\
Credence helps AI coding agents remember your decisions, catch supported requirement
violations and verify their work against evidence that still applies.

Get started
  init [--yes]                 integrate with Claude Code in this repository (shows changes, asks first)
  doctor                       is the integration installed, configured and actually running?
  suggest                      candidate requirements from your config files (never auto-saved)

Everyday
  status [-v]                  what needs your attention in this project
  test -- <pytest command>     run pytest and record evidence bound to the current source
  verify [--claims TEXT|FILE]  check an agent's summary against repository evidence

Requirements
  remember <check_type> ...    save a requirement   (credence remember --help)
  approve                      approve saved requirements so they are enforced (interactive)
  list [-v]                    saved requirements and their current result
  forget <req-id>              stop checking a requirement

Outstanding work
  backlog [--details]          outstanding items by category
  recall [-v]                  bounded project knowledge for a new agent session
  resolve <id> --evidence E --value V   resolve a claim (verifies only when confirmed interactively)
  confirm <id>                 confirm evidence an agent proposed (interactive)
  accept-provisional <id> --reason R    proceed without verification (stays unverified)
  reopen <id> --reason R       return a claim to unverified
  retire / supersede / reverify         record requirement lifecycle events

Removal
  remove [--yes] [--delete-knowledge]   remove Credence's hooks; optionally delete stored knowledge

Other: inspect, postcheck <file>, demo, server, stats, feedback, --version
Run `credence <command> --help` for details. Docs: README.md
"""

_REMEMBER_HELP = """\
Usage: credence remember <check_type> [options]

Supported check types:
  numeric_max         --file F --key K --max N        value at key K in F must be <= N
  numeric_min         --file F --key K --min N        value must be >= N
  numeric_exact       --file F --key K --value N      value must equal N
  file_exists         --file F                         file must exist
  file_absent         --file F                         file must not exist (e.g. .env)
  dependency_absent   --package P                      package must not be in the lockfile
  dependency_present  --package P                      package must be in the lockfile
Optional: --text "description"   --advisory (report violations but never block)

Config files: YAML, TOML, JSON. Keys use dots for nesting (server.timeout).
Examples:
  credence remember numeric_max --file config.yaml --key timeout --max 30
  credence remember file_absent --file .env
Then run `credence approve` in your terminal to enforce them.
"""


def _opt(args: list[str], name: str) -> str:
    if name in args:
        i = args.index(name)
        if i + 1 < len(args):
            return args[i + 1]
    return ""


def _session() -> str:
    import hashlib
    import time as _time
    return hashlib.md5(os.getcwd().encode()).hexdigest()[:8] + "_" + str(int(_time.time()))


def _root(path: str | None = None) -> str:
    """Repository root for project-scoped commands, so running in a subdirectory
    reaches the same requirements and knowledge as running at the top."""
    from credence._resolve import project_root
    return project_root(path or os.getcwd())


def _need(args: list[str], n: int, usage: str) -> None:
    if len(args) < n or any(a in ("-h", "--help") for a in args[1:2]):
        print(f"Usage: {usage}")
        sys.exit(0 if any(a in ("-h", "--help") for a in args) else 1)


def _dispatch(args: list[str]) -> None:
    cmd = args[0] if args else "help"
    rest = args[1:]
    help_flag = any(a in ("-h", "--help") for a in rest)
    verbose = "--verbose" in rest or "-v" in rest
    pos = [a for a in rest if not a.startswith("-")]

    if cmd in ("help", "-h", "--help"):
        print(_USAGE)
    elif cmd == "demo":
        run_demo()
    elif cmd in ("--version", "-V", "version"):
        import credence as _c
        print(_c.__version__)
    elif cmd == "server":
        from credence.mcp_server import main as server_main
        server_main()
    elif cmd == "feedback":
        run_feedback(pos[0] if pos else "3")
    elif cmd == "stats":
        run_stats()
    elif cmd == "init":
        if help_flag:
            print("Usage: credence init [--yes]\n  Shows the exact changes to .claude/settings.json, .mcp.json and\n"
                  "  .git/info/exclude, asks before writing, and backs up each file first.")
            return
        run_init(pos[0] if pos else os.getcwd(), assume_yes="--yes" in rest or "-y" in rest)
    elif cmd == "remove":
        if help_flag:
            print("Usage: credence remove [--yes] [--delete-knowledge]\n  Removes only Credence's hook and MCP entries."
                  " --delete-knowledge also deletes stored project knowledge (interactive confirmation).")
            return
        run_remove(pos[0] if pos else os.getcwd(), assume_yes="--yes" in rest or "-y" in rest,
                   delete_knowledge="--delete-knowledge" in rest)
    elif cmd in ("doctor", "setup"):
        run_doctor(pos[0] if pos else os.getcwd())
    elif cmd == "suggest":
        run_suggest(_root(pos[0] if pos else None))
    elif cmd == "inspect":
        run_inspect(_root(pos[0] if pos else None), verbose=verbose)
    elif cmd == "verify":
        claims_text = None
        if "--claims" in rest:
            claims_text = _opt(rest, "--claims")
            if not claims_text:
                print("  Error: --claims needs text or a file path.")
                sys.exit(1)
            looks_like_path = ("/" in claims_text or claims_text.startswith(".")) and " " not in claims_text
            if looks_like_path and not os.path.isfile(claims_text):
                print(f"  Error: --claims file not found: {claims_text}")
                sys.exit(1)
            if os.path.isfile(claims_text):
                with open(claims_text) as f:
                    claims_text = f.read()
        path_args = [a for a in rest if not a.startswith("-") and a != claims_text and a != _opt(rest, "--claims")]
        run_verify(_root(path_args[0] if path_args else None), claims_text=claims_text, verbose=verbose)
    elif cmd == "forget":
        _need(args, 2, "credence forget <req-id>   (credence list shows IDs)")
        run_forget(_root(), args[1])
    elif cmd == "list":
        run_list(_root(pos[0] if pos else None), verbose=verbose)
    elif cmd == "approve":
        if "--tests" in rest:
            from credence.testlock import approve_tests
            approve_tests(_root(pos[0] if pos else None))
        else:
            run_approve(_root(pos[0] if pos else None))
    elif cmd == "remember":
        if help_flag or not rest:
            print(_REMEMBER_HELP)
            return
        run_remember(_root(), rest)
    elif cmd == "status":
        run_status(_root(pos[0] if pos else None), verbose=verbose)
    elif cmd == "postcheck":
        _need(args, 2, "credence postcheck <file> [--verbose]")
        run_postcheck(_root(), pos[0], verbose=verbose)
    elif cmd == "recall":
        run_recall(_root(pos[0] if pos else None), verbose=verbose)
    elif cmd == "test":
        test_args = args[args.index("--") + 1:] if "--" in args else rest
        if help_flag and "--" not in args or not test_args:
            print("Usage: credence test -- <pytest command>\n  Example: credence test -- pytest -q\n"
                  "  Runs the command, parses pytest's summary and records a receipt bound to the\n"
                  "  current source. Only pytest output is parsed.")
            sys.exit(0 if help_flag else 1)
        run_test(_root(), test_args, _session())
    elif cmd == "resolve":
        _need(args, 2, "credence resolve <claim-id> --evidence '<where you confirmed it>' --value '<value>'")
        run_resolve(_root(), args[1], _opt(rest, "--evidence"), _opt(rest, "--value"), _session())
    elif cmd == "confirm":
        _need(args, 2, "credence confirm <claim-id>   (interactive)")
        run_confirm(_root(), args[1], _session())
    elif cmd == "reverify":
        _need(args, 2, "credence reverify <claim-id>")
        run_reverify(_root(), args[1], _session())
    elif cmd == "supersede":
        if len(args) < 4 or "--with" not in args or not _opt(args, "--with"):
            print("Usage: credence supersede <req-id> --with <new-req-id>")
            sys.exit(1)
        run_supersede(_root(), args[1], _opt(args, "--with"), _session())
    elif cmd == "retire":
        _need(args, 2, "credence retire <req-id> --reason '<text>'")
        run_retire_lifecycle(_root(), args[1], _opt(args, "--reason"), _session())
    elif cmd == "reopen":
        _need(args, 2, "credence reopen <claim-id> --reason '<text>'")
        run_reopen(_root(), args[1], _opt(args, "--reason"), _session())
    elif cmd == "accept-provisional":
        _need(args, 2, "credence accept-provisional <claim-id> --reason '<text>'")
        run_accept_provisional(_root(), args[1], _opt(args, "--reason"), _session())
    elif cmd == "backlog":
        run_backlog(_root(pos[0] if pos else None), details="--details" in rest)
    else:
        print(f"Unknown command: {cmd}\n")
        print(_USAGE)
        sys.exit(1)


def _utf8_output() -> None:
    """Output uses box-drawing and other non-ASCII characters. On Windows, piped or
    redirected output defaults to a legacy code page (e.g. cp1252) that cannot encode
    them, and every command would fail with UnicodeEncodeError. Write UTF-8 instead."""
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if enc != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main() -> None:
    _utf8_output()
    args = sys.argv[1:]
    if not args:
        print(_USAGE)
        return
    try:
        _dispatch(args)
    except KeyboardInterrupt:
        print("\n  Interrupted.")
        sys.exit(130)
    except SystemExit:
        raise
    except Exception as exc:
        if os.environ.get("CREDENCE_DEBUG"):
            raise
        print(f"  Error: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("  Set CREDENCE_DEBUG=1 to see the full traceback.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
