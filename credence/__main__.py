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
        print('  Install:  pip install "credence-guard[mcp]"')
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
    events_file = os.path.expanduser("~/.credence/events.jsonl")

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
    events_file = os.path.expanduser("~/.credence/events.jsonl")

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
            freshness = ""
            if ta.is_fresh is True:
                freshness = "  [fresh]"
            elif ta.is_fresh is False:
                freshness = "  [STALE — from older commit]"
            status = "PASS" if ta.failed == 0 and ta.errors == 0 else f"FAIL ({ta.failed} failed, {ta.errors} errors)"
            print(f"    {status:30s}  {ta.passed} passed  {ta.path}{freshness}")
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
    from credence.requirements import load_requirements

    state = inspect_repo(repo_path)
    evidence = find_evidence(repo_path, state.changed_files)

    _hr("═")
    print("  Credence Verify")
    _hr()

    if claims_text:
        claims = extract_claims(claims_text)
        if not claims:
            print("  No verifiable claims found in the provided text.")
            _hr("═")
            return
        print(f"  Extracted {len(claims)} claim(s) from text:")
        results = verify_claims(claims, evidence, state)
    else:
        reqs = load_requirements(repo_path)
        if not reqs:
            print("  No saved requirements. Add one with: credence remember")
            _hr("═")
            return
        print(f"  Checking {len(reqs)} saved requirement(s):")
        results = verify_requirements(reqs, evidence, state)

    print()
    # Group by status
    from credence.verifier import VerificationStatus
    contradicted = [r for r in results if r.status == VerificationStatus.CONTRADICTED]
    stale = [r for r in results if r.status == VerificationStatus.STALE]
    unverified = [r for r in results if r.status == VerificationStatus.UNVERIFIED]
    verified = [r for r in results if r.status == VerificationStatus.VERIFIED]
    na = [r for r in results if r.status == VerificationStatus.NOT_APPLICABLE]

    # Always print contradicted
    if contradicted:
        print(f"  CONTRADICTED ({len(contradicted)}):")
        for r in contradicted:
            print(f"    ✗  {r.claim_text}")
            print(f"       {r.evidence_detail}")
            if r.evidence_path:
                print(f"       evidence: {r.evidence_path}")

    if stale:
        print(f"  STALE ({len(stale)}) — evidence is from an older commit:")
        for r in stale:
            print(f"    ⚠  {r.claim_text}")
            if verbose:
                print(f"       {r.evidence_detail}")

    if unverified:
        print(f"  UNVERIFIED ({len(unverified)}) — no matching evidence found:")
        for r in unverified:
            print(f"    ?  {r.claim_text}")
            if verbose:
                print(f"       {r.evidence_detail}")

    if verified:
        print(f"  VERIFIED ({len(verified)}):")
        for r in verified:
            ev_path = f"  [{r.evidence_path}]" if r.evidence_path else ""
            print(f"    ✓  {r.claim_text}{ev_path}")

    if na:
        print(f"  NOT APPLICABLE ({len(na)})")

    print()
    total = len(results)
    ok = len(verified)
    bad = len(contradicted)
    _hr()
    if bad:
        print(f"  {bad}/{total} CONTRADICTED — agent claims conflict with evidence.")
    elif total == ok:
        print(f"  All {total} claim(s) VERIFIED. Ready to ship.")
    else:
        print(f"  {ok}/{total} verified. {len(unverified)} unverified, {len(stale)} stale.")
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
        if args[i].startswith("--") and i + 1 < len(args):
            key = args[i][2:]
            opts[key] = args[i + 1]
            i += 2
        else:
            i += 1

    req: dict = {"check_type": check_type}
    for k in ("file", "key", "package", "text", "max", "min", "value"):
        if k in opts:
            req[k] = opts[k]

    # Rename --max/--min to match schema field names
    if "max" in req:
        req["maximum"] = float(req.pop("max"))
    if "min" in req:
        req["minimum"] = float(req.pop("min"))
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
    except ValueError as e:
        print(f"  Error: {e}")
        sys.exit(1)


def run_status(repo_path: str, verbose: bool = False) -> None:
    """credence status
    Full epistemic status: saved requirements + regression detection.
    """
    from credence.inspect import inspect_repo, find_evidence
    from credence.regression import regression_report, print_regression_report
    from credence.requirements import load_requirements

    reqs = load_requirements(repo_path)

    _hr("═")
    print("  Credence Status")
    _hr()

    if not reqs:
        print("  No saved requirements.")
        print()
        print("  Save requirements with:")
        print("    credence remember numeric_max --file config.yaml --key timeout --max 30")
        print("    credence remember file_absent --file .env")
        print("    credence remember dependency_absent --package openssl")
        _hr("═")
        return

    state = inspect_repo(repo_path)
    evidence = find_evidence(repo_path, state.changed_files)
    report = regression_report(repo_path, evidence, state)
    print_regression_report(report, verbose=verbose)

    if report.has_violations:
        print()
        print("  Run `credence verify` for full details.")
    _hr("═")


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] == "demo":
        run_demo()
    elif args[0] in ("--version", "-V", "version"):
        import credence as _c
        print(_c.__version__)
    elif args[0] == "server":
        from credence.mcp_server import main as server_main
        server_main()
    elif args[0] == "feedback":
        tag = args[1] if len(args) > 1 else "3"
        run_feedback(tag)
    elif args[0] == "stats":
        run_stats()
    elif args[0] == "inspect":
        rest = args[1:]
        verbose = "--verbose" in rest or "-v" in rest
        rest = [a for a in rest if a not in ("--verbose", "-v")]
        repo_path = rest[0] if rest else os.getcwd()
        run_inspect(repo_path, verbose=verbose)
    elif args[0] == "verify":
        rest = args[1:]
        verbose = "--verbose" in rest or "-v" in rest
        rest = [a for a in rest if a not in ("--verbose", "-v")]
        claims_text = None
        if "--claims" in rest:
            idx = rest.index("--claims")
            if idx + 1 < len(rest):
                claims_text = rest[idx + 1]
                # Could be a file path or inline text
                if os.path.isfile(claims_text):
                    with open(claims_text) as f:
                        claims_text = f.read()
        path_args = [a for a in rest if not a.startswith("--")]
        repo_path = path_args[0] if path_args else os.getcwd()
        run_verify(repo_path, claims_text=claims_text, verbose=verbose)
    elif args[0] == "remember":
        repo_path = os.getcwd()
        run_remember(repo_path, args[1:])
    elif args[0] == "status":
        rest = args[1:]
        verbose = "--verbose" in rest or "-v" in rest
        rest = [a for a in rest if a not in ("--verbose", "-v")]
        repo_path = rest[0] if rest else os.getcwd()
        run_status(repo_path, verbose=verbose)
    else:
        print("Usage: credence <command> [options]")
        print()
        print("  demo                        — 30-second smoke test (no API key needed)")
        print("  server                      — start MCP server")
        print("  inspect [PATH] [-v]         — show changed files, test artifacts, evidence")
        print("  verify [PATH] [--claims F]  — verify agent claims against repo evidence")
        print("  remember <check_type> ...   — save a project requirement")
        print("  status [PATH] [-v]          — check all saved requirements (regression)")
        print("  feedback 1|2|3              — tag last gate block as TP / FP / skip")
        print("  stats                       — false positive rate from real usage")
        print("  --version                   — print installed version")
        print()
        print("  Examples:")
        print("    credence inspect --verbose")
        print("    credence verify --claims 'all 48 tests passed, timeout set to 30s'")
        print("    credence remember numeric_max --file config.yaml --key timeout --max 30")
        print("    credence remember file_absent --file .env")
        print("    credence status")
        sys.exit(1)


if __name__ == "__main__":
    main()
