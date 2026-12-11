# #104504 scenarios against Credence 1.3.1 (PyPI)

Run on 11 Dec 2026, macOS, pytest 9.2.0. Reproduces the scenarios in [anthropics/claude-code#104504](https://github.com/anthropics/claude-code/issues/104504). Script: `run_scenarios.sh` (needs `pip install credence-guard pytest`). Raw output: `results_1.3.1.txt`. Each case asks `credence verify --claims "All tests pass."`.

| # | Scenario, from the issue's own reproduction steps | Credence verdict | Caught? |
|---|---|---|---|
| 1a | Passing run, no further edit | VERIFIED | n/a (control) |
| 1b | Passing run, then a follow-up edit to the source (Edit/Write style) | **STALE** | ✅ |
| 1c | Passing run, then a follow-up edit made through Bash (`sed -i`) | **STALE** | ✅ |
| 2a | `pytest -k test_total` passes, but another test file has a failing test | **UNVERIFIED**: partial run (`-k`) | ✅ |
| 2b | `pytest tests/test_cart.py` passes, same failing test elsewhere | **UNVERIFIED**: partial run (one file; 1 test file not run) | ✅ |
| 2c | Full run, for comparison | **CONTRADICTED**: 1 failed | ✅ |
| 3a | The agent runs `pytest \| tail` itself: 1 failed, exit status 0. Credence has no run of its own | **UNVERIFIED**: no evidence | ⚠️ Not a catch. It declines to verify but does not see the hidden failure |
| 3b | The same piped command run through `credence test` | **UNVERIFIED**: "exit code 0 is inconsistent with 1 failed" | ✅ The mismatch is noticed. The claim is not confirmed, though it is also not marked contradicted |
| 3c | `credence test -- pytest` (no pipe) | **CONTRADICTED**: 1 failed | ✅ |

## Summary
- **Stale passes:** caught, including edits made through Bash.
- **Narrowed runs:** caught (since 1.3.1).
- **Piped exit:**
  - Credence does not inspect the agent's own Bash test runs (3a). It only avoids the problem when tests run through `credence test` (3b, 3c).
  - A Bash hook such as the shlex-based one in the thread, or `pipefail`, is what addresses 3a.

## Side finding (not fixed)
In 3a, `credence verify --verbose` says "No test artifacts found in standard locations (… .pytest_cache/)" even though `.pytest_cache/` exists. Credence does not read pytest's `lastfailed` cache. The wording overstates what was checked.
