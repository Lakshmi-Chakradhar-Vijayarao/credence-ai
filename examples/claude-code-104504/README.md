# #104504 scenarios against Credence 1.3.2

Run on 11 Dec 2026, macOS, pytest 9.2.0. Reproduces the scenarios in [anthropics/claude-code#104504](https://github.com/anthropics/claude-code/issues/104504). Script: `run_scenarios.sh` (needs `pip install credence-guard pytest`). Raw output: `results_1.3.2.txt`. In 3a the script hands the run to Credence's post-action hook exactly as Claude Code does for a Bash call. Each case asks `credence verify --claims "All tests pass."`.

| # | Scenario, from the issue's own reproduction steps | Credence verdict | Caught? |
|---|---|---|---|
| 1a | Passing run, no further edit | VERIFIED | n/a (control) |
| 1b | Passing run, then a follow-up edit to the source (Edit/Write style) | **STALE** | ✅ |
| 1c | Passing run, then a follow-up edit made through Bash (`sed -i`) | **STALE** | ✅ |
| 2a | `pytest -k test_total` passes, but another test file has a failing test | **UNVERIFIED**: partial run (`-k`) | ✅ |
| 2b | `pytest tests/test_cart.py` passes, same failing test elsewhere | **UNVERIFIED**: partial run (one file; 1 test file not run) | ✅ |
| 2c | Full run, for comparison | **CONTRADICTED**: 1 failed | ✅ |
| 3a | The agent runs `pytest \| tail` itself: 1 failed, exit status 0. The post-action hook reads the printed summary | **CONTRADICTED**: "The agent's own test run on the current source printed 1 passed, 1 failed (… exit status 0)". The hook also tells the agent immediately | ✅ (since 1.3.2) |
| 3b | The same piped command run through `credence test` | **UNVERIFIED**: "exit code 0 is inconsistent with 1 failed" | ✅ The mismatch is noticed. The claim is not confirmed, though it is also not marked contradicted |
| 3c | `credence test -- pytest` (no pipe) | **CONTRADICTED**: 1 failed | ✅ |

## Summary
- **Stale passes:** caught, including edits made through Bash.
- **Narrowed runs:** caught (since 1.3.1).
- **Piped exit:** caught when pytest's summary line is still in the output (since 1.3.2).
  - Output cut before the summary (`| head -5`, `| grep -c`) cannot be read.
  - A pass the agent ran itself never verifies a claim; only `credence test` does.

## Side finding (not fixed)
In 3a, `credence verify --verbose` says "No test artifacts found in standard locations (… .pytest_cache/)" even though `.pytest_cache/` exists. Credence does not read pytest's `lastfailed` cache. The wording overstates what was checked.
