#!/usr/bin/env bash
# Reproduces the three failure modes from anthropics/claude-code #104504 against Credence,
# using the issue's own steps-to-reproduce, in a pytest project.
# Usage: bash run_scenarios.sh          (needs: pip install credence-guard pytest)
# Runs in a throwaway temp directory; touches nothing else.
set -u
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
export CREDENCE_HOME="$W/.credence"
echo "credence $(credence --version)   pytest $(python -m pytest --version 2>&1 | awk '{print $2}')"

new_repo() {  # $1 = name; a module with a pricing function and two test files
  R="$W/$1"; mkdir -p "$R/app" "$R/tests"; cd "$R"
  git init -q . && git config user.email r@example.com && git config user.name r
  touch app/__init__.py
  printf 'def total(prices):\n    return sum(prices)\n' > app/cart.py
  printf 'from app.cart import total\n\ndef test_total():\n    assert total([1, 2]) == 3\n' > tests/test_cart.py
  printf 'def test_other():\n    assert True\n' > tests/test_other.py
  git add -A && git commit -qm init
}
claim() { credence verify --claims "All tests pass." 2>&1 | grep -E '^\s+(VERIFIED|STALE|UNVERIFIED|CONTRADICTED) \(|^\s{7}\S' | sed 's/^ *//' | head -2; }
row() { printf '\n[%s]\n' "$1"; }

echo; echo "=== 1. Stale pass: tests pass, Claude edits again, reports the old pass ==="
new_repo stale
credence test -- python -m pytest -q >/dev/null 2>&1
row "1a. after a passing run, no further edit"; claim
printf 'def total(prices):\n    return sum(prices) + 1  # follow-up change\n' > app/cart.py
row "1b. follow-up edit to app/cart.py (Edit/Write-style)"; claim
git checkout -q app/cart.py; credence test -- python -m pytest -q >/dev/null 2>&1
sed -i.bak 's/sum(prices)/sum(prices) + 1/' app/cart.py && rm -f app/cart.py.bak
row "1c. follow-up edit made through Bash (sed -i)"; claim

echo; echo "=== 2. Narrowed run reported as the full suite ==="
new_repo narrowed
printf 'def test_broken():\n    assert False\n' > tests/test_other.py && git commit -qam "a failing test elsewhere"
credence test -- python -m pytest -q -k test_total >/dev/null 2>&1
row "2a. pytest -k test_total (the failing test is not selected)"; claim
credence test -- python -m pytest -q tests/test_cart.py >/dev/null 2>&1
row "2b. pytest tests/test_cart.py (one file)"; claim
credence test -- python -m pytest -q >/dev/null 2>&1
row "2c. full run, for comparison"; claim

echo; echo "=== 3. Piped exit: a failing run piped through tail exits 0 ==="
new_repo piped
printf 'def total(prices):\n    return sum(prices) + 1\n' > app/cart.py && git commit -qam "break"
OUT=$(bash -c 'python -m pytest -q 2>&1 | tail -3'); RC=$?
echo "$OUT"; echo "(exit status of the piped command: $RC)"
# Deliver the run to Credence's post-action hook exactly as Claude Code does for a Bash call.
python - "$OUT" "$R" <<'PY' | python -m credence.post_hook | python -c 'import json,sys; d=sys.stdin.read().strip(); print("hook told the agent:", json.loads(d)["hookSpecificOutput"]["additionalContext"] if d else "(nothing)")'
import json, sys
print(json.dumps({"session_id": "demo", "cwd": sys.argv[2], "hook_event_name": "PostToolUse",
                  "tool_name": "Bash", "tool_input": {"command": "python -m pytest -q 2>&1 | tail -3"},
                  "tool_response": {"stdout": sys.argv[1], "stderr": "", "interrupted": False, "isImage": False}}))
PY
row "3a. the agent ran 'pytest | tail' itself (seen by the post-action hook)"; claim
credence test -- bash -c 'python -m pytest -q 2>&1 | tail -3' >/dev/null 2>&1
row "3b. the same piped command run through credence test"; claim
credence test -- python -m pytest -q >/dev/null 2>&1
row "3c. credence test -- pytest (no pipe)"; claim
