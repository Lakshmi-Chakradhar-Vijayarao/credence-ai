"""Runs the legacy script suite tests/tests.py as one pytest item.

tests/tests.py is a script (check() counters, exit code set under __main__).
Collected directly by pytest it contributed 0 items and its failures were
discarded, so it now runs in a subprocess and its exit status decides the item.
The subprocess inherits the sandbox set up by tests/conftest.py.
"""

import os
import re
import subprocess
import sys

_LEGACY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests.py")


def test_legacy_script_suite(tmp_path):
    assert os.environ.get("CREDENCE_TEST_ROOT"), "conftest sandbox missing"
    proc = subprocess.run([sys.executable, _LEGACY], cwd=tmp_path,
                          capture_output=True, text=True, timeout=600)
    out = proc.stdout + proc.stderr
    counts = dict(re.findall(r"^\s+(Passed|Failed|Skipped|Total):\s+(\d+)", out, re.M))
    failures = re.findall(r"✗ FAIL\s+(.+)", out)
    summary = f"legacy tests.py: {counts}; failures: {failures}"
    print(summary)
    assert counts, "legacy suite printed no result summary:\n" + out[-2000:]
    assert proc.returncode == 0, summary
