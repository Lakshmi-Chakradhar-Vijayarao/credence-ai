"""Session-wide isolation: no test may read or write the developer's real Credence state.

Runs before any test module is imported, so module-level path constants
(integrity._CREDENCE_DIR, hooks._EVENTS_DIR) and lazily created registries
all resolve inside a throwaway directory. Subprocesses inherit the same env.

Three layers:
  1. HOME / CREDENCE_HOME / CREDENCE_DB point into a throwaway root.
  2. CREDENCE_TEST_ROOT makes CredenceRegistry and KnowledgeStore refuse to open
     any database outside that root or the system temp dir (credence._resolve),
     so a test that passes the default relative path fails instead of writing to
     the repository's live epistemic_registry.db. Subprocesses inherit it.
  3. The live state (repository registry, real ~/.credence) is fingerprinted at
     session start and end; any change fails the run.
"""

import hashlib
import os
import shutil
import sqlite3
import tempfile

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REAL_HOME = os.path.expanduser("~")
_LIVE_DB = os.path.join(_REPO_ROOT, "epistemic_registry.db")
_LIVE_CREDENCE = os.environ.get("CREDENCE_HOME") or os.path.join(_REAL_HOME, ".credence")


def _live_fingerprint() -> dict:
    """Content fingerprint of the live registry and ~/.credence, read-only."""
    fp: dict = {}
    if os.path.exists(_LIVE_DB):
        try:
            con = sqlite3.connect(f"file:{_LIVE_DB}?mode=ro", uri=True)
            tables = [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
            for t in tables:
                rows = con.execute(f'SELECT * FROM "{t}"').fetchall()
                h = hashlib.sha256(repr(sorted(map(repr, rows))).encode()).hexdigest()
                fp[f"db:{t}"] = (len(rows), h)
            con.close()
        except sqlite3.Error as e:
            fp["db:error"] = str(e)
    else:
        fp["db"] = "absent"
    if os.path.isdir(_LIVE_CREDENCE):
        for dirpath, dirnames, filenames in os.walk(_LIVE_CREDENCE):
            dirnames.sort()
            for f in sorted(filenames):
                p = os.path.join(dirpath, f)
                try:
                    st = os.stat(p)
                    fp[f"home:{os.path.relpath(p, _LIVE_CREDENCE)}"] = (st.st_size, st.st_mtime_ns)
                except OSError:
                    pass
    return fp


_LIVE_BEFORE = _live_fingerprint()

_ISOLATED_ROOT = tempfile.mkdtemp(prefix="credence-test-home-")

# Git identity must survive the HOME redirect for tests that commit in temp repos.
for _k, _v in (("GIT_AUTHOR_NAME", "Credence Test"), ("GIT_AUTHOR_EMAIL", "test@example.invalid"),
               ("GIT_COMMITTER_NAME", "Credence Test"), ("GIT_COMMITTER_EMAIL", "test@example.invalid")):
    os.environ.setdefault(_k, _v)
os.environ["GIT_CONFIG_NOSYSTEM"] = "1"

os.environ["HOME"] = _ISOLATED_ROOT
os.environ["USERPROFILE"] = _ISOLATED_ROOT   # Windows: Path.home() reads USERPROFILE
os.environ["CREDENCE_HOME"] = os.path.join(_ISOLATED_ROOT, ".credence")
os.environ["CREDENCE_DB"] = os.path.join(_ISOLATED_ROOT, "epistemic_registry.db")
os.environ["CREDENCE_TEST_ROOT"] = _ISOLATED_ROOT
for _k in ("CREDENCE_DB_PATH", "CREDENCE_REGISTRY_PATH", "CREDENCE_SESSION_ID"):
    os.environ.pop(_k, None)


def pytest_sessionfinish(session, exitstatus):
    after = _live_fingerprint()
    if after != _LIVE_BEFORE:
        changed = sorted(k for k in set(after) | set(_LIVE_BEFORE)
                         if after.get(k) != _LIVE_BEFORE.get(k))
        msg = ("\nCREDENCE LIVE-STATE CHECK FAILED: the test run changed live state "
               f"outside the sandbox: {changed[:10]}\n"
               "(If a live Credence server or hook was in use during the run, rerun with it idle.)")
        print(msg)
        session.exitstatus = 1
    else:
        print("\nCredence live-state check: repository registry and ~/.credence unchanged.")


def pytest_unconfigure(config):
    shutil.rmtree(_ISOLATED_ROOT, ignore_errors=True)
