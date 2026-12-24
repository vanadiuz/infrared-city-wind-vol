"""Shared test setup (lane L8b). Three rules for every test, whoever wrote it:

1. HEATVOL_ROOT points to a private copy of data/, results/ and runs/, so a forgotten tmp_path does no harm.
2. A write into the real tree fails the test, even if the code under test swallows the exception.
3. No key in the environment and no connection except to this computer.

Read real files through heatvol.paths (the copy) or paths.REPO (the original, read only).
"""
import atexit
import importlib.util
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent


def private_copy(name):
    source, target = REPO / name, ROOT / name
    if not source.exists():
        target.mkdir(parents=True)
    elif sys.platform != "darwin" or subprocess.run(["cp", "-cR", source, target], capture_output=True).returncode:
        shutil.copytree(source, target, dirs_exist_ok=True)               # on a Mac `cp -c` shares the blocks: instant


# This must happen before any test module imports heatvol, because heatvol.paths reads HEATVOL_ROOT once.
ROOT = pathlib.Path(tempfile.mkdtemp(prefix="heatvol-test-")).resolve()
atexit.register(shutil.rmtree, ROOT, ignore_errors=True)
for part in ("data", "results", "runs"):
    private_copy(part)
os.environ.update(HEATVOL_ROOT=str(ROOT), HEATVOL_GUARD_REPO=str(REPO), MPLBACKEND="Agg")
os.environ["PYTHONPATH"] = os.pathsep.join([str(HERE / "guard"), str(REPO / "src"), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
KEYS = [k for k in os.environ if k.startswith("INFRARED_")]
for k in KEYS:
    del os.environ[k]
for p in (REPO / "src", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

spec = importlib.util.spec_from_file_location("heatvol_guard", HERE / "guard/sitecustomize.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes more than 5 s; leave out with -m 'not slow'")


@pytest.fixture(autouse=True)
def no_side_effects():
    before = len(guard.violations)
    yield
    new = guard.violations[before:]
    if new:
        pytest.fail("; ".join(dict.fromkeys(new)), pytrace=False)


@pytest.fixture
def expected_violations():
    """For the tests of the guard itself: read the list, then it is emptied so that the test can pass."""
    before = len(guard.violations)
    yield guard.violations
    del guard.violations[before:]


@pytest.fixture
def repo():
    return REPO
