"""Run the test suite in parallel parts, one pytest process per lane, and say which lane owns each failure.

usage: python scripts/test_lanes.py [lane ...] [--jobs 3] [pytest options after --]
exit 0 if every part passed. A lane without tests is not listed: look at the list, not only at the last line."""
import argparse
import collections
import concurrent.futures as cf
import os
import pathlib
import re
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]


def parts():
    out = collections.defaultdict(list)
    for p in sorted((REPO / "tests").glob("test_*.py")):
        m = re.match(r"test_(l\d+[ab]?)(?:_|\.)", p.name)
        out[m[1].upper() if m else "?"].append(p)
    return out


def run(lane, files, options):
    t = time.time()
    env = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", **os.environ}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", "-rfE", *options, *map(str, files)],
                       cwd=REPO, env=env, capture_output=True, text=True)
    return lane, r.returncode, r.stdout + r.stderr, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lanes", nargs="*")
    ap.add_argument("--jobs", type=int, default=3)
    own, _, options = " ".join(sys.argv[1:]).partition(" -- ")
    a = ap.parse_args(own.split())
    todo = {k: v for k, v in parts().items() if not a.lanes or k in [x.upper() for x in a.lanes]}
    if not todo:
        sys.exit("no tests found")
    bad = []
    with cf.ThreadPoolExecutor(a.jobs) as pool:
        for job in cf.as_completed([pool.submit(run, k, v, options.split()) for k, v in todo.items()]):
            lane, code, text, seconds = job.result()
            last = text.strip().splitlines()[-1] if text.strip() else "no output"
            print(f"{'PASS' if code == 0 else 'FAIL'}  {lane:4s} {seconds:5.0f} s  {last}", flush=True)
            if code:
                bad.append(lane)
                print("\n".join("        " + s for s in text.splitlines() if s.startswith(("FAILED", "ERROR", "E  "))), flush=True)
    print(f"failed parts: {', '.join(sorted(bad))}" if bad else "all parts green")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
