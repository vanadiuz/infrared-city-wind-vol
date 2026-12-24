"""L2: client for the 3D wind API. One submit path, guarded by a ledger. Keys come from the environment.

usage: python -m heatvol.lbm usage | check <run> | run <run> | resume <run>
"""
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

from .paths import OUT, RESULTS, RUNS, ensure

API = os.environ.get("INFRARED_3D_URL", "")   # address of the 3D solver API, set it in .env
BUDGET = 13          # runs this project may have used in total: 1 (twobox, done) + 12
RETRY = (429, 500, 502, 503, 504)


class ApiError(RuntimeError):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status, self.body = status, body


class Refused(ApiError):
    """422: the request is wrong. No run was used. Fix it, do not retry."""


class SubmitUnclear(RuntimeError):
    """The submit answer was lost. A run may have started: read usage before doing anything else."""


# ---------- transport ----------
def call(method, path, body=None, tries=4, wait=2.0):
    """JSON call. GET and /v1/check are retried. A submit is never retried here."""
    safe = method == "GET" or path == "/v1/check"
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    for n in range(tries if safe else 1):
        req = urllib.request.Request(API + path, method=method, data=data, headers={
            "Authorization": f"Bearer {os.environ['INFRARED_3D_KEY']}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")
            if e.code == 422:
                raise Refused(422, text) from None
            if not (safe and e.code in RETRY and n < tries - 1):
                if not safe and e.code >= 500:
                    raise SubmitUnclear(f"submit answered HTTP {e.code}") from None
                raise ApiError(e.code, text) from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            if not safe:
                raise SubmitUnclear(type(e).__name__) from None
            if n == tries - 1:
                raise
        time.sleep(wait * 2 ** n)


# ---------- ledger ----------
@contextlib.contextmanager
def locked():
    with open(ensure(RUNS / ".lock"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def ledger():
    path = RUNS / "RUNS.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def log(**row):
    row["utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with open(ensure(RUNS / "RUNS.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def canon(x):
    """5 and 5.0 are the same request."""
    if isinstance(x, dict):
        return {k: canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    return x if isinstance(x, (bool, str, type(None))) else float(x)


def digest(request):
    """Hash of what decides the result. Same digest = same run, so it must not be paid twice."""
    return hashlib.sha256(json.dumps(canon(request), sort_keys=True).encode()).hexdigest()[:16]


def last(name, rows=None):
    rows = [r for r in (ledger() if rows is None else rows) if r["name"] == name]
    return rows[-1] if rows else None


# ---------- run ----------
OPEN = ("submitting", "unclear")                     # a run may exist, a person has to look
PAID = ("submitted", "Pending", "Succeeded", "on_disk")
FREE = ("refused", "cleared", "Failed", "superseded")              # only after these; an unchanged Failed request also needs `cleared`


def guard(name, request, budget=BUDGET):
    """Refuse a run that is already paid for, still unclear, or outside the budget."""
    rows, d = ledger(), digest(request)
    for other in {r["name"] for r in rows}:
        event = last(other, rows)["event"]
        same = other == name or any(r.get("digest") == d for r in rows if r["name"] == other)
        if same and event in OPEN:
            raise RuntimeError(f"{other}: an earlier submit is unclear, compare usage with the ledger first")
        if same and event == "Failed" and any(r.get("digest") == d for r in rows if r["name"] == other):
            raise RuntimeError(f"{other}: this exact request failed before. Change it, or add a `cleared` line with the reason")
        if same and event in PAID:
            raise RuntimeError(f"already sent as {other}, state {event}: use its result or resume it")
    for f in RUNS.glob("*.request.json"):            # requests from before the ledger had digests
        other = f.name.removesuffix(".request.json")
        event = (last(other, rows) or {}).get("event")
        if event not in FREE and digest(json.loads(f.read_text())) == d:
            raise RuntimeError(f"already sent as {other}: the same request is on disk in {f.name}")
    if (RESULTS / name / "manifest.json").exists():
        raise RuntimeError(f"already sent as {name}: results/{name} exists")
    budget = min(budget, BUDGET)                     # a caller can lower the limit, never raise it
    used = call("GET", "/v1/usage")
    if used["runs_used"] >= budget:
        raise RuntimeError(f"budget: {used['runs_used']} of {budget} used, ask the owner")
    return used


def submit(name, request, question, budget=BUDGET):
    if len((question or "").strip()) < 20:
        raise ValueError("write down the question this run answers")
    with locked():
        guard(name, request, budget)
        call("POST", "/v1/check", request)
        log(name=name, event="submitting", digest=digest(request), question=question)
        ensure(RUNS / f"{name}.request.json").write_text(json.dumps(request))
        try:
            job = call("POST", "/v1/jobs/lbm-wind", request)
        except Refused as e:
            log(name=name, event="refused", error=e.body[:500])
            raise
        except SubmitUnclear as e:
            log(name=name, event="unclear", error=str(e))
            raise
        log(name=name, event="submitted", call_id=job["call_id"], digest=digest(request), question=question)
    return job["call_id"]


def wait(name, call_id, limit=1200, step=5):
    t = time.time()
    while True:
        s = call("GET", f"/v1/jobs/{call_id}")
        if s["status"] != "Pending":
            log(name=name, event=s["status"], call_id=call_id, seconds=round(time.time() - t), error=s.get("error"),
                solver_s=(s.get("timing_s") or {}).get("solver"),
                digest=(last(name) or {}).get("digest"))
            return s
        if time.time() - t > limit:
            raise TimeoutError(f"{name} still pending: python -m heatvol.lbm resume {name}")
        time.sleep(step)


def fetch(name, call_id):
    """Download all files, check them against the manifest. Existing good files are kept."""
    out = (RESULTS / name).resolve()
    urls = call("GET", f"/v1/jobs/{call_id}/results")["files"]
    order = sorted(urls, key=lambda p: p != "manifest.json")
    sums = {}
    for path in order:
        target = (out / path).resolve()
        if not target.is_relative_to(out):
            raise RuntimeError(f"unsafe path {path}")
        want = sums.get(path)
        if want and target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == want:
            continue
        for n in range(3):
            with urllib.request.urlopen(urls[path], timeout=300) as r:
                data = r.read()
            if want is None or hashlib.sha256(data).hexdigest() == want:
                break
        else:
            raise RuntimeError(f"{path}: checksum differs after 3 downloads")
        tmp = ensure(target).with_suffix(target.suffix + ".part")
        tmp.write_bytes(data)
        tmp.rename(target)
        if path == "manifest.json":
            sums = {k: v["sha256"] for k, v in json.loads(data)["files"].items()}
    return out


def run(name, request, question, budget=BUDGET, step=5):
    call_id = submit(name, request, question, budget)
    return finish(name, call_id, step)


def finish(name, call_id, step=5):
    s = wait(name, call_id, step=step)
    if s["status"] != "Succeeded":
        raise RuntimeError(f"{name} failed on the GPU and counts as a run: {s.get('error')}")
    out = fetch(name, call_id)
    backup(name)
    log(name=name, event="on_disk", call_id=call_id, digest=(last(name) or {}).get("digest"))
    return out


def backup(name):
    """Second copy: the server deletes its files after 7 days, and a lost folder costs a run."""
    to = OUT / "raw-backup" / name
    files = json.loads((RESULTS / name / "manifest.json").read_text())["files"]
    for path in ["manifest.json", *files]:           # only server files: other lanes write into the same folder
        shutil.copy2(RESULTS / name / path, ensure(to / path))
    req = RUNS / f"{name}.request.json"
    if req.exists():
        shutil.copy2(req, to / "request.json")
    for path, m in files.items():
        if hashlib.sha256((to / path).read_bytes()).hexdigest() != m["sha256"]:
            raise RuntimeError(f"backup of {name}/{path} is damaged")
    return to


def supersede(name, reason):
    """Move results and backup to _superseded/, never delete, and free the name for a run with corrected geometry."""
    if len((reason or "").strip()) < 20:
        raise ValueError("write down why this run is replaced")
    pairs = [(root / name, root / "_superseded" / name) for root in (RESULTS, OUT / "raw-backup")]
    with locked():
        if (last(name) or {}).get("event") != "on_disk" or any(not a.exists() or b.exists() for a, b in pairs):
            raise RuntimeError(f"{name}: not on disk with a backup, or already superseded once")
        for a, b in pairs:
            shutil.move(a, ensure(b))
        log(name=name, event="superseded", reason=reason)


def resume(name):
    """After a crash or a timeout: continue from the ledger, never submit again."""
    ids = [r["call_id"] for r in ledger() if r["name"] == name and r.get("call_id")]
    if not ids:
        raise RuntimeError(f"{name} has no call id in the ledger")
    return finish(name, ids[-1])


if __name__ == "__main__":
    cmd, *arg = sys.argv[1:]
    if cmd == "usage":
        print(json.dumps(call("GET", "/v1/usage"), indent=1))
    elif cmd == "resume":
        print(resume(arg[0]))
    else:
        from .runplan import PLAN, request_for
        spec = PLAN[arg[0]]
        req = request_for(arg[0])
        if cmd == "check":
            print(call("POST", "/v1/check", req), len(json.dumps(req)), "bytes")
        elif cmd == "run":
            print(run(arg[0], req, spec["question"]))
