"""Search every file that could be shared for an API key. Prints file names and the kind of match, never the match.

usage: python scripts/keyscan.py [path ...]        default: the whole project
Two methods. (1) The values of all *KEY* variables in .env: whole, first 16 characters, base64 and URL form. (2) Patterns
of common keys and of signed download links. Text inside .gz, .npz, .zip and .pdf is searched too.
exit 0 clean, 1 something found, 2 not a full scan: no key in .env to compare with, a wrong path, or a file that could not
be read. Other programs may delete files during the scan: such a file is named and skipped, and the scan is not clean.
Not found: a key in an image, or a foreign key with an unusual format.
"""
import base64
import gzip
import os
import pathlib
import re
import sys
import urllib.parse
import zipfile

REPO = pathlib.Path(__file__).resolve().parents[1]
SKIP = {".venv", "node_modules", ".git", "__pycache__", ".pytest_cache"}       # installed or generated, never handed in
PATTERNS = [re.compile(p) for p in (
    rb"Bearer\s+[A-Za-z0-9_\-.=]{16,}",
    rb"-----BEGIN [A-Z ]*PRIVATE KEY",
    rb"\bsk-[A-Za-z0-9_\-]{20,}",
    rb"\bAKIA[0-9A-Z]{16}\b",
    rb"\bgh[pousr]_[A-Za-z0-9]{30,}",
    rb"X-Amz-Signature=[0-9a-f]{20,}",
    rb"INFRARED_\w*KEY\s*[=:]\s*[\"']?(?!your)[A-Za-z0-9_\-]{12,}")]


def env_keys(env):
    keys = []
    for line in env.read_text().splitlines() if env.exists() else []:
        name, _, value = line.partition("=")
        value = value.strip().strip("\"'")
        if "KEY" in name and len(value) >= 8:
            keys.append(value)
    return keys


def forms(keys):
    out = set()
    for k in keys:
        b = k.encode()
        out |= {b, base64.b64encode(b).rstrip(b"="), urllib.parse.quote(k, safe="").encode()}
        if len(b) >= 32:
            out.add(b[:16])                                                  # "abc..." in a log is half a leak
    return out


def contents(path):
    raw = path.read_bytes()
    yield raw
    try:
        if path.suffix == ".gz":
            yield gzip.decompress(raw)
        elif path.suffix in (".npz", ".zip"):
            with zipfile.ZipFile(path) as z:
                yield from (z.read(n) for n in z.namelist())
        elif path.suffix == ".pdf":
            from pypdf import PdfReader
            pdf = PdfReader(path)
            yield str(pdf.metadata).encode()
            yield from ((page.extract_text() or "").encode() for page in pdf.pages)
    except (OSError, EOFError, zipfile.BadZipFile):
        pass                                                                 # damaged or half written: raw bytes were searched


def files(top):
    if top.is_file():
        return [top]
    found = []
    for folder, names, plain in os.walk(top):                                # a folder that disappears is just not listed
        names[:] = [n for n in names if n not in SKIP]
        found += [pathlib.Path(folder) / n for n in plain]
    return sorted(found)


def scan(tops, keys, env=REPO / ".env", unread=None):
    """[(path, kind)], one entry per file and kind. Files that could not be read are appended to `unread`."""
    needles, hits = forms(keys), []
    unread = [] if unread is None else unread
    for top in tops:
        for p in files(top):
            if p == env:
                continue
            kinds = set()
            try:
                for blob in contents(p):
                    kinds |= {"key from .env"} if any(n in blob for n in needles) else set()
                    kinds |= {"looks like a key"} if any(r.search(blob) for r in PATTERNS) else set()
            except OSError as e:
                unread.append((p, type(e).__name__))
            hits += [(p, k) for k in sorted(kinds)]
    return hits


def main(args):
    keys = env_keys(REPO / ".env")
    tops = [pathlib.Path(a).resolve() for a in args] or [REPO]
    missing = [t for t in tops if not t.exists()]
    if missing:
        print("not found:", *missing)
        return 2
    unread = []
    hits = scan(tops, keys, unread=unread)
    for path, kind in hits:
        print(f"{path}: {kind}")
    for path, why in unread:
        print(f"{path}: NOT READ ({why})")
    print(f"{len(hits)} finding(s), compared with {len(keys)} key(s) from .env" + (f", {len(unread)} file(s) not read: scan again" if unread else ""))
    return 1 if hits else 2 if unread or not keys else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
