"""Safety net for tests: no write into the real project tree, no connection to another computer.

conftest.py installs it in the pytest process. Python subprocesses that a test starts load it by themselves, because
tests/guard is first on PYTHONPATH (Python imports a module with this name at start). With HEATVOL_GUARD=network only the
network part works: scripts/run_all.sh uses it to prove that a rebuild makes no paid call. It prevents accidents, not attacks:
Node, Chrome, curl and `python -I` do not see it.
"""
import os
import sys

REPO = os.path.realpath(os.environ.get("HEATVOL_GUARD_REPO") or os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE = {"__pycache__", ".pytest_cache"}
LOCAL = {"127.0.0.1", "::1", "localhost", "", None, "0.0.0.0"}
WRITE = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
CHANGES = {                                          # event: (position of a path, position of its dir_fd or None)
    "os.mkdir": [(0, 2)], "os.remove": [(0, 1)], "os.rmdir": [(0, 1)], "os.truncate": [(0, None)],
    "os.rename": [(0, 2), (1, 3)], "os.link": [(1, 3)], "os.symlink": [(1, 2)]}
NETWORK_ONLY = os.environ.get("HEATVOL_GUARD") == "network"
violations = []


class Blocked(PermissionError):
    pass


def stop(text):
    violations.append(text)
    raise Blocked(text)


def folder_of(fd):
    """The folder behind an open directory. shutil.rmtree passes bare file names together with such a number."""
    if sys.platform == "darwin":
        import fcntl
        return fcntl.fcntl(fd, 50, b"\0" * 1024).rstrip(b"\0").decode()      # F_GETPATH
    return os.readlink(f"/proc/self/fd/{fd}")


def in_repo(path, fd=None):
    if NETWORK_ONLY or not isinstance(path, (str, bytes, os.PathLike)):
        return False                                                         # NETWORK_ONLY, or an open file number
    p = os.fsdecode(path)
    p = os.path.realpath(os.path.join(folder_of(fd), p) if isinstance(fd, int) and fd >= 0 else p)
    return p.startswith(REPO + os.sep) and not CACHE & set(p.split(os.sep))


def hook(event, args):
    if event == "open":
        if args[2] is not None and args[2] & WRITE and in_repo(args[0]):
            stop(f"test tried to write into the real tree: {os.path.relpath(os.fsdecode(args[0]), REPO)}")
    elif event in CHANGES:
        for i, k in CHANGES[event]:
            if in_repo(args[i], None if k is None else args[k]):
                stop(f"test tried {event} in the real tree: {os.fsdecode(args[i])}")
    elif event in ("socket.connect", "socket.sendto"):
        address = args[1]
        if isinstance(address, tuple) and address[0] not in LOCAL:
            stop(f"blocked: tried to reach {address[0]}")
    elif event == "socket.getaddrinfo":
        host = args[0].decode() if isinstance(args[0], bytes) else args[0]
        if host not in LOCAL:
            stop(f"blocked: tried to look up {host}")


if not getattr(sys, "_heatvol_guard", False):
    sys._heatvol_guard = True
    sys.addaudithook(hook)
