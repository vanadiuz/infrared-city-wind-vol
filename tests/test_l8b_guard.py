"""The safety net itself: a net that nobody tested is decoration."""
import os
import shutil
import socket
import subprocess
import sys

import pytest

from heatvol import paths


def test_heatvol_writes_into_a_private_copy(repo):
    assert paths.ROOT != repo and repo not in paths.ROOT.parents
    assert paths.REPO == repo
    (paths.OUT / "x").parent.mkdir(parents=True, exist_ok=True)
    (paths.OUT / "x").write_text("fine")


@pytest.mark.parametrize("name", ["results/planted.txt", "runs/RUNS.jsonl", "out/planted.txt"])
def test_a_write_into_the_real_tree_is_stopped(repo, expected_violations, name):
    with pytest.raises(PermissionError):
        (repo / name).open("a")
    assert expected_violations and not (repo / "results/planted.txt").exists()


def test_a_swallowed_write_still_leaves_a_trace(repo, expected_violations):
    n = len(expected_violations)
    try:
        (repo / "results/planted_dir").mkdir()
    except OSError:
        pass
    assert len(expected_violations) == n + 1


def test_reading_the_real_tree_is_allowed(repo):
    assert (repo / "design/CONTRACT.md").read_text()


def test_no_connection_leaves_this_computer(expected_violations):
    with pytest.raises(PermissionError):
        socket.create_connection(("example.com", 443), timeout=1)
    with pytest.raises(PermissionError):
        socket.socket().connect(("192.0.2.1", 443))


def test_loopback_is_allowed():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        socket.create_connection(server.getsockname(), timeout=2).close()


def test_python_subprocesses_have_the_same_net(repo):
    def run(code):
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stderr
    assert "real tree" in run(f"open({str(repo / 'results/planted.txt')!r}, 'w')")
    assert "tried to look up" in run("import urllib.request as u; u.urlopen('http://example.com', timeout=1)")


def test_no_key_in_the_environment():
    assert not [k for k in os.environ if k.startswith("INFRARED_")]


def test_deleting_a_temporary_folder_is_not_confused_with_the_real_tree(tmp_path):
    """shutil.rmtree passes names relative to an open folder. The first version of the net resolved them against the
    current directory and accused two innocent tests of lane L8a."""
    (tmp_path / "a/results").mkdir(parents=True)
    (tmp_path / "a/results/README.md").write_text("x")
    shutil.rmtree(tmp_path / "a")


def test_a_delete_through_an_open_folder_is_stopped(repo, expected_violations):
    fd = os.open(repo / "design", os.O_RDONLY)
    try:
        with pytest.raises(PermissionError):
            os.remove("no-such-file-l8b", dir_fd=fd)
    finally:
        os.close(fd)


def test_network_only_mode_still_blocks_the_network():
    code = "import urllib.request as u; u.urlopen('http://example.com', timeout=1)"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "HEATVOL_GUARD": "network"})
    assert "tried to look up" in r.stderr
