"""Keys used here are invented. The real .env is never read by these tests."""
import base64
import gzip
import subprocess
import sys

import numpy as np
import pytest

from scripts import keyscan as K

FAKE = "zz" + "Q7w3" * 12


@pytest.mark.parametrize("name, body", [
    ("notes.md", f"used {FAKE} today".encode()),
    ("deep/log.txt", f"token {FAKE[:16]}...".encode()),
    ("b64.json", base64.b64encode(FAKE.encode())),
    ("field.bin.gz", gzip.compress(f"header {FAKE}".encode())),
    ("other.txt", b"Authorization: Bear" + b"er abcdefghijklmnop1234"),
    ("link.json", b"https://x/y?X-Amz-Signa" + b"ture=" + b"0a" * 32),
])
def test_a_planted_key_is_found_and_never_printed(tmp_path, capsys, name, body):
    p = tmp_path / name
    p.parent.mkdir(exist_ok=True)
    p.write_bytes(body)
    (tmp_path / "clean.md").write_text("nothing here")
    hits = K.scan([tmp_path], [FAKE])
    assert [h[0] for h in hits] == [p]
    assert FAKE[:16] not in str(hits) + capsys.readouterr().out


def test_a_key_in_npz_metadata_is_found(tmp_path):
    np.savez_compressed(tmp_path / "a.npz", meta=np.frombuffer(FAKE.encode(), "u1"))
    assert K.scan([tmp_path], [FAKE])


def test_clean_files_give_no_finding(tmp_path):
    (tmp_path / "a.md").write_text("The key is in INFRARED_API_KEY, INFRARED_API_KEY=your-api-key-goes-here")
    assert K.scan([tmp_path], [FAKE]) == []


def test_env_parser_takes_keys_and_not_addresses(tmp_path):
    e = tmp_path / ".env"
    e.write_text(f'export INFRARED_API_KEY="{FAKE}"\nexport INFRARED_BASE_URL=https://example.com/api\n')
    assert K.env_keys(e) == [FAKE]


def test_a_scan_without_keys_does_not_say_clean(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "REPO", tmp_path)
    assert K.main([str(tmp_path)]) == 2


def test_a_mistyped_path_does_not_say_clean(repo):
    r = subprocess.run([sys.executable, str(repo / "scripts/keyscan.py"), "/no/such/file"], capture_output=True, text=True)
    assert r.returncode == 2


def test_a_file_that_disappears_is_named_and_the_scan_is_not_clean(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.md").write_text("fine")
    (tmp_path / "z.md").write_text("fine")
    real = K.files
    monkeypatch.setattr(K, "files", lambda top: [*real(top), top / "gone.tmp"])
    monkeypatch.setattr(K, "env_keys", lambda env: [FAKE])
    assert K.main([str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert "gone.tmp: NOT READ (FileNotFoundError)" in out and "scan again" in out


def test_a_finding_counts_more_than_an_unread_file(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.md").write_text(FAKE)
    monkeypatch.setattr(K, "files", lambda top: [top / "gone.tmp", top / "a.md"])
    monkeypatch.setattr(K, "env_keys", lambda env: [FAKE])
    assert K.main([str(tmp_path)]) == 1
