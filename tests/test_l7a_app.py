"""L7a: export format, value round trip, stale data, server limits, app.sh. Works on a copy of the real twobox case;
the heat field in it is a SYNTHETIC stand-in, so the tests do not depend on lane L4."""
import json
import os
import pathlib
import shutil
import socket
import struct
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "app")]
from heatvol import field3d, paths, webexport                         # noqa: E402
import server                                                         # noqa: E402

SRC = REPO / "results/twobox/wind"
pytestmark = pytest.mark.skipif(not (SRC / "field3d_270.bin.gz").is_file(), reason="twobox wind is not on disk")


def fake_heat(root, u=5.0, **change):
    """SYNTHETIC T: every air cell has its own value, so a flipped or shifted axis cannot pass."""
    w = field3d.load_wind("twobox", 270, u)
    T = np.where(w.fluid, np.arange(w.u.size).reshape(w.u.shape) * 1e-4, np.nan)
    meta = {"K": 2.0, "budget": 1.0, "richardson": 0.5, "u_ref": 5.0, "provenance": {"q_ground": "mocked", "wind": "real"}}
    d = {"T": T, "z": w.z, "cell": w.cell, "u": w.u, "v": w.v, "w": w.w, "meta": json.dumps(meta), **change}
    f = paths.ensure(root / "results/twobox/heat/T_270.npz")
    np.savez(f, **d)
    return T


@pytest.fixture
def tree(tmp_path, monkeypatch):
    for n in ("field3d_270.bin.gz", "field3d_270.lo.bin.gz", "lines_270.json", "wind.json"):
        shutil.copy(SRC / n, paths.ensure(tmp_path / "results/twobox/wind" / n))
    shutil.copy(REPO / "data/site/twobox.json", paths.ensure(tmp_path / "data/site/twobox.json"))
    for name, p in (("ROOT", ""), ("SITE", "data/site"), ("RESULTS", "results")):
        monkeypatch.setattr(paths, name, tmp_path / p)
    monkeypatch.setattr(field3d, "RESULTS", tmp_path / "results")
    return tmp_path


@pytest.fixture
def client(tree):
    fake_heat(tree)
    webexport.export("twobox")
    return TestClient(server.app, base_url="http://127.0.0.1")


def jload(p):
    return json.loads(p.read_text())


def test_round_trip_from_raw_bytes(client, tree):
    """Independent path: raw integers of the source, decoded here by hand, against the bytes the browser gets."""
    import gzip
    b = gzip.open(SRC / "field3d_270.bin.gz").read()
    n = struct.unpack("<I", b[8:12])[0]
    raw = np.frombuffer(b, "<u2", offset=12 + n).reshape(30, 3, 52, 52)[:25].astype(float)
    u, v, w = (np.where(raw[:, i] == 0, np.nan, (raw[:, i] - 32768) * 1e-4 * 5) for i in range(3))
    m = client.get("/data/twobox/270/meta.json").json()
    shape = m["nz"], m["ny"], m["nx"]
    assert shape == (25, 52, 52) and m["z"][0] == 2.5 and m["z"][-1] == 122.5 and m["cell"] == 5 and m["u_ref"] == 5
    want = {"speed": np.sqrt(u * u + v * v + w * w), "w": w, "T": np.load(tree / "results/twobox/heat/T_270.npz")["T"]}
    assert set(m["fields"]) == set(want)
    for name, a in want.items():
        got = np.frombuffer(client.get(f"/data/twobox/270/{m['fields'][name]['file']}").content, "<f4").reshape(shape)
        np.testing.assert_allclose(got, a, rtol=1e-6, atol=1e-7)      # also compares the NaN positions
        assert m["fields"][name]["min"] == pytest.approx(np.nanmin(a)) and m["fields"][name]["max"] == pytest.approx(np.nanmax(a))
        assert np.isnan(got[6, 25, 25]) and np.isfinite(got[20, 0, 0])   # inside the tower; free air in the SW corner
    assert {k: (f["unit"], f["provenance"]) for k, f in m["fields"].items()} == {
        "speed": ("m/s", "real"), "w": ("m/s", "real"), "T": ("K", "mocked")}


def test_index_and_buildings(client, tree):
    assert client.get("/data/index.json").json() == {"cases": [
        {"id": "twobox", "label": "Two boxes (synthetic test)", "directions": [270], "has_heat": True}]}
    assert client.get("/data/twobox/buildings.json").json() == jload(tree / "data/site/twobox.json")


def test_lines_are_in_tile_metres(client):
    lines = client.get("/data/twobox/270/lines.json").json()["lines"]
    raw = jload(SRC / "lines_270.json")["lines"]
    assert len(lines) == len(raw) == 500
    assert all(len(a["p"]) == len(a["s"]) and len(a["p"][0]) == 3 for a in lines)
    # independent conversion: metres per degree around the site centre, not the bounds
    lat0, lon0 = 48.209349838303986, 16.37552538090563
    k = np.pi / 180 * 6371008.8
    for a, b in zip(lines[::25], raw[::25]):
        p = np.array(b["p"])
        xyz = np.c_[(p[:, 0] - lon0) * k * np.cos(np.radians(lat0)) + 128, (p[:, 1] - lat0) * k + 128, p[:, 2]][::2]
        assert np.abs(np.array(a["p"]) - xyz)[2:-2].max(initial=0) < 4
        np.testing.assert_allclose(a["s"], np.array(b["s"])[::2] * 5, atol=0.0051)


def test_no_heat(tree):
    entry, _ = webexport.export("twobox")
    assert entry["has_heat"] is False
    folder = tree / "results/web/twobox/270"
    assert set(jload(folder / "meta.json")["fields"]) == {"speed", "w"} and not (folder / "T.f32").exists()


def test_sensitivity_and_coarse_files_are_not_exported(client, tree):
    f = tree / "results/twobox/heat/T_270.npz"
    shutil.copy(f, f.with_name("T_270__K5.npz"))
    assert client.get("/api/status").json()["ok"]
    assert list(webexport.inputs_of("twobox")["wind"]) == list(webexport.inputs_of("twobox")["heat"]) == [270]


@pytest.mark.parametrize("change, text", [
    ({"T": np.zeros((25, 52, 52))}, "solid cells"), ({"T": np.zeros((30, 52, 52))}, "not on the wind grid")])
def test_bad_heat_is_refused(tree, change, text):
    fake_heat(tree, **change)
    with pytest.raises(ValueError, match=text):
        webexport.export("twobox")
    assert not webexport.exported()                                   # an unfinished export is not listed


def test_heat_for_another_wind_speed_is_refused(tree):
    fake_heat(tree, u=3.0)
    with pytest.raises(ValueError, match="about 3.00 m/s"):
        webexport.export("twobox")


def test_stale_and_missing(client, tree):
    def state():
        return client.get("/api/status").json()["cases"]["twobox"]
    assert not state()["stale"] and not state()["missing"]
    floors = tree / "results/web/twobox/270/floors.json"
    floors.write_text('{"by":"L6"}')
    webexport.export("twobox")
    assert floors.read_text() == '{"by":"L6"}'                         # L6's file survives a new export
    os.utime(floors, (1, 1))
    assert "older than the heat field" in state()["stale_why"][0]
    floors.unlink()
    (tree / "results/twobox/heat/T_270.npz").write_bytes(b"new")
    assert state()["stale_why"] == ["changed: results/twobox/heat/T_270.npz"]
    (tree / "results/twobox/heat/T_270.npz").unlink()
    shutil.copy(SRC / "field3d_270.bin.gz", tree / "results/twobox/wind/field3d_90.bin.gz")
    assert set(state()["stale_why"]) == {"gone: results/twobox/heat/T_270.npz", "new: results/twobox/wind/field3d_90.bin.gz"}
    (tree / "results/web/twobox/270/w.f32").unlink()
    assert state()["missing"] == ["270/w.f32"] and not client.get("/api/status").json()["ok"]


def test_pocket_richardson_is_in_the_status(client, tree):
    pocket = {"Ri": 3.6, "dT_K": 1.67, "H_m": 20.0, "U_ms": 0.55}
    f = tree / "results/twobox/heat/T_270.npz"
    with np.load(f) as z:
        d = dict(z)
    d["meta"] = json.dumps({**json.loads(str(d["meta"])), "richardson_pocket": pocket})
    np.savez(f, **d)
    webexport.export("twobox")
    assert client.get("/api/status").json()["cases"]["twobox"]["heat"]["270"]["richardson_pocket"] == pocket


def test_cool_borrows_buildings_and_wind_of_base(tree):
    """SYNTHETIC: twobox stands in for base."""
    shutil.copytree(tree / "results/twobox/wind", tree / "results/base/wind")
    shutil.copy(tree / "data/site/twobox.json", tree / "data/site/base.json")
    assert "cool" not in webexport.sites()
    with pytest.raises(FileNotFoundError, match="no heat field of its own"):
        webexport.export("cool")
    T = fake_heat(tree)
    heat = paths.ensure(tree / "results/cool/heat/T_270.npz")
    shutil.move(tree / "results/twobox/heat/T_270.npz", heat)
    assert "cool" in webexport.sites()
    entry, _ = webexport.export("cool")
    assert entry == {"id": "cool", "label": "Greener ground", "directions": [270], "has_heat": True}
    webexport.export("base")
    web = tree / "results/web"
    assert not webexport.exported()["base"]["entry"]["has_heat"]       # the heat of cool does not leak into base
    np.testing.assert_allclose(np.fromfile(web / "cool/270/T.f32", "<f4").reshape(T.shape), T, rtol=1e-6)
    for n in ("270/w.f32", "270/speed.f32", "270/lines.json", "buildings.json"):
        assert (web / "cool" / n).read_bytes() == (web / "base" / n).read_bytes()

    def why():
        return webexport.stale("cool", webexport.exported()["cool"])
    assert why() == []
    heat.write_bytes(b"new")
    (tree / "results/base/wind/field3d_270.bin.gz").write_bytes(b"new")
    assert set(why()) == {"changed: results/cool/heat/T_270.npz", "changed: results/base/wind/field3d_270.bin.gz"}


def test_server_limits(client, tree):
    assert client.get("/health").json() == {"ok": True}
    (tree / "secret.json").write_text("{}")
    (tree / "results/web/twobox/91").symlink_to(tree / "data")
    shutil.copy(tree / "secret.json", tree / "data/meta.json")
    for p in ("../../secret.json", "..%2f..%2fsecret.json", "%2e%2e/%2e%2e/secret.json", "twobox/../../../secret.json",
              "twobox/sources.json", ".app-8042.pid", "twobox/91/meta.json", "/etc/passwd", "twobox/270/", "twobox/270/x.f32"):
        assert client.get("/data/" + p).status_code == 404, p
    for p in ("/../server.py", "/%2e%2e/server.py", "/..%2f..%2f.env"):
        assert client.get(p).status_code in (404, 405), p
    for call in (client.post, client.put, client.delete, client.patch):
        assert call("/data/index.json").status_code == 405
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 400
    assert server.HOST == "127.0.0.1"
    code = (REPO / "app/server.py").read_text() + (REPO / "src/heatvol/webexport.py").read_text()
    assert "INFRARED" not in code and "infrared_sdk" not in code


def sh(tree, port, *args):
    env = {**os.environ, "HEATVOL_ROOT": str(tree), "HEATVOL_PORT": str(port), "INFRARED_3D_KEY": "dummy-not-a-key"}
    return subprocess.run([REPO / "app/app.sh", *args], env=env, capture_output=True, text=True, timeout=60)


def test_app_sh(client, tree):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        r = sh(tree, port, "start")
        assert r.returncode == 1 and "is busy: pid" in r.stderr
    try:
        r = sh(tree, port, "start")
        assert r.returncode == 0 and "up: http" in r.stdout and "current" in r.stdout and not r.stderr, r
        pid = (tree / f"results/web/.app-{port}.pid").read_text().strip()
        assert "dummy-not-a-key" not in subprocess.run(["ps", "eww", "-p", pid], capture_output=True, text=True).stdout
        listen = subprocess.run(["lsof", "-nP", "-a", "-p", pid, "-iTCP", "-sTCP:LISTEN"], capture_output=True, text=True).stdout
        assert f"127.0.0.1:{port}" in listen and "*:" not in listen
        assert "already running" in sh(tree, port, "start").stdout and sh(tree, port, "status").returncode == 0
    finally:
        assert "stopped" in sh(tree, port, "stop").stdout
    assert sh(tree, port, "status").returncode == 3 and "not running" in sh(tree, port, "stop").stdout
    with socket.socket() as s:
        s.settimeout(1)
        assert s.connect_ex(("127.0.0.1", port)) != 0


def test_checkout_without_the_raw_fields_is_not_stale(tree):
    webexport.export("twobox")
    sources = webexport.exported()["twobox"]
    assert not webexport.stale("twobox", sources)
    shutil.rmtree(tree / "results/twobox")
    assert not webexport.stale("twobox", sources)
    (tree / "data/site/twobox.json").write_text("{}")                 # the geometry is still compared
    assert webexport.stale("twobox", sources) == ["changed: data/site/twobox.json"]
