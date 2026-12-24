"""Lane L2 tests against a local fake of the 3D API. No key, no network, no run."""
import gzip
import hashlib
import http.server
import json
import struct
import threading

import numpy as np
import pytest

from heatvol import field3d as F
from heatvol import lbm, paths, runplan
from heatvol.types import WindField

REAL = paths.REPO / "results/twobox/wind/field3d_270.bin.gz"
C = (48.2, 16.4)


def twobox():
    return json.loads((paths.REPO / "data/site/twobox.json").read_text())["buildings"]

Q = "Does the test server behave like the real one?"


def field_bytes(u, v, w, bearing=270, cell=5.0, origin=(0.0, 0.0)):
    nz, ny, nx = u.shape
    h = {"format": "ir-field3d/1", "tier": "full", "bearing_deg": bearing, "origin_tile_m": list(origin), "cell_m": cell,
         "nx": nx, "ny": ny, "nz": nz, "levels_m": [(k + .5) * cell for k in range(nz)], "quantities": ["u", "v", "w"],
         "dtype": "uint16-le", "scale": 1e-4, "offset": 32768, "invalid": 0}
    f = np.stack([u, v, w], 1)
    raw = np.where(np.isnan(f), 0, np.round(np.nan_to_num(f) / 1e-4) + 32768).astype("<u2")
    head = json.dumps(h).encode()
    return gzip.compress(b"IRF3D\x00\x01\x00" + struct.pack("<I", len(head)) + head + raw.tobytes())


class Fake(http.server.BaseHTTPRequestHandler):
    state = {}

    def log_message(self, *a):
        pass

    def reply(self, code, body, raw=False):
        data = body if raw else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        s = self.state
        base = f"http://127.0.0.1:{self.server.server_port}"
        if self.path == "/v1/usage":
            if s.get("flaky", 0):
                s["flaky"] -= 1
                return self.reply(503, {"error": "busy"})
            return self.reply(200, {"runs_used": s["used"], "runs_left": 25 - s["used"]})
        if self.path.endswith("/results"):
            return self.reply(200, {"files": {k: f"{base}/dl/{k}" for k in s["files"]}})
        if self.path.startswith("/v1/jobs/"):
            s["polls"] = s.get("polls", 0) + 1
            return self.reply(200, {"status": "Pending" if s["polls"] < 3 else s.get("end", "Succeeded"), "error": s.get("error")})
        name = self.path[4:]
        data = s["files"][name]
        if s.get("corrupt", 0) and name != "manifest.json":
            s["corrupt"] -= 1
            data = b"broken"
        return self.reply(200, data, raw=True)

    def do_POST(self):
        s = self.state
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not body["site"]["geometries"]:
            return self.reply(422, {"error": "bad_request", "field": "site.geometries"})
        if self.path == "/v1/check":
            return self.reply(200, {"ok": True})
        s["used"] += 1
        s["posts"] = s.get("posts", 0) + 1
        if s.get("lose_reply"):
            return self.reply(502, {"error": "gateway"})
        return self.reply(200, {"call_id": "fc-test"})


@pytest.fixture
def api(tmp_path, monkeypatch):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    u = np.full((4, 6, 6), 0.8)
    u[:2, 2, 2] = np.nan
    z = np.where(np.isnan(u), np.nan, 0.0)
    files = {"wind/field3d_270.bin.gz": field_bytes(u, z, z)}
    man = {"files": {k: {"bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in files.items()}}
    Fake.state = {"used": 1, "files": {**files, "manifest.json": json.dumps(man).encode()}}
    monkeypatch.setenv("INFRARED_3D_KEY", "test")
    monkeypatch.setattr(lbm, "API", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.setattr(lbm, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(lbm, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(lbm, "OUT", tmp_path / "out")
    monkeypatch.setattr(F, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(lbm.time, "sleep", lambda s: None)
    yield Fake.state
    srv.shutdown()


def req():
    return runplan.build_request(twobox(), [270], centre=C)


def test_full_run_ends_with_a_wind_field(api):
    lbm.run("t", req(), Q, step=0)
    assert [r["event"] for r in lbm.ledger()] == ["submitting", "submitted", "Succeeded", "on_disk"]
    w = F.load_wind("t", 270, 5.0)
    assert np.nanmax(w.u) == pytest.approx(4.0) and F.solid(w).sum() == 2 and w.u.shape == (4, 6, 6)


def test_same_request_is_never_paid_twice(api):
    lbm.run("t", req(), Q, step=0)
    with pytest.raises(RuntimeError, match="already sent"):
        lbm.run("other-name", req(), Q, step=0)
    assert api["posts"] == 1


def test_lost_submit_reply_is_not_retried(api):
    api["lose_reply"] = True
    with pytest.raises(lbm.SubmitUnclear):
        lbm.run("t", req(), Q, step=0)
    assert api["posts"] == 1 and lbm.last("t")["event"] == "unclear"
    with pytest.raises(RuntimeError, match="unclear"):
        lbm.run("t", req(), Q, step=0)
    assert api["posts"] == 1


def test_unclear_stays_unclear_when_other_runs_follow(api):
    api["lose_reply"] = True
    with pytest.raises(lbm.SubmitUnclear):
        lbm.run("t", req(), Q, step=0)
    api["lose_reply"] = False
    lbm.run("other", runplan.build_request(twobox(), [90], centre=C), Q, step=0)
    for name in ("t", "new-name"):
        with pytest.raises(RuntimeError, match="unclear"):
            lbm.run(name, req(), Q, step=0)
    lbm.log(name="t", event="cleared")
    lbm.run("t", req(), Q, step=0)
    assert api["posts"] == 3


def test_failed_run_may_be_repeated_once_released(api):
    api.update(end="Failed", error="out of time")
    with pytest.raises(RuntimeError, match="counts as a run"):
        lbm.run("t", req(), Q, step=0)
    api.update(end="Succeeded", error=None)
    with pytest.raises(RuntimeError, match="failed before"):
        lbm.run("t", req(), Q, step=0)
    assert api["posts"] == 1
    lbm.log(name="t", event="cleared", note="GPU error, reserve released")
    lbm.run("t", req(), Q, step=0)
    assert api["posts"] == 2 and lbm.last("t")["event"] == "on_disk"


def test_old_ledger_lines_without_digest_protect_the_name(api):
    lbm.log(name="twobox", call_id="fc-old", event="Succeeded", seconds=20, error=None)
    with pytest.raises(RuntimeError, match="already sent"):
        lbm.run("twobox", req(), Q, step=0)


def test_budget_stops_before_the_submit(api):
    api["used"] = lbm.BUDGET
    with pytest.raises(RuntimeError, match="budget"):
        lbm.run("t", req(), Q, step=0)
    assert "posts" not in api


def test_failed_gpu_run_is_logged_and_raised(api):
    api.update(end="Failed", error="out of time")
    with pytest.raises(RuntimeError, match="counts as a run"):
        lbm.run("t", req(), Q, step=0)
    assert lbm.last("t")["event"] == "Failed"


def test_broken_download_is_repeated(api):
    api["corrupt"] = 1
    lbm.run("t", req(), Q, step=0)
    F.load_wind("t", 270, 5.0)


def test_always_broken_download_fails_and_leaves_no_file(api):
    api["corrupt"] = 99
    with pytest.raises(RuntimeError, match="checksum"):
        lbm.run("t", req(), Q, step=0)
    assert not (lbm.RESULTS / "t/wind/field3d_270.bin.gz").exists()
    api["corrupt"] = 0
    lbm.resume("t")
    assert api["posts"] == 1 and lbm.last("t")["event"] == "on_disk"


def test_reads_are_retried(api):
    api["flaky"] = 2
    assert lbm.call("GET", "/v1/usage")["runs_used"] == 1


def test_question_is_required(api):
    for bad in ("test", "", None, " " * 40):
        with pytest.raises(ValueError, match="question"):
            lbm.submit("t", req(), bad)
    assert "posts" not in api


@pytest.mark.parametrize("bad", [[270, 270], [360], [272.5], [], [0, 90, 180, 270, 45]])
def test_builder_refuses_directions_the_check_lets_through(bad):
    with pytest.raises(ValueError):
        runplan.build_request(twobox(), bad, centre=C)


def test_centred_and_back():
    c = runplan.centred(twobox()["tower"])["coordinates"]
    assert (min(c[0::3]), max(c[0::3])) == (-15, 15)


def test_decoder_refuses_clipped_values():
    u = np.full((2, 2, 2), 3.2767)
    with pytest.raises(ValueError, match="clipped"):
        F.decode(gzip.decompress(field_bytes(u, u * 0, u * 0)))


def test_moved_origin_is_refused(api, tmp_path):
    u = np.ones((2, 2, 2))
    p = lbm.ensure(tmp_path / "results/m/wind/field3d_270.bin.gz")
    p.write_bytes(field_bytes(u, u * 0, u * 0, origin=(-2.0, 0.0)))
    with pytest.raises(ValueError, match="origin"):
        F.load_wind("m", 270, 5.0)


def test_inflow_is_read_on_the_upwind_side():
    u = np.ones((10, 20, 20))
    z = np.arange(10) * 5 + 2.5
    for d, uv in ((270, (1, 0)), (90, (-1, 0)), (180, (0, 1)), (0, (0, -1))):
        w = WindField(u * uv[0] * 5, u * uv[1] * 5, u * 0, 5.0, z, d, 5.0, "t")
        q = F.quality(w)
        assert q["inflow_ratio_10m"] == pytest.approx(1) and abs(q["mean_cross_ratio"]) < 1e-9


def test_plan_stays_in_budget():
    assert len(runplan.PLAN) <= 12 and all(len(p["question"]) >= 20 for p in runplan.PLAN.values())
    assert sorted(p["order"] for p in runplan.PLAN.values()) == list(range(1, len(runplan.PLAN) + 1))


def test_request_file_without_ledger_digest_blocks_a_duplicate(api):
    """The two-box run was paid before the ledger had digests. Only its request file proves it."""
    r = json.loads((paths.REPO / "runs/twobox.request.json").read_text())
    lbm.ensure(lbm.RUNS / "twobox.request.json").write_text(json.dumps(r))
    r["wind"]["speed_ms"] = 5.0                       # written as 5 in the file
    with pytest.raises(RuntimeError, match="on disk"):
        lbm.run("again", r, Q, step=0)
    assert "posts" not in api


def test_caller_cannot_raise_the_budget(api):
    api["used"] = lbm.BUDGET
    with pytest.raises(RuntimeError, match="budget"):
        lbm.run("t", req(), Q, budget=99, step=0)


def test_backup_is_made(api):
    lbm.run("t", req(), Q, step=0)
    a, b = (p / "t/wind/field3d_270.bin.gz" for p in (lbm.RESULTS, lbm.OUT / "raw-backup"))
    assert a.read_bytes() == b.read_bytes() and (b.parents[1] / "request.json").exists()


@pytest.mark.skipif(not REAL.exists(), reason="results are not in git")
def test_real_twobox(monkeypatch):
    monkeypatch.setattr(F, "RESULTS", paths.REPO / "results")
    w = F.load_wind("twobox", 270, 5.0)
    assert w.z[-1] == 122.5 and w.u.shape == (25, 52, 52)
    q = F.quality(w, F.height_map(twobox()))
    assert q["inflow_ratio_10m"] == pytest.approx(0.97, abs=0.02)
    assert q["w_min"] == pytest.approx(-2.0, abs=0.1) and q["w_max"] == pytest.approx(4.9, abs=0.1)
    assert q["mask_iou"] == pytest.approx(0.78, abs=0.02) and q["mask_shift_m"] == (-1, 0)


def test_height_map():
    H = F.height_map(twobox())
    assert H[128, 128] == 60 and H[100, 175] == 20 and H[10, 10] == 0
    assert (H == 60).sum() == 900 and (H == 20).sum() == 2000


def test_small_directions_are_zero_padded(monkeypatch, tmp_path):
    """The server writes field3d_050.bin.gz, seen in the first real run with wind from 50."""
    monkeypatch.setattr(F, "RESULTS", tmp_path)
    u = np.ones((2, 2, 2))
    lbm.ensure(tmp_path / "c/wind/field3d_050.bin.gz").write_bytes(field_bytes(u, u * 0, u * 0, bearing=50))
    assert F.load_wind("c", 50, 2.0).u[0, 0, 0] == pytest.approx(2)


def test_backup_takes_only_server_files(api):
    lbm.ensure(lbm.RESULTS / "t/sdk/other_lane.npz").write_bytes(b"x")
    lbm.run("t", req(), Q, step=0)
    assert not (lbm.OUT / "raw-backup/t/sdk/other_lane.npz").exists()


def test_fin_with_four_triangles_on_an_edge_is_refused():
    """As in W5500821: every directed edge is balanced, so a plain closed test passes, but the solver drops the mesh."""
    b = twobox()
    m = b["tower"]
    n = len(m["coordinates"]) // 3
    m["coordinates"] += [128.0, 113.0, 30.0]
    m["indices"] += [0, 1, n, 0, n, 1]                # a flat two-sided flap
    assert runplan.bad_edges(m) > 0 and runplan.bad_edges(b["slab"]) == 0
    with pytest.raises(ValueError, match="tower"):
        runplan.build_request(b, [270], centre=C)


@pytest.mark.skipif(not REAL.exists(), reason="results are not in git")
def test_missing_building_is_found(monkeypatch):
    monkeypatch.setattr(F, "RESULTS", paths.REPO / "results")
    b = twobox()
    assert F.missing_buildings("twobox", b, 270) == []
    ghost = json.loads(json.dumps(b["tower"]))
    ghost["coordinates"][1::3] = [y + 80 for y in ghost["coordinates"][1::3]]
    assert F.missing_buildings("twobox", {**b, "ghost": ghost}, 270) == ["ghost"]


def test_reversed_face_is_refused():
    """A wrong repair of W5500821 had two triangles on every edge, but one wall was inside out."""
    m = twobox()["tower"]
    m["indices"][:3] = m["indices"][:3][::-1]
    assert runplan.bad_edges(m) > 0


def test_supersede_keeps_the_old_run_and_frees_the_name(api):
    lbm.run("t", req(), Q, step=0)
    lbm.supersede("t", "one building was missing in the solver")
    for root in (lbm.RESULTS, lbm.OUT / "raw-backup"):
        assert (root / "_superseded/t/wind/field3d_270.bin.gz").exists() and not (root / "t").exists()
    lbm.run("t", runplan.build_request(twobox(), [90], centre=C), Q, step=0)
    assert api["posts"] == 2 and lbm.last("t")["event"] == "on_disk"


def test_gate_fails_on_one_missing_building_with_a_good_mask():
    q = {"missing": [], "mask_iou": .87, "mask_shift_m": (0, 0), "aloft_vs_log": 1.07, "speed_max_ratio": 2.6,
         "mean_cross_ratio": 0.0, "w_min": -5, "w_max": 5}
    assert F.gate(q) == [] and F.gate({**q, "missing": ["W5500821"]}) == ["building W5500821 is air"]


def test_mast_is_one_closed_mesh_with_the_right_volume():
    m = twobox()["tower"]                             # 30 x 30 x 60 m
    out = runplan.add_mast(m, 80.0)
    p = np.array(out["coordinates"]).reshape(-1, 3)[np.array(out["indices"]).reshape(-1, 3)]
    volume = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6
    assert runplan.bad_edges(out) == 0 and volume == pytest.approx(30 * 30 * 60 + 4 * 4 * 20)
    H = F.height_map({"m": out}, 0.25)
    assert (H == 80).sum() / 16 == pytest.approx(16, abs=1.5) and (H >= 60).sum() / 16 == pytest.approx(900, abs=1)


@pytest.mark.skipif(not REAL.exists(), reason="results are not in git")
def test_grid_origin_of_the_twobox_run(monkeypatch):
    monkeypatch.setattr(F, "RESULTS", paths.REPO / "results")
    a, b, bad = F.grid_origin("twobox", 270)          # walls on odd metres
    assert bad == 0 and abs(a - 1) <= .5 and abs(b - 1) <= .5
