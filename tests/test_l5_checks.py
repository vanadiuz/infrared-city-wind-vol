"""L5: tests of the checks themselves. A check that cannot fail is worth nothing, so each one is also shown a wrong input."""
import dataclasses
import json

import numpy as np
import pytest

from heatvol import checks as c
from heatvol import paths

SUT = c.Solver("heatvol")
TWOBOX = (paths.REPO / "results/twobox/wind/field3d_270.bin.gz").exists()
needs_field = pytest.mark.skipif(not TWOBOX, reason="two-box field not on disk")


@pytest.fixture
def real_tree(monkeypatch):
    for n, p in (("ROOT", ""), ("RESULTS", "results"), ("SITE", "data/site"), ("WEATHER", "data/weather")):
        monkeypatch.setattr(paths, n, paths.REPO / p)
    import heatvol.field3d as f
    monkeypatch.setattr(f, "RESULTS", paths.REPO / "results")


def test_plate_series_solves_the_equation():
    """The exact solution is checked too: heat through a vertical plane = heat put in upstream, minus the diffusive part."""
    L, H, U, K, q0 = 100.0, 60.0, 2.0, 5.0, 200.0
    z = (np.arange(400) + 0.5) * H / 400
    T = c.plate_exact(np.array([49.9, 50.0, 50.1]), z, L, H, U, K, q0, 4000)
    flux = (U * T[:, 1] - K * (T[:, 2] - T[:, 0]) / 0.2).mean() * H * c.RCP
    assert flux == pytest.approx(q0 * 50.0 / 2, rel=2e-3)


def test_wrong_constant_is_seen():
    with c.patched(SUT.mod["transport"], "RHO_CP", 1005.0):
        assert c.plate_error(SUT, 5.0)[0] > 0.05
    assert c.plate_error(SUT, 5.0)[0] < 0.05


def test_second_solver_agrees_and_sees_a_change():
    assert c.twin(SUT) < 1e-6


def test_power_by_hand():
    assert c.box_power(only="roof") == 200 * 30 * 25 and c.box_power(only="xm") == 50 * 25 * 20
    assert c.box_budget(SUT)[0] < 1e-5


def test_wall_keys():
    w, s = c.box_case()
    i = c.box_inputs(s)
    assert c.wrong_keys(i, ~s) == 0
    q = i.q_wall
    swapped = dataclasses.replace(i, q_wall=dict(xm=q["xp"], xp=q["xm"], ym=q["yp"], yp=q["ym"]))
    assert c.wrong_keys(swapped, ~s) == pytest.approx(1.0)


def test_own_projection_matches_and_removes_divergence():
    w, _ = c.box_case()
    assert c.projection_twin(SUT, w)[0] < 1e-6


def test_flip_uses_the_site_axis_not_the_array():
    """x -> 256 - x on a 260 m wide field. Reversing the array would be 4 m off."""
    x = (np.arange(52) + 0.5) * 5.0
    q = np.broadcast_to(x, (2, 52, 52))
    f = c.grid_flip(q, 2)
    ok = np.isfinite(f)
    assert np.allclose(f[ok], (256.0 - q)[ok]) and not np.allclose(q[..., ::-1][ok], (256.0 - q)[ok])


@pytest.mark.parametrize("how", ["mirror", "rot90"])
def test_back_to_twobox(how):
    """A smooth SYNTHETIC wind, moved forward by hand, must come back to itself."""
    y, x = np.meshgrid((np.arange(52) + 0.5) * 5.0, (np.arange(52) + 0.5) * 5.0, indexing="ij")
    U, V, W = (lambda x, y: x + 2 * y), (lambda x, y: 3 * x - y), (lambda x, y: x - 5 * y)
    e = lambda q: np.broadcast_to(q, (3, 52, 52)).astype(float)
    if how == "mirror":
        u, v, w = -U(256 - x, y), V(256 - x, y), W(256 - x, y)
    else:                                                    # the scene point (a, b) moves to (256 - b, a)
        a, b = y, 256 - x
        u, v, w = -V(a, b), U(a, b), W(a, b)
    got = c.back_to_twobox(c.wind_of(e(u), e(v), e(w), 5.0), how)
    for g, f in zip(got, (U, V, W)):
        ok = np.isfinite(g)
        assert ok.mean() > 0.9 and np.allclose(g[ok], e(f(x, y))[ok])


def test_missing_data_is_not_a_pass(tmp_path, monkeypatch):
    for n in ("ROOT", "RESULTS", "SITE", "WEATHER"):
        monkeypatch.setattr(paths, n, tmp_path)
    R = c.Report(quiet=True)
    c.run_checks(R)
    assert R.rows and {r["status"] for r in R.rows} == {"not-run"}
    assert c.noise_floor(R.rows)["wind_3d_mean_over_U10"] is None


def test_crash_and_nan_are_failures():
    R = c.Report(quiet=True)
    R.check("a", "", "gate", lambda: 1 / 0, "<", 1, "")
    R.check("b", "", "gate", lambda: float("nan"), "<", 1, "")
    assert R.status() == {"a": "fail", "b": "fail"}


@needs_field
def test_field_checks_catch_a_wrong_w(real_tree):
    w = c.load("twobox", 270)
    assert c.lines_match("twobox", w, 270)[0] > 0.5
    bad = dataclasses.replace(w, w=-w.w)
    assert c.lines_match("twobox", bad, 270)[0] < 0 and c.cell_mass(bad)[0] > 0.3 > c.cell_mass(w)[0]


@needs_field
def test_place_check_accepts_wall_snapping_but_not_a_shift(real_tree):
    w = c.load("twobox", 270)
    m = lambda q: np.roll(q, 1, 2)
    assert c.mask_place("twobox", w)[0] > 0.02
    assert c.mask_place("twobox", dataclasses.replace(w, u=m(w.u), v=m(w.v), w=m(w.w)))[0] < 0


@needs_field
def test_place_check_sees_a_field_one_level_too_high(real_tree):
    """Was a hole: open ground counted as a building when the site was moved up."""
    w = c.load("twobox", 270)
    assert c.mask_place("twobox", c.wind_bugs(w)["field one level too high"])[0] < 0


@needs_field
def test_projection_claim_of_lane_4(real_tree):
    v, d = c.projection_change(c.load("twobox", 270))
    assert d["max_m_s"] == pytest.approx(1.83, abs=0.02)


@needs_field
def test_one_missing_building_is_found(real_tree):
    w = c.load("twobox", 270)
    assert c.occupancy("twobox", w=w)[0] == 0
    gone, which = c.remove_building("twobox", w)
    n, d = c.occupancy("twobox", w=gone)
    assert n == 1 and list(d["missing"]) == [which]


def test_incident_w5500821(monkeypatch):
    """The real case of 24 Dec 2026: this mesh was called closed, and the solver left the building out."""
    old = paths.REPO / "data/site/_superseded/base.json"
    if not old.exists():
        pytest.skip("old site file not on disk")
    monkeypatch.setattr(paths, "SITE", old.parent)
    bad = c.open_edges("base")[1]
    assert bad["W5500821"]["edges_used_once"] == 0 and bad["W5500821"]["edges_used_more_than_twice"] == 1


def test_report_on_disk_is_valid():
    p = paths.REPO / "results/checks/report.json"
    if not p.exists():
        pytest.skip("no report yet")
    r = json.loads(p.read_text())
    for x in r["rows"]:
        assert x["status"] in ("pass", "fail", "not-run") and x["provenance"] in c.PROV and x["reason"]
        assert x["status"] != "pass" or x["value"] is not None
