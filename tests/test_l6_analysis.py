"""L6 tests. SYNTHETIC data only: a small block with a closed courtyard, made-up wind, uniform MOCKED heat. Written to a temporary
root, never to the real tree. The second design (`gap`) opens the courtyard."""
import json

import numpy as np
import pytest

from heatvol import compare as cp
from heatvol import figures, floors, paths
from heatvol.transport import mocked_uniform_inputs, save, solve
from heatvol.types import WindField

CELL, N = 5.0, 52


def box(x0, x1, y0, y1, h):
    c = [x0, y0, 0, x1, y0, 0, x1, y1, 0, x0, y1, 0, x0, y0, h, x1, y0, h, x1, y1, h, x0, y1, h]
    i = [0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7]
    return {"coordinates": [float(v) for v in c], "indices": i, "height_m": h}


RING = {"w": box(90, 105, 90, 160, 20), "e": box(145, 160, 90, 160, 20), "s": box(105, 145, 90, 105, 20), "n1": box(105, 115, 145, 160, 20),
        "n2": box(115, 135, 145, 160, 20), "n3": box(135, 145, 145, 160, 20), "stall": box(200, 210, 200, 210, 5)}
YARD = [[105, 105], [145, 105], [145, 145], [105, 145], [105, 105]]


def synthetic_wind(buildings, direction, extra=0.0):
    z = (np.arange(12) + .5) * CELL
    x = (np.arange(N) + .5) * CELL
    solid = np.zeros((12, N, N), bool)
    for m in buildings.values():
        c = np.array(m["coordinates"]).reshape(-1, 3)
        (x0, y0, _), (x1, y1, h) = c.min(0), c.max(0)
        solid |= (z[:, None, None] < h) & ((x > y0) & (x < y1))[None, :, None] & ((x > x0) & (x < x1))[None, None]
    s = (5 * (z / 10) ** .2)[:, None, None] * np.ones(solid.shape)
    s[:4, 21:29, 21:29] *= 0.1 + extra
    e = figures.blow(direction)
    f = lambda q: np.where(solid, np.nan, q)
    return WindField(f(s * e[0]), f(s * e[1]), f(0 * s), CELL, z, direction, 5.0, "mocked: SYNTHETIC test wind")


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("synthetic")
    for k, v in dict(ROOT=root, SITE=root / "data/site", WEATHER=root / "data/weather", RESULTS=root / "results", RUNS=root / "runs").items():
        mp.setattr(paths, k, v)
    from heatvol import site
    mp.setattr(site, "SITE", root / "data/site")
    gap = {k: m for k, m in RING.items() if k != "n2"}
    for case, b, extra in (("base", RING, 0.0), ("gap", gap, 0.5)):
        paths.ensure(paths.SITE / f"{case}.json").write_text(json.dumps({"meta": {}, "buildings": b}))
        for d in (50, 270):
            w = synthetic_wind(b, d, extra)
            for K in (2.0, 1.0, 5.0):
                from heatvol.project import from_wind
                r = solve(w, mocked_uniform_inputs(from_wind(w)[1]), K)
                tag = "" if K == 2 else f"__K{K:g}"
                name = f"{d:03d}" if d == 50 else str(d)
                save(paths.RESULTS / case / "heat" / f"T_{name}{tag}.npz", w, r, dict(case=case, direction=d, u_ref=5.0, K=K, inputs_from="SYNTHETIC", t_air=30.0))
    paths.ensure(paths.SITE / "zones.json").write_text(json.dumps({"courtyard_C2": {"ring": YARD}, "square": {"ring": [[180, 60], [240, 60], [240, 180], [180, 180], [180, 60]]}}))
    yield root
    mp.undo()


@pytest.fixture(scope="module")
def one(tree):
    h = floors.load_heat("base", 270)
    return h, floors.places("base", h.T.shape, h.cell)


def test_places_split_courtyard_and_street(one):
    h, pl = one
    assert pl["yard"].sum() == 64 and (pl["yard"] == pl["pocket"]).all()          # 40 m x 40 m
    assert not pl["inside"][-1].any() and not pl["inside"][:, -1].any()             # 255 to 260 m is outside the site


def test_facade_faces_leave_out_the_stall_and_count_corners_twice(one):
    h, pl = one
    n = floors.facade_faces(h.air, h.cell)
    assert n[0, 21, 21] == 2 and n[0, 21, 24] == 1                                    # courtyard corner and side
    assert (n[0] * pl["yard"]).sum() == 32                                           # 4 x 40 m of wall
    assert n[0, 38:44, 38:44].sum() == 0 and n[4:].sum() == 0


def test_floor_values_equal_a_plain_average(one):
    h, pl = one
    doc = floors.floors_doc(h, pl)
    f = floors.facade_faces(h.air, h.cell)[1] * pl["yard"]
    assert doc["courtyard"][2]["T_mean"] == pytest.approx(np.sum(np.nan_to_num(h.T[1]) * f) / f.sum())
    assert [r["level"] for r in doc["courtyard"]] == [0, 0, 1, 2, 2, 3, 3] or len(doc["courtyard"]) == 6
    assert doc["floors"][0]["T_mean"] == doc["floors"][1]["T_mean"]                  # two floors, one cell, same value
    json.dumps(doc, allow_nan=False)


def test_balance_closes_and_flux_split_adds_up(one):
    h, pl = one
    b = floors.Balance(h)
    cv = h.air & (h.z < 15)[:, None, None] & pl["pocket"]
    v = b.volume(cv)
    assert v["heat_out_kW"] == pytest.approx(v["heat_in_kW"], rel=1e-4)
    assert v["heat_in_kW"] == pytest.approx((200 * 1600 + 100 * 4 * 40 * 15) / 1e3, rel=1e-3)     # ground and walls of the yard
    r = b.through(15, pl["pocket"])
    assert r["total_kW"] == pytest.approx(r["mean_kW"] + r["diffusive_kW"])
    assert r["total_kW"] == pytest.approx(v["heat_out_kW"], rel=1e-4)                # closed yard: all heat leaves through the top
    assert abs(r["net_flow_m3s"]) < 1e-3 * max(r["exchange_m3s"], 1)
    assert abs(v["net_flow_m3s"]) < 1e-3


def test_purge_counts_less_than_plain_inflow_plus_diffusion(one):
    h, pl = one
    b = floors.Balance(h)
    cv = h.air & (h.z < 15)[:, None, None] & pl["pocket"]
    assert 0 < b.purge(cv) < 3600


def test_direction_names_with_and_without_zero(tree):
    assert floors.load_heat("base", 50).direction == 50 and (50, "") in floors.available("base")


def test_warmest_pocket_is_the_courtyard(one):
    r = floors.warmest_pocket(*one)
    assert r["H_m"] == 20 and r["Ri"] == pytest.approx(9.81 / 300 * r["dT_K"] * 20 / r["U_ms"] ** 2)


def test_refuses_unequal_pairs(tree):
    a, b = floors.load_heat("base", 270), floors.load_heat("gap", 270, "K5")
    with pytest.raises(ValueError, match="K"):
        cp.check_pair(a, b)
    with pytest.raises(ValueError, match="direction"):
        cp.check_pair(a, floors.load_heat("gap", 50))


def test_common_cells_only(tree):
    a, b = floors.load_heat("base", 270), floors.load_heat("gap", 270)
    air, walls = cp.common([a, b])
    assert not air[0, 30, 24] and b.air[0, 30, 24]                                    # the opened parcel does not enter
    assert walls[0, 28, 24] == 0                                                     # its wall is gone in one design: no facade
    assert walls[0, 21, 24] == 1


def test_a_design_against_itself_is_never_resolved(tree):
    h = floors.load_heat("base", 270)
    pl = floors.places("base", h.T.shape, h.cell)
    lim = {k: {270: 0.0} for k in floors.measures(h, pl)}
    rows = cp.pair("base", "base", 270, pl, 20.0, lim)
    assert rows and not any(r["resolved"] for r in rows)


def test_utci_slope_follows_the_wind(tree):
    from heatvol import walls
    f = paths.ensure(paths.WEATHER / "choice.json")
    doc = {"main_hour": "h", "hours": {"h": {"run_direction": 270, "wind": 2.0}}}
    f.write_text(json.dumps(doc))
    slow = floors.utci_slope()[0]
    doc["hours"]["h"]["wind"] = 5.0
    f.write_text(json.dumps(doc))
    assert floors.utci_slope()[:3] == pytest.approx([float(v) for v in walls.utci_slope(5.0)])
    assert 0.7 < slow < floors.utci_slope()[0] < 1.1
    np.savez(paths.ensure(paths.RESULTS / "base/sdk/utci_h.npz"), grid=np.full((256, 256), 35.0) + np.arange(256) / 100)
    m = floors.to_metres(np.arange(52 * 52).reshape(52, 52))
    assert m.shape == (256, 256) and m[7, 13] == 1 * 52 + 2


def test_light_wells_are_left_out_but_courtyards_and_edges_stay():
    air = np.ones((2, 20, 20), bool)
    air[0, 3:6, 3:6] = False; air[0, 4, 4] = True                                    # one closed cell
    air[0, 9:16, 9:16] = False; air[0, 11:14, 11:14] = True                          # closed, 9 cells
    air[0, 0:2, 18] = False; air[0, 1, 18:] = False                                  # one cell at the edge of the field
    w = floors.light_wells(air)
    assert w.sum() == 1 and w[0, 4, 4]


def test_utci_split_masks_cells_that_kept_the_station_wind(tree):
    rng = np.random.default_rng(1)
    U = 35 + rng.random((256, 256))
    local = U + 2.0
    local[:40] = U[:40]                                                              # silent fallback
    for case, shade, wind in (("base", 0.0, 0.0), ("gap", -0.5, 0.1)):
        for n, g in (("utci", U + shade), ("utci_wind", np.where(local == U, U + shade, local + shade + wind))):
            np.savez(paths.ensure(paths.RESULTS / case / "sdk" / f"{n}_h.npz"), grid=g)
    q = cp.utci_split("base", "gap")
    z = q["zones"]["square"]
    assert (z["shade"], z["wind"]) == pytest.approx((-0.5, 0.1)) and 0.1 < q["masked_share"] < 0.2


def row(**k):
    return dict(above_noise=True, noise_measured=True, sign_kept_for_all_K=True, ranking_allowed=True) | k


def test_verdict_needs_every_condition():
    assert cp.verdict(row())["resolved"] is True
    for k in row():
        v = cp.verdict(row(**{k: False}))
        assert v["resolved"] is False and v["reason"]


def test_turned_and_mirrored_maps_come_back(tree):
    rng = np.random.default_rng(0)
    L = rng.random((256, 256))
    Y, X = np.mgrid[:256, :256]
    turned, mirrored = np.empty_like(L), np.empty_like(L)
    turned[X, 255 - Y] = L                                                           # p' = (256 - y, x), array index [y', x']
    mirrored[Y, 255 - X] = L
    for case, d, a in (("twobox", 270, L), ("mirror", 90, mirrored), ("rot90", 180, turned)):
        paths.ensure(paths.RESULTS / case / "sdk" / f"g_1p75_speed_{d:03d}.json").write_text(json.dumps({"output": a.tolist()}))
    s = cp.symmetry()
    assert s["3D turned run"]["cell_mean_abs"] == 0 and s["3D mirror run"]["cell_mean_abs"] == 0 and s["3D self"]["cell_mean_abs"] > .2


def test_summary_and_figures(tree, monkeypatch):
    small = lambda *a, **k: cp_noise(*a, **{**k, "members": 2})
    cp_noise = cp.wind_noise
    monkeypatch.setattr(cp, "wind_noise", small)
    p, doc = cp.write(["base", "gap"])
    doc = json.loads(p.read_text(), parse_constant=lambda c: pytest.fail(f"{c} in JSON"))
    assert doc["source"] == "synthetic" and doc["main_direction"] == 270
    text = " ".join(doc["caveats"])
    assert "4.8 m" in text and "5,254" in text and "14,588" in text
    r = next(r for r in doc["comparisons"] if r["metric"] == cp.PRIMARY and r["direction"] == 270)
    assert r["closures_tested"] == 3 and r["delta_low"] <= r["delta"] <= r["delta_high"]
    assert doc["noise"]["measured"] is False and not any(q["resolved"] for q in doc["comparisons"])      # no second run of the city: nothing is resolved
    for k in ("T", "H", "U", "value", "small"):
        assert k in doc["cases"]["base"]["270"]["richardson_pocket"]
    for m in doc["cases"]["base"]["270"].values():
        assert m["low"] <= m["value"] <= m["high"] and m["provenance"] in ("real", "model", "mocked")
    assert doc["richardson"]["base"]["270"]["canopy"]["H_m"] and doc["richardson"]["base"]["270"]["warmest_pocket"]["U_ms"]
    monkeypatch.setattr(figures, "cell_noise", lambda c, d: np.full(12, .05))
    names = {q.name for q in figures.draw(["base", "gap"])}
    assert {"section_base.png", "floors_base.png", "variants_diff.png", "summary.png", "floors_designs.png", "plan_designs.png", "utci_base.png"} <= names


def test_wind_arrow_points_downwind():
    assert np.allclose(figures.blow(270), [1, 0]) and np.allclose(figures.blow(0), [0, -1], atol=1e-12)


def test_a_building_lost_by_the_solver_is_found(tree):
    m = np.zeros((256, 256))
    for k, b in RING.items():
        c = np.array(b["coordinates"]).reshape(-1, 3)
        (x0, y0, _), (x1, y1, _) = c.min(0).astype(int), c.max(0).astype(int)
        m[y0:y1, x0:x1] = np.nan
    f = paths.ensure(paths.RESULTS / "base/sdk/g_1p75_speed_270.json")
    f.write_text(json.dumps({"output": m.tolist()}))
    assert cp.missing_buildings("base") == []
    m[145:160, 115:135] = 0.0                                                         # n2 is air
    f.write_text(json.dumps({"output": m.tolist()}))
    assert [q["id"] for q in cp.missing_buildings("base")] == ["n2"]
    f.unlink()


def test_a_snapshot_pair_is_at_most_an_indication():
    v = cp.verdict(row(basis=cp.SNAPSHOT))
    assert v["indication"] and not v["resolved"] and "snapshots" in v["reason"]
    assert not cp.verdict(row(basis=cp.SNAPSHOT, above_noise=False))["indication"]


def test_a_verdict_that_depends_on_the_height_is_unresolved():
    ok = {"15": dict(delta=.4, noise_floor=.1), "30": dict(delta=.3, noise_floor=.1)}
    assert cp.heights_agree(.5, ok)
    assert not cp.heights_agree(.5, {**ok, "30": dict(delta=.05, noise_floor=.1)})
    assert not cp.heights_agree(.5, {**ok, "30": dict(delta=-.3, noise_floor=.1)})
    assert not cp.verdict(row(same_at_all_heights=False))["indication"]


def test_exchange_has_no_verdict_without_a_wind_verdict():
    q = [dict(metric="wind_pocket", indication=False), dict(metric="ach_fresh_pocket", indication=True, resolved=False, reason="")]
    assert not cp.exchange_needs_wind(q)[1]["indication"]


def test_calibration_run_and_cool_use_the_geometry_of_base():
    assert floors.geometry_case("base-mast") == floors.geometry_case("cool") == "base"
    assert cp.REFERENCE["tower"] == "base-mast" and "base-mast" not in cp.cases_on_disk()
