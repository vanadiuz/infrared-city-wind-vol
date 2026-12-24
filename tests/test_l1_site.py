"""Lane L1 tests, no network. Run: PYTHONPATH=src pytest tests/test_l1_site.py"""
import json

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, box

from heatvol import site as S
from heatvol import variants as V


def ring_block():
    return Polygon(box(20, 20, 80, 80).exterior.coords, [box(35, 35, 65, 65).exterior.coords])


def test_prism_with_hole_is_closed_and_has_the_right_volume():
    r = S.mesh_report(S.prism(ring_block(), 0, 20))
    assert r["closed"] and r["volume"] == pytest.approx((3600 - 900) * 20)


def test_open_mesh_is_found_and_rebuilt():
    m = V.block_mesh(0, 10, 0, 10, 12)
    m["indices"] = m["indices"][:-3]
    assert not S.mesh_report(m)["closed"]
    fixed, how = S.clean(m)
    assert how == "rebuilt" and S.mesh_report(fixed)["volume"] == pytest.approx(1200)


def test_inside_out_mesh_is_not_accepted():
    m = V.block_mesh(0, 10, 0, 10, 12)
    m["indices"] = np.array(m["indices"]).reshape(-1, 3)[:, ::-1].ravel().tolist()
    assert not S.mesh_report(m)["closed"]
    assert S.mesh_report(S.clean(m)[0])["volume"] == pytest.approx(1200)


def test_rebuild_keeps_two_roof_levels():
    m = S.join([S.prism(box(0, 0, 10, 10), 0, 20), S.prism(box(10, 0, 20, 10), 0, 8)])
    r = S.rebuild(m)
    assert S.mesh_report(r)["volume"] == pytest.approx(2000 + 800, rel=1e-3)
    H, _ = S.height_raster({"a": r}, 1.0, 20)
    assert H[5, 5] == 20 and H[5, 15] == 8 and H[15, 5] == 0


def test_flat_remnant_on_the_ground_is_not_a_roof():
    m = S.join([S.prism(box(0, 0, 10, 10), 0, 20), S.prism(box(30, 0, 40, 10), 0, 0.01)])
    assert S.footprint(m).area == pytest.approx(100) and len({z for _, z in S.roof_faces(m)}) == 1


def test_clip_at_the_context_limit():
    far = S.prism(box(480, 100, 540, 120), 0, 10)          # x from the centre: 352 to 412 m
    out, log = S.select({"far": far, "out": S.prism(box(600, 0, 610, 10), 0, 5)})
    assert log["clipped"] == 1 and log["dropped_outside"] == 1
    assert max(out["far"]["coordinates"][0::3]) == pytest.approx(128 + 383, abs=0.01)


def test_raster_orientation_row0_south_col0_west():
    H, _ = S.height_raster({"a": V.block_mesh(0, 10, 0, 5, 9)}, 1.0, 20)
    assert H[0, 0] == 9 and H[0, 9] == 9 and H[4, 0] == 9 and H[5, 0] == 0 and H[0, 10] == 0


def test_courtyard_opens_when_one_side_goes():
    sides = {"s": V.block_mesh(20, 80, 20, 35, 20), "n": V.block_mesh(20, 80, 65, 80, 20),
             "w": V.block_mesh(20, 35, 35, 65, 20), "e": V.block_mesh(65, 80, 35, 65, 20)}
    assert [round(c.area) for c in S.courtyards(sides)] == [900]
    del sides["n"]
    assert S.courtyards(sides) == []


def test_save_refuses_tall_and_open(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "SITE", tmp_path)
    with pytest.raises(ValueError):
        S.save_case("bad", {"t": V.block_mesh(0, 10, 0, 10, 120)}, {"provenance": "mocked"})
    S.save_case("ok", {"t": V.block_mesh(0, 10, 0, 10, 20)}, {"provenance": "mocked"})
    with pytest.raises(ValueError):
        S.save_case("label", {"t": V.block_mesh(0, 10, 0, 10, 20)}, {"provenance": "synthetic"})
    b, meta = S.load_case("ok")
    assert meta["buildings"] == 1 and "t" in b


def test_transforms_keep_meshes_closed():
    for f in (V.mirror, V.rot90):
        out = f(V.twobox_solver())
        assert all(S.mesh_report(m)["closed"] for m in out.values())
    x = np.array(V.mirror(V.twobox_solver())["slab"]["coordinates"])[0::3]
    assert (x.min(), x.max()) == (69, 89)
    m = np.array(V.rot90(V.twobox_solver())["slab"]["coordinates"])
    assert (m[0::3].min(), m[0::3].max(), m[1::3].min(), m[1::3].max()) == (79, 179, 167, 187)


def test_field_transforms_undo_the_geometry_transforms():
    n = 6
    x = np.arange(n) + 0.5
    X, Y = np.meshgrid(x, x)

    def f(a, b):
        return a + 2 * b, 3 * a - b, a * b
    u, v, w = f(X, Y)
    U, W_, Q = f(Y, n - X)                       # original position of each point of the turned site
    back = V.unrotate_field(-W_[None], U[None], Q[None], 1.0, n)
    assert all(np.allclose(a[0], b) for a, b in zip(back, (u, v, w)))
    U, W_, Q = f(n - X, Y)
    back = V.mirror_field(-U[None], W_[None], Q[None], 1.0, n)
    assert all(np.allclose(a[0], b) for a, b in zip(back, (u, v, w)))


def test_field_transforms_use_the_site_centre_on_the_260_m_field():
    """52 columns of 5 m on a 256 m site. A field linear in x and y must come back exactly; reversing is 4 m off."""
    c = (np.arange(52) + 0.5) * 5
    X, Y = np.meshgrid(c, c)

    def f(a, b):
        return 1 + 2 * a + 3 * b, 5 - a + 4 * b, 7 * a - 2 * b
    want = f(X, Y)
    U, W_, Q = f(256 - X, Y)                     # original position of each point of the mirrored site
    m = V.mirror_field(-U[None], W_[None], Q[None])
    U, W_, Q = f(Y, 256 - X)                     # and of the turned site
    r = V.unrotate_field(-W_[None], U[None], Q[None])
    for got, exact in zip(m, want):
        assert np.allclose(got[0][:, :51], exact[:, :51]) and np.isnan(got[0][:, 51]).all()
    for got, exact in zip(r, want):
        assert np.allclose(got[0][:51], exact[:51]) and np.isnan(got[0][51]).all()
    assert np.allclose(X[0, ::-1] - (256 - X[0]), 4)


def test_reflection_keeps_solids_out():
    q = np.ones((1, 1, 52))
    q[0, 0, 20] = np.nan                         # column 20: columns 30 (needs 20, 21) and 31 (needs 19, 20) use it
    assert np.isnan(V.reflect_x(q)[0, 0]).nonzero()[0].tolist() == [30, 31, 51]


def test_odd_edges_survive_a_2m_grid_with_odd_faces():
    def snap(v):
        return 2 * round((v - 1) / 2) + 1
    for m in (V.twobox_solver(), V.mirror(V.twobox_solver()), V.rot90(V.twobox_solver())):
        for b in m.values():
            c = np.array(b["coordinates"]).reshape(-1, 3)[:, :2].ravel()
            assert all(snap(q) == q for q in c)


def test_shapely_has_constrained_triangulation():
    assert hasattr(shapely, "constrained_delaunay_triangles")


def pinched():
    """Two boxes in one mesh that touch along one vertical edge: closed by edge pairing, but four walls share it."""
    return S.join([V.block_mesh(0, 10, 0, 10, 12), V.block_mesh(10, 20, 10, 20, 12)])


def test_strict_check_refuses_a_shared_edge_and_the_rebuild_repairs_it():
    r = S.mesh_report(pinched())
    assert r["unpaired_edges"] == 0 and r["crowded_edges"] == 1 and not r["closed"]
    fixed, how = S.clean(pinched())
    r = S.mesh_report(fixed)
    assert how == "rebuilt" and r["closed"] and r["volume"] == pytest.approx(2400, rel=0.001)


def test_strict_check_refuses_collapsed_triangles():
    m = V.block_mesh(0, 10, 0, 10, 12)
    m["indices"] = m["indices"] + [0, 0, 1]
    assert not S.mesh_report(m)["closed"]


def test_steps_with_holes_become_one_clean_surface():
    low, high = ring_block(), Polygon(box(20, 20, 80, 35).exterior)
    r = S.mesh_report(S.stepped_solid([(8.0, low), (20.0, high)]))
    assert r["closed"] and r["volume"] == pytest.approx(2700 * 8 + 900 * 12)


# ---------- the files on disk ----------
CASES = ("base", "gap", "tower", "empty", "mirror", "rot90")


def on_disk(case):
    if not (S.SITE / f"{case}.json").exists():
        pytest.skip(f"{case}.json is not on disk")
    return S.load_case(case)


@pytest.mark.parametrize("case", CASES)
def test_case_file_format_and_meshes(case):
    b, meta = on_disk(case)
    assert meta["size_m"] == 256 and len(meta["sw_lonlat"]) == len(meta["centre_lonlat"]) == 2 and meta["source"]
    assert meta["provenance"] == ("real" if case == "base" else "mocked") and meta["note"]
    for m in b.values():
        r = S.mesh_report(m)
        assert r["closed"] and r["zmin"] > -0.01 and r["zmax"] < 100
        assert m["height_m"] == pytest.approx(r["zmax"], abs=1e-3)
        assert np.abs(np.reshape(m["coordinates"], (-1, 3))[:, :2] - 128).max() <= 384


def test_repair_kept_volume_and_footprint():
    old = S.SITE / "_superseded" / "base.json"
    if not old.exists():
        pytest.skip("no superseded file")
    before, after = json.loads(old.read_text())["buildings"], on_disk("base")[0]
    assert set(before) == set(after) and not S.mesh_report(before["W5500821"])["closed"]
    changed = [k for k in before if before[k] != after[k]]
    assert len(changed) == 18
    for k in changed:
        a, b = before[k], after[k]
        assert S.mesh_report(b)["volume"] == pytest.approx(S.mesh_report(a)["volume"], rel=0.01)
        assert S.footprint(b).area == pytest.approx(S.footprint(a).area, rel=0.01)
        assert b["height_m"] == pytest.approx(a["height_m"], abs=0.01)


def test_variants_change_one_parcel_only():
    base, gap, tower = (on_disk(c)[0] for c in ("base", "gap", "tower"))
    assert set(base) - set(gap) == {V.GAP_PARCEL} and all(gap[k] == base[k] for k in gap)
    assert set(base) == set(tower) and [k for k in base if tower[k] != base[k]] == [V.TOWER_PARCEL]
    assert tower[V.TOWER_PARCEL]["height_m"] == 60
    a, b = S.footprint(base[V.TOWER_PARCEL]), S.footprint(tower[V.TOWER_PARCEL])
    assert a.symmetric_difference(b).area < 0.5


def test_courtyards_kept_except_the_opened_one():
    base, gap, tower = (S.courtyards(on_disk(c)[0]) for c in ("base", "gap", "tower"))
    assert (len(base), len(gap), len(tower)) == (14, 13, 14)
    assert sum(c.area for c in base) - sum(c.area for c in gap) == pytest.approx(565, abs=1)


def test_gap_also_joins_the_second_yard():
    """The side wing of the gap parcel stood between C2 and the 270 m2 yard south of the tower parcel."""
    def ground_yard(case):
        solid = shapely.union_all([S.footprint(m) for m in on_disk(case)[0].values()])
        solid = solid.buffer(0.5, join_style=2).buffer(-0.5, join_style=2)
        air = box(-20, -20, 276, 276).difference(solid)
        return next(p for p in air.geoms if p.contains(shapely.Point(97, 27)))
    c2 = shapely.Point(72, 38)
    assert ground_yard("base").area == pytest.approx(269.5, abs=1) and not ground_yard("base").contains(c2)
    assert ground_yard("gap").contains(c2)


@pytest.mark.parametrize("case", ("base", "gap", "tower"))
def test_footprints_do_not_overlap(case):
    shapes = [S.footprint(m) for m in on_disk(case)[0].values()]
    tree = shapely.STRtree(shapes)
    i, j = tree.query(shapes, predicate="intersects")
    worst = max(shapes[p].intersection(shapes[q]).area for p, q in zip(i, j) if p < q)
    assert worst < 0.5       # m2; survey slivers along party walls, the largest measured is 0.29


def test_mirror_and_rot90_files_are_exact():
    want = V.twobox_solver()
    b = on_disk("mirror")[0]
    back = V.mirror(b)
    turned = on_disk("rot90")[0]
    for _ in range(3):
        turned = V.rot90(turned)
    for k in want:
        assert back[k]["coordinates"] == want[k]["coordinates"] == turned[k]["coordinates"]
        assert S.mesh_report(back[k])["closed"]
