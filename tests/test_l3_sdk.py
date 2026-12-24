"""Lane L3. No network, no tokens. Synthetic boxes only."""
import json
import types

import numpy as np
import pytest

from heatvol import sdk_runs as S
from heatvol import walls as W
from heatvol import weather as X
from heatvol.site import prism
from heatvol.types import WindField

REC = {"t_air": 30.0, "dni": 600.0, "dhi": 150.0, "ghi": 600.0, "sun_elevation": 45.0, "sun_azimuth": 250.0}


def box_mesh(x0=30, x1=70, y0=30, y1=70, h=20, deg=0):
    from shapely import affinity
    from shapely.geometry import box
    return prism(affinity.rotate(box(x0, y0, x1, y1), deg), 0, h)


def still(buildings, size=100.0, speed=1.0, cell=5.0, nz=8):
    import shapely
    n = int(size / cell)
    c = (np.arange(n) + .5) * cell
    x, y = np.meshgrid(c, c)
    z = (np.arange(nz) + .5) * cell
    s = np.zeros((nz, n, n), bool)
    for m in buildings.values():
        s |= shapely.contains_xy(W.footprint(m), x, y)[None] & (z < max(m["coordinates"][2::3]))[:, None, None]
    u = np.where(s, np.nan, speed)
    return WindField(u, u * 0, u * 0, cell, z, 270, speed, "test")


def groups(m, t, **rec):
    g = W.mock_walls({"a": m}, {**REC, **rec})
    g["t"] = np.vectorize(t.get)(g["azimuth"]).astype(float) if isinstance(t, dict) else np.full(len(g["t"]), float(t))
    return g


def test_known_orientation_and_air_cell():
    """Box over cells 6..13. Walls: north 31, east 32, south 33, west 34 degC in 30 degC air."""
    m = box_mesh()
    q, r = W.wall_flux({"a": m}, still({"a": m}), groups(m, {0: 31, 90: 32, 180: 33, 270: 34}), 30.0, h_fixed=1.0)
    assert {k: round(v.max(), 9) for k, v in q.items()} == {"yp": 1, "xp": 2, "ym": 3, "xm": 4}
    where = {k: tuple(sorted({(int(a)) for a in np.nonzero(v)[1 if k[0] == "y" else 2]})) for k, v in q.items()}
    assert where == {"xm": (5,), "xp": (14,), "ym": (5,), "yp": (14,)}        # west air cell 5, east 14; south row 5, north 14
    assert not any((v[~still({"a": m}).fluid] != 0).any() for v in q.values())


def test_transport_reads_the_same_walls():
    from heatvol import transport as T
    m = box_mesh()
    wind = still({"a": m})
    mask = W.wall_faces(~wind.fluid)
    for k in mask:
        assert (mask[k] == T.wall_mask(wind.fluid, k)).all(), k


def test_box_heat_is_exact():
    m = box_mesh()
    _, r = W.wall_flux({"a": m}, still({"a": m}), groups(m, 40.0), 30.0, "low")
    assert r["wall_heat_MW"] * 1e6 == pytest.approx((2.8 + 3.0) * 10 * 4 * 40 * 20, rel=1e-9)
    assert r["area_no_air_face_m2"] == r["area_party_wall_m2"] == 0


@pytest.mark.parametrize("deg", [16, 30])
def test_turned_block_keeps_its_true_heat(deg):
    """One 40 x 40 x 20 m block turned by 16 degrees, like Volkertplatz. True wall: 3200 m2. The stairs are longer."""
    m = box_mesh(deg=-deg)                                                      # shapely turns anticlockwise
    g = {k: [] for k in ("building", "azimuth", "x", "y", "z", "area", "t")}
    for side in (0, 90, 180, 270):
        az = np.deg2rad(side + deg)
        for s in np.arange(-17.5, 20, 5):
            for z in (2.5, 7.5, 12.5, 17.5):
                x, y = 50 + 20 * np.sin(az) + s * np.cos(az), 50 + 20 * np.cos(az) - s * np.sin(az)
                for k, v in zip(g, ("a", side, x, y, z, 25.0, 40.0)):
                    g[k].append(v)
    wind = still({"a": m})
    q, r = W.wall_flux({"a": m}, wind, {k: np.array(v) for k, v in g.items()}, 30.0, h_fixed=5.0)
    true = 5 * 10 * 4 * 40 * 20
    assert sum(v.sum() for v in q.values()) * 25 == pytest.approx(true, rel=1e-9)
    naive = 5 * 10 * sum(f.sum() for f in W.wall_faces(~wind.fluid).values()) * 25
    assert naive / true > 1.1                                                  # what a flux on every stair face would give
    assert all(v.sum() * 25 == pytest.approx(true / 4, rel=1e-9) for v in q.values())


def test_party_wall_gives_no_heat():
    a, b = box_mesh(30, 50), box_mesh(50, 70)
    both = {"a": a, "b": b}
    g = [groups(m, 40.0) for m in (a, b)]
    g = {k: np.concatenate([x[k] for x in g]) for k in g[0]}
    q, r = W.wall_flux(both, still(both), g, 30.0, h_fixed=1.0)
    assert r["area_party_wall_m2"] == pytest.approx(2 * 40 * 20) and r["wall_heat_MW"] * 1e6 == pytest.approx(10 * 160 * 20)


def test_cold_wall_takes_heat_and_missing_values_are_counted():
    m = box_mesh()
    g = groups(m, 25.0)
    g["t"][:3] = np.nan
    _, r = W.wall_flux({"a": m}, still({"a": m}), g, 30.0)
    assert r["wall_heat_MW"] < 0 and r["area_no_value_m2"] == pytest.approx(75)


def test_ground_and_roof():
    s = np.zeros((4, 3, 3), bool)
    s[:2, 1, 1] = True
    g, r = W.flat_flux(s, np.full((3, 3), 600.0), np.full((3, 3), 600.0))
    assert g[1, 1] == 0 and g[0, 0] == pytest.approx(0.4 * 0.8 * 600)
    assert r[1, 1] == pytest.approx(0.5 * 0.8 * 600) and r.sum() == r[1, 1]


def test_coarsen_keeps_rows_and_fills_gaps():
    a = np.repeat(np.arange(256.0)[:, None], 256, 1)
    a[:10, :10] = np.nan
    g = W.coarsen(a, 5.0, 52)
    assert g.shape == (52, 52) and np.isfinite(g).all() and g[51, 0] == 255 and g[2, 0] == 12


def test_sun_angles_and_directions():
    el, az = X.sun(6, 21, 12)
    assert el == pytest.approx(65.2, abs=0.2) and az == pytest.approx(182.2, abs=0.7)
    assert X.angle(350, 10) == 20 and X.nearest_run(355, (320, 50, 140)) == (320, 35.0)


def test_richardson_estimate_separates_the_hours():
    assert X.richardson_estimate(5.0)["high"] < 0.5 < 2 < X.richardson_estimate(2.0)["low"]


class Req(types.SimpleNamespace):
    def model_copy(self, update):
        return Req(**{**vars(self), **update})


def test_weather_is_taken_at_the_hour_of_the_sun():
    keys = set(S.FIELDS.values())
    rec = {"hour": 15, "day": {k: list(range(24)) for k in keys}, "before": {k: [7.0] * 36 for k in keys}}
    late = list(range(1, 25))                                                  # what the service hands out
    r = S.align(Req(dry_bulb_temperature=late, direct_normal_radiation=[16], weather_history={"wind-speed": [1.0] * 36}), rec)
    assert r.dry_bulb_temperature[15] == 15 and r.direct_normal_radiation == [15] and r.weather_history["wind-speed"][0] == 7.0


def test_one_kelvin_more_keeps_the_vapour():
    r = S.warmer(Req(dry_bulb_temperature=[33.7], relative_humidity=[37.0]), 1.0)
    e = [h * S.vapour_pressure_sat(t) for h, t in ((37.0, 33.7), (r.relative_humidity[0], 34.7))]
    assert r.dry_bulb_temperature == [34.7] and e[0] == pytest.approx(e[1])


class StubWalls:
    """Imitates the documented interface of the wall result."""
    def __init__(self, hours):
        self.daily_profile = np.arange(hours)[:, None] + np.array([20.0, 25.0])

    def __len__(self):
        return 2

    def summary_columns(self):
        return {"building-id": ["a", "b"], "facing-azimuth-deg": np.array([180.0, 270.0]), "x-m": np.array([1.0, 2.0]),
                "y-m": np.array([3.0, 4.0]), "z-m": np.array([2.0, 7.0]), "area-m2": np.array([10.0, 20.0])}


def stub(hours=24, size=512):
    grid = np.full((size, size), np.nan)
    grid[:256, :256] = 1.0
    return types.SimpleNamespace(warnings=["TEST"], bounds=None, physical_grid=lambda: grid, wall_surface_temperature=StubWalls(hours))


def test_wall_result_survives_the_way_to_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "RESULTS", tmp_path)
    monkeypatch.setattr(W, "WEATHER", tmp_path)
    (tmp_path / "hot.json").write_text(json.dumps({"hour": 15}))
    path = tmp_path / "base/sdk/walls_hot.npz"
    S.to_npz("walls_hot", stub(), path, {"provenance": "model"})
    g = W.read_walls("base", "hot")
    assert g["building"].tolist() == ["a", "b"] and g["t"].tolist() == [35.0, 40.0]
    with np.load(path) as d:
        assert d["grid"].shape == (256, 256) and json.loads(str(d["meta"]))["warnings"] == ["TEST"]
    with pytest.raises(ValueError, match="daily profile"):
        S.to_npz("walls_hot", stub(1), path, {})


def test_token_cap_stops_before_a_run(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "TOKENS", tmp_path / "TOKENS.jsonl")
    S.log({"tokens": S.LANE_CAP - 5})
    monkeypatch.setattr(S, "client", lambda: None)
    monkeypatch.setattr(S, "requests", lambda c, case: {"x": (None, False, "h")})
    monkeypatch.setattr(S, "plan", lambda *a: {"x": 10.0})
    with pytest.raises(RuntimeError, match="above"):
        S.run("base")


def test_production_address_is_refused(monkeypatch):
    monkeypatch.setenv("INFRARED_BASE_URL", "https://example.invalid")
    with pytest.raises(RuntimeError, match="staging"):
        S.client()


def test_utci_slope_follows_the_wind():
    best, low, high = W.utci_shift([0.0, 2.0], 5.0)
    assert best.tolist() == [0.0, 1.98] and low[1] < best[1] < high[1]
    assert W.utci_shift(1.0, 2.0)[0] == pytest.approx(0.81) and W.utci_slope(3.5)[0] == pytest.approx(0.90)
    with pytest.raises(ValueError):
        W.utci_slope(12.0)


def test_local_wind_gets_the_direction_of_the_same_hour():
    rec = {"hour": 14, "day": {"wind": list(range(24)), "wind_dir": [10 * i for i in range(24)]}, "before": {}}
    r = S.align(Req(wind_speed=[0] * 24, _wind_direction=[0] * 24), rec)
    assert r._wind_direction[14] == 140 and r.wind_speed[14] == 14


def test_raw_result_is_on_disk_before_the_check(tmp_path, monkeypatch):
    from infrared_sdk.tiling._area_result_type import AreaResult
    r = AreaResult.from_dict({"polygon": {}, "analysis_type": "x", "grid_shape": [2, 2], "merged_grid": [[1.0, None], [3.0, 4.0]]})
    S.save_raw(r, tmp_path / "raw/a.json.gz")
    g = S.load_raw(tmp_path / "raw/a.json.gz").physical_grid()
    assert np.isnan(g[0, 1]) and g[1].tolist() == [3.0, 4.0]


def test_cool_changes_only_sealed_ground_in_the_zones(tmp_path, monkeypatch):
    ring = lambda x0, y0, x1, y1: {"ring": [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]}
    (tmp_path / "zones.json").write_text(json.dumps({"courtyard_C2": ring(20, 20, 40, 40), "square": ring(100, 100, 150, 140)}))
    monkeypatch.setattr(W, "SITE", tmp_path)
    q = np.full((52, 52), 100.0)
    q[4, 4] = 0.0                                                              # a building cell inside C2
    planted = np.zeros((256, 256), bool)
    planted[100:140, 100:125] = True                                           # west half of the square has plants already
    new, kw, _ = W.cooled_ground(q, 5.0, "mid", planted)
    assert kw == {"courtyard_C2": pytest.approx(100 * .5 * (400 - 25) / 1e3), "square": pytest.approx(100 * .5 * 1000 / 1e3)}
    assert new[5, 5] == 50 and new[4, 4] == 0 and new[22, 22] == 100 and new[22, 27] == 50 and new[45, 45] == 100
    assert (q - new).sum() * 25 / 1e3 == pytest.approx(sum(kw.values()))
