"""L3: surface temperatures -> heat flux into the air cells (HeatInputs).

q_wall keys name the OUTWARD NORMAL of the wall (contract item 12); the flux sits on the air cell in front of it:
    xm looks west (azimuth 270), solid at i+1      xp looks east (90), solid at i-1
    ym looks south (180), solid at j+1             yp looks north (0), solid at j-1

    python -m heatvol.walls base gap tower cool       # reports, results/<case>/sdk/inputs_<hour>_<dir>.npz
"""
import json
import sys

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .field3d import load_wind
from .paths import RESULTS, SITE, WEATHER, ensure
from .site import footprint, load_case, roof_faces
from .types import HeatInputs
from .weather import DIRECTIONS, angle, nearest_run

FACES = {"xm": (2, 1, 270.0), "xp": (2, -1, 90.0), "ym": (1, 1, 180.0), "yp": (1, -1, 0.0)}   # axis, step to solid, azimuth
REACH = 10.0        # m, a wall group is placed on an air face at most this far away
# h = a + b V in W/(m2 K), V = speed in the air cell in front of the wall. Published fits; which one holds here is MOCKED.
#   low  Watmuff et al. 1977, 2.8 + 3.0 V: convection only, small plate
#   mid  McAdams, rough surface, 7.4 + 3.8 V: near the middle of the range (may contain some radiation)
#   high Hagishima & Tanimoto 2003, vertical wall outdoors, 4.47 + 10.21 V
H_MODELS = {"low": (2.8, 3.0), "mid": (7.4, 3.8), "high": (4.47, 10.21)}
ALBEDO = 0.20                                                       # MOCKED
# Share of the absorbed sun that heats the air (rest: storage, long wave, evaporation). MOCKED.
SHARES = {"low": (0.25, 0.35), "mid": (0.40, 0.50), "high": (0.55, 0.65)}      # ground, roof


def solid_of(wind):
    return ~wind.fluid


def speed_of(wind):
    return np.sqrt(np.nan_to_num(wind.u) ** 2 + np.nan_to_num(wind.v) ** 2 + np.nan_to_num(wind.w) ** 2)


def wall_faces(solid):
    """{key: bool [z, y, x]}: air cells with a wall of that outward normal behind them."""
    out = {}
    for key, (axis, step, _) in FACES.items():
        near = np.zeros_like(solid)
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = (slice(1, None), slice(None, -1)) if step < 0 else (slice(None, -1), slice(1, None))
        near[tuple(a)] = solid[tuple(b)]
        out[key] = near & ~solid
    return out


# ---------- wall temperatures ----------
def read_walls(case, hour_id):
    """Wall groups of an SDK run at the hour asked for."""
    rec = json.loads((WEATHER / f"{hour_id}.json").read_text())
    with np.load(RESULTS / case / "sdk" / f"walls_{hour_id}.npz") as d:
        return {"building": d["building_id"].astype(str), "azimuth": d["facing_azimuth_deg"], "x": d["x_m"],
                "y": d["y_m"], "z": d["z_m"], "area": d["area_m2"], "t": d["profile"][rec["hour"]].astype(float)}


def mock_walls(buildings, rec, band=5.0, absorb=0.6, h_out=17.0, lit=0.5, length=5.0):
    """MOCKED stand-in without an SDK run: sol-air temperature on the four sides of each bounding box, cut in
    pieces of about 5 x 5 m, half of the direct sun blocked by the neighbours."""
    el, az = np.deg2rad(rec["sun_elevation"]), rec["sun_azimuth"]
    rows = {k: [] for k in ("building", "azimuth", "x", "y", "z", "area", "t")}
    for name, m in buildings.items():
        x0, y0, x1, y1 = footprint(m).bounds
        top = max(m["coordinates"][2::3])
        nz = max(1, int(np.ceil(top / band)))
        for azi, a, b in ((0, (x0, y1), (x1, y1)), (90, (x1, y0), (x1, y1)), (180, (x0, y0), (x1, y0)), (270, (x0, y0), (x0, y1))):
            beam = lit * rec["dni"] * np.cos(el) * max(0.0, np.cos(np.deg2rad(az - azi)))
            t = rec["t_air"] + absorb * (beam + 0.5 * rec["dhi"] + 0.1 * rec["ghi"]) / h_out
            whole = np.hypot(b[0] - a[0], b[1] - a[1])
            n = max(1, int(np.ceil(whole / length)))
            for s in (np.arange(n) + 0.5) / n:
                for z in (np.arange(nz) + 0.5) * top / nz:
                    for k, v in zip(rows, (name, azi, a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), z, whole / n * top / nz, t)):
                        rows[k].append(v)
    return {k: np.array(v) for k, v in rows.items()}


def buried(groups, buildings, size, step=1.0):
    """True for groups that look into another building (party walls): 1 m in front of them is inside a taller part."""
    a = np.deg2rad(groups["azimuth"])
    x, y = groups["x"] + step * np.sin(a), groups["y"] + step * np.cos(a)
    out, window = np.zeros(len(x), bool), shapely.box(-20, -20, size + 20, size + 20)
    for m in buildings.values():
        for p, h in roof_faces(m):
            if p.intersects(window):
                out |= (h > groups["z"]) & shapely.contains_xy(p, x, y)
    return out


def wall_flux(buildings, wind, groups, t_air, level="mid", h_fixed=None):
    """(q_wall, report). Each group gives area * h * (T_wall - T_air) to the nearest air face of the same facing.
    The grid therefore holds exactly the heat of the placed groups, whatever the staircase does to turned walls."""
    solid, cell, z, speed = solid_of(wind), wind.cell, wind.z, speed_of(wind)
    size = solid.shape[1] * cell
    a, b = H_MODELS[level]
    ok = np.isfinite(groups["t"]) & (groups["area"] > 0)
    inside = (groups["x"] >= 0) & (groups["y"] >= 0) & (groups["x"] <= size) & (groups["y"] <= size)
    hidden = buried(groups, buildings, size)
    use = ok & inside & ~hidden
    placed, dist, used, heat_faces = np.zeros(len(use), bool), np.full(len(use), np.nan), 0, 0.0
    watts, q_wall, by_side, n_faces = np.zeros(len(use)), {}, {}, 0
    for key, near in wall_faces(solid).items():
        axis, step, azi = FACES[key]
        k, j, i = np.nonzero(near)
        g = np.flatnonzero(use & (angle(groups["azimuth"], azi) <= 45))
        full = np.zeros(solid.shape)
        if len(k) and len(g):
            x = (i + 0.5 + (0.5 * step if axis == 2 else 0)) * cell
            y = (j + 0.5 + (0.5 * step if axis == 1 else 0)) * cell
            d, f = cKDTree(np.c_[x, y, z[k]]).query(np.c_[groups["x"][g], groups["y"][g], groups["z"][g]],
                                                   distance_upper_bound=REACH)
            g, f, d = g[np.isfinite(d)], f[np.isfinite(d)], d[np.isfinite(d)]
            c = k[f], j[f], i[f]
            h = np.full(len(g), float(h_fixed)) if h_fixed is not None else a + b * speed[c]
            watts[g] = groups["area"][g] * h * (groups["t"][g] - t_air)
            np.add.at(full, c, watts[g] / cell ** 2)
            placed[g], dist[g] = True, d
        q_wall[key] = full
        n_faces += len(k)
        used += int((full != 0).sum())
        by_side[key] = float(full.sum() * cell ** 2 / 1e6)
    A = groups["area"]
    grid = sum(q.sum() for q in q_wall.values()) * cell ** 2
    if abs(grid - watts.sum()) > 1e-6 * max(1.0, np.abs(watts).sum()):
        raise RuntimeError(f"heat lost between walls and cells: {watts.sum():.1f} W -> {grid:.1f} W")
    lost = use & ~placed
    h_mean = float(watts[placed].sum() / (A[placed] * (groups["t"][placed] - t_air)).sum()) if placed.any() else None
    every = np.concatenate([q[q != 0] for q in q_wall.values()]) if used else np.zeros(1)
    return q_wall, {"wall_heat_MW": float(grid / 1e6), "wall_heat_groups_MW": float(watts.sum() / 1e6), "by_side_MW": by_side,
                    "area_placed_m2": float(A[placed].sum()), "area_party_wall_m2": float(A[ok & inside & hidden].sum()),
                    "area_no_air_face_m2": float(A[use & ~placed].sum()), "area_outside_m2": float(A[ok & ~inside].sum()),
                    "area_no_value_m2": float(A[~ok].sum()), "faces": n_faces, "faces_with_heat": used,
                    "grid_wall_area_m2": n_faces * cell ** 2,
                    "median_distance_m": float(np.nanmedian(dist)) if placed.any() else None,
                    "h_level": level, "h_mean": h_mean,
                    "heat_no_air_face_MW": float((A[lost] * (groups["t"][lost] - t_air)).sum() * (h_mean or 0.0) / 1e6),
                    "mean_q_wall": float(watts.sum() / max(A[placed].sum(), 1.0)),
                    "q_cell_min": float(every.min()), "q_cell_max": float(every.max())}


# ---------- ground and roofs ----------
def coarsen(grid, cell, n):
    """1 m grid -> n x n mean over cell x cell metres, NaN ignored. Empty cells take the nearest value."""
    out, c = np.full((n, n), np.nan), int(round(cell))
    for j in range(n):
        for i in range(n):
            block = grid[j * c:(j + 1) * c, i * c:(i + 1) * c]
            if block.size and np.isfinite(block).any():
                out[j, i] = np.nanmean(block)
    j, i = distance_transform_edt(np.isnan(out), return_distances=False, return_indices=True)
    return out[j, i]


def flat_flux(solid, sun_ground, sun_roof, level="mid"):
    """MOCKED: share * (1 - albedo) * sun, on open ground and on roofs. sun_* in W/m2 [y, x]."""
    ground, roof = SHARES[level]
    q_ground = np.where(solid[0], 0.0, ground * (1 - ALBEDO) * sun_ground)
    return q_ground, np.where(solid[0] & ~solid[-1], roof * (1 - ALBEDO) * sun_roof, 0.0)


# Case `cool` (contract item 14): base geometry, wind, walls and roofs; ground of these zones unsealed and planted.
# Share of the sealed-ground flux that is removed. MOCKED, bracketed by two sources we read (runs/logs/L3.md):
#   low  0.35: QH/Q* 0.38 over unirrigated grassland against 0.59 in a quarter with 44 % plants (Christen et al., EPiCC Vancouver)
#   high 0.65: grass parking against asphalt, -100 to -150 W/m2 by day (Takebayashi & Moriyama 2009), of our 190 W/m2 in the sun
SOURCE_CASE = {"cool": "base"}
COOL_ZONES = ("courtyard_C2", "square")
COOL_CUT = {"low": 0.35, "mid": 0.50, "high": 0.65}


def planted_today(n=256):
    """1 m map: True where the public ground layer already has plants or soil. That ground cannot be unsealed again."""
    from infrared_sdk import lon_lat_to_local
    layers = json.loads((RESULTS / "_shared" / "layers.json").read_text())["ground_materials"]
    corner = load_case("base")[1]["sw_lonlat"]
    c = np.arange(n) + 0.5
    x, y = np.meshgrid(c, c)
    out = np.zeros((n, n), bool)
    for name in ("vegetation", "soil"):
        for f in layers[name]["features"]:
            g = f["geometry"]
            for poly in {"Polygon": [g["coordinates"]], "MultiPolygon": g["coordinates"]}.get(g["type"], []):
                rings = [[lon_lat_to_local(corner, *p[:2])[:2] for p in r] for r in poly]
                out |= shapely.contains_xy(shapely.Polygon(rings[0], rings[1:]).buffer(0), x, y)
    return out


def cooled_ground(q_ground, cell, cut="mid", planted=None):
    """(q_ground of `cool`, {zone: kW removed}, {zone: details}). Only sealed ground inside the zones is changed."""
    zones, n = json.loads((SITE / "zones.json").read_text()), q_ground.shape[0]
    planted = planted_today() if planted is None else planted
    c = np.arange(planted.shape[0]) + 0.5
    x, y = np.meshgrid(c, c)
    out, removed, info = q_ground.copy(), {}, {}
    for name in COOL_ZONES:
        inside = shapely.contains_xy(shapely.Polygon(zones[name]["ring"]), x, y)
        full = np.zeros((int(n * cell),) * 2)
        full[:len(c), :len(c)] = inside & ~planted
        k = int(cell)
        share = full.reshape(n, k, n, k).mean((1, 3))                 # part of each 5 m cell that gets unsealed
        less = COOL_CUT[cut] * share * q_ground
        out -= less
        air = q_ground > 0
        removed[name] = float(less.sum() * cell ** 2 / 1e3)
        info[name] = {"zone_m2": float(inside.sum()), "planted_today_share": float(planted[inside].mean()),
                      "unsealed_air_cells_m2": float((share * air).sum() * cell ** 2)}
    return out, removed, info


def build(case, hour=None, direction=None, u_ref=None, level="mid", wind=None, cut="mid"):
    """(HeatInputs, report). `level` = low, mid or high moves h and the two shares together. `cut` = low, mid or
    high is the reduction of the ground flux in case `cool`; other cases ignore it."""
    asked, case = case, SOURCE_CASE.get(case, case)
    hour = hour or json.loads((WEATHER / "choice.json").read_text())["main_hour"]
    rec = json.loads((WEATHER / f"{hour}.json").read_text())
    if direction is None:
        direction = nearest_run(rec["wind_dir"], DIRECTIONS)[0]
    wind = wind or load_wind(case, direction, u_ref or rec["wind"])
    solid, cell, n = solid_of(wind), wind.cell, wind.u.shape[1]
    buildings, _ = load_case(case)
    sdk = RESULTS / case / "sdk"
    real = (sdk / f"walls_{hour}.npz").exists()
    groups = read_walls(case, hour) if real else mock_walls(buildings, rec)
    q_wall, report = wall_flux(buildings, wind, groups, rec["t_air"], level)
    if (sdk / f"solar_ground_{hour}.npz").exists():
        with np.load(sdk / f"solar_ground_{hour}.npz") as d:
            sun, sun_label = coarsen(d["grid"] * 1000.0, cell, n), "model"        # kWh/m2 in one hour -> W/m2
    else:
        sun, sun_label = np.full((n, n), 0.5 * (rec["ghi"] + rec["dhi"])), "mocked"                  # half the beam
    q_ground, q_roof = flat_flux(solid, sun, np.full((n, n), rec["ghi"]), level)
    if asked == "cool":
        q_ground, removed, info = cooled_ground(q_ground, cell, cut)
        report.update(cut=cut, cut_share=COOL_CUT[cut], removed_kW=removed, zones=info)
    a = cell ** 2 / 1e6
    report.update(case=asked, source_case=case, hour=hour, direction=direction, u_ref=wind.u_ref, t_wall_source="model" if real else "mocked",
                  ground_heat_MW=float(q_ground.sum() * a), roof_heat_MW=float(q_roof.sum() * a))
    total = report["wall_heat_MW"] + report["ground_heat_MW"] + report["roof_heat_MW"]
    report["total_heat_MW"], report["heat_over_sun"] = total, total / (rec["ghi"] * (n * cell) ** 2 / 1e6)
    prov = {"t_air": "real", "wind": "real", "t_wall": "model" if real else "mocked", "sun_ground": sun_label,
            "h": "mocked", "q_wall": "mocked", "q_ground": "mocked", "q_roof": "mocked"}       # the weakest input wins
    return HeatInputs(q_ground, q_roof, q_wall, rec["t_air"], prov), report


def build_inputs(case, hour=None, direction=None, u_ref=None, level="mid", cut="mid"):
    """Contract interface. The flux depends on the wind through h, so pass the direction of the wind you solve on."""
    return build(case, hour, direction, u_ref, level, cut=cut)[0]


# ---------- UTCI overlay ----------
# Wind at 10 m (m/s): change of UTCI per K of air temperature, (low, median, high) over both project hours and radiant
# minus air temperature 0, 15, 30, 45 K. UTCI polynomial, pythermalcomfort 4.9.1, vapour pressure and radiation fixed.
UTCI_TABLE = {0.5: (0.68, 0.71, 0.75), 1.0: (0.71, 0.75, 0.79), 1.5: (0.74, 0.78, 0.82), 2.0: (0.77, 0.81, 0.86),
              3.0: (0.83, 0.87, 0.94), 4.0: (0.88, 0.93, 1.01), 5.0: (0.94, 0.99, 1.08), 6.0: (0.99, 1.05, 1.15),
              8.0: (1.08, 1.16, 1.27)}


def utci_slope(wind10):
    """(best, low, high) K of UTCI per K of air. `wind10` = the 10 m wind the UTCI map was made with, scalar or array."""
    v = np.asarray(wind10, float)
    if np.nanmin(v) < 0 or np.nanmax(v) > 8:
        raise ValueError("slope table covers 10 m winds from 0 to 8 m/s")
    x = np.array(list(UTCI_TABLE))
    low, best, high = (np.interp(v, x, [t[n] for t in UTCI_TABLE.values()]) for n in range(3))      # below 0.5: as 0.5
    return best, low, high


def utci_shift(t_excess, wind10):
    """(best, low, high) change of UTCI in K for an air temperature excess in K, radiation and vapour fixed.
    5 m/s (hot-windy) 0.99 (0.94 to 1.08) per K, 2 m/s (hot-calm) 0.81 (0.77 to 0.86).
    The SDK's own +1 K run gives 1.20, because its surfaces warm as well: an upper limit, not the slope for T'."""
    t = np.asarray(t_excess, float)
    return tuple(k * t for k in utci_slope(wind10))


def wind_stamp(case, direction):
    """Name and SHA-256 of the wind file, stored with the inputs so that a stale file can be recognised."""
    import hashlib
    f = next(p for p in (RESULTS / case / "wind").glob("field3d_*.bin.gz")
             if ".lo." not in p.name and int(p.name.split("_")[1].split(".")[0]) == direction)
    return {"file": f"{case}/wind/{f.name}", "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}


def main(cases):
    for case in cases:
        source = SOURCE_CASE.get(case, case)
        for f in sorted((RESULTS / source / "wind").glob("field3d_*.bin.gz")):
            if ".lo." in f.name:
                continue
            d = int(f.name.split("_")[1].split(".")[0])
            variants = [("mid", c) for c in COOL_CUT] if case == "cool" else [(v, "mid") for v in H_MODELS]
            for level, cut in variants:
                inp, rep = build(case, direction=d, level=level, cut=cut)
                rep["wind"] = wind_stamp(source, d)
                print(json.dumps(rep))
                if level == "mid":
                    end = "" if cut == "mid" else f"__cut{cut}"
                    np.savez_compressed(ensure(RESULTS / case / "sdk" / f"inputs_{rep['hour']}_{d}{end}.npz"), grid=inp.q_ground,
                                        q_roof=inp.q_roof, **{f"q_{k}": v for k, v in inp.q_wall.items()},
                                        meta=json.dumps({"unit": "W/m2", "provenance": inp.provenance, "report": rep}))


if __name__ == "__main__":
    main(sys.argv[1:])
