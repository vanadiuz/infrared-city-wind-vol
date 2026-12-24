"""L6: what the heat field means for people. Floors at the facades, courtyard air exchange, heat flux through roof level.

Rules kept here: the outermost row and column (255 to 260 m) lie outside the site and never enter an average;
stalls and sheds below 10 m have no facades; courtyard and zone columns always come from the BASE geometry, so
every design is averaged over the same places; two 3 m floors can share one 5 m cell and then carry the same value.
"""
from __future__ import annotations
import json
from types import SimpleNamespace
import numpy as np
from . import paths
from .closure import diffusivity
from .project import from_wind
from .transport import WALLS, Transport, richardson, wall_mask
from .types import RHO_CP, SIZE_M, WindField

FLOOR_M = 3.0
MIN_WALL = 10.0          # m, lower solids (market stalls, sheds) are not counted as facades
MIN_FACES = 8            # fewer wall faces than this: the mean is reported as missing
CANOPY_TOP = 20.0        # m, facades below this height enter the facade means
YARD_TOP = 15.0          # m, lid of the courtyard volume. Lowest wall around C2 is 16.7 m, so it is closed sideways in `base`
MIN_YARD = 6             # columns (150 m2). A smaller air pocket closed in on the grid is a light well and left out of every mean
VARIANTS = ("base", "gap", "tower", "cool")
KW = RHO_CP / 1e3


# ---------- reading ----------
def on_disk(folder, pattern, direction):
    """Path for a direction: the 3D API writes 050, the SDK and solver files 50."""
    ps = [folder / pattern.format(d) for d in (str(direction), f"{int(direction):03d}")]
    return next((p for p in ps if p.exists()), ps[0])


def heat_path(case, direction, tag=""):
    return on_disk(paths.RESULTS / case / "heat", "T_{}" + (f"__{tag}" if tag else "") + ".npz", direction)


def load_heat(case, direction, tag=""):
    """T_<dir>.npz -> namespace with T (K above inflow air), u, v, w (m/s, before projection), z, cell, meta."""
    with np.load(heat_path(case, direction, tag)) as d:
        h = SimpleNamespace(T=d["T"].astype(float), u=d["u"].astype(float), v=d["v"].astype(float), w=d["w"].astype(float),
                            z=d["z"].astype(float), cell=float(d["cell"]), meta=json.loads(str(d["meta"])))
    h.case, h.direction, h.tag = case, int(direction), tag
    h.air = np.isfinite(h.T) & np.isfinite(h.u)
    h.wells = light_wells(h.air)
    h.use = h.air & ~h.wells
    if not np.isclose(h.z[0], h.cell / 2):
        raise ValueError(f"{case} {direction}: first level at {h.z[0]} m, expected half a cell")
    return h


def light_wells(air):
    """Air cells that are closed in on their level by fewer than MIN_YARD columns. One or two 5 m cells cannot hold a flow,
    so the heat that lands there gives a false hot spot. Pockets that touch the edge of the field are kept."""
    from scipy import ndimage
    out = np.zeros_like(air)
    for k, a in enumerate(air):
        lab, n = ndimage.label(a)
        if n < 2:
            continue
        size = np.bincount(lab.ravel(), minlength=n + 1)
        edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        small = (size < MIN_YARD) & ~np.isin(np.arange(n + 1), edge)
        small[0] = False
        out[k] = small[lab]
    return out


def available(case):
    """[(direction, tag)] on disk."""
    out = []
    for p in sorted((paths.RESULTS / case / "heat").glob("T_*.npz")):
        d, _, tag = p.stem[2:].partition("__")
        if d.isdigit():
            out.append((int(d), tag))
    return out


def provenance_T(h):
    p = h.meta.get("provenance", {})
    return p.get("T", "mocked") if isinstance(p, dict) else str(p)


def geometry_case(case):
    """Case whose geometry defines the places. All designs of the real site use `base`."""
    return "base" if case in VARIANTS or case.startswith("base-") or case.startswith("base") else case


# ---------- places ----------
def site_mask(shape, cell):
    """Columns [y, x] whose whole cell lies inside the 256 m site."""
    ny, nx = shape[-2:]
    y, x = (np.arange(ny) + 1) * cell <= SIZE_M, (np.arange(nx) + 1) * cell <= SIZE_M
    return y[:, None] & x[None]


def columns(poly, shape, cell):
    """Columns [y, x] whose centre lies in the polygon."""
    import shapely
    ny, nx = shape[-2:]
    X, Y = np.meshgrid((np.arange(nx) + .5) * cell, (np.arange(ny) + .5) * cell)
    return shapely.contains_xy(poly, X, Y)


def enclosed_polygon(buildings, min_area=150.0, min_height=6.0):
    """Union of all open spaces closed in by buildings, grown by half a cell to catch staircase cells. None if there are none."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from .site import footprint
    solid = [footprint(m) for m in buildings.values() if max(m["coordinates"][2::3]) >= min_height]
    u = unary_union(solid).buffer(0.5, join_style=2).buffer(-0.5, join_style=2)      # party-wall slits up to 1 m are closed
    holes = [Polygon(r) for p in getattr(u, "geoms", [u]) for r in getattr(p, "interiors", [])]
    holes = [h for h in holes if h.area >= min_area]
    return unary_union(holes).buffer(2.5) if holes else None


def places(case, shape, cell):
    """Boolean columns [y, x]: `yard` (all enclosed spaces) and the named zones. For the two-box case the zone is the lee of the slab."""
    from .site import load_case
    geo = geometry_case(case)
    buildings, _ = load_case(geo)
    inside = site_mask(shape, cell)
    poly = enclosed_polygon(buildings)
    out = {"inside": inside, "yard": columns(poly, shape, cell) & inside if poly is not None else np.zeros(inside.shape, bool)}
    zf = paths.SITE / "zones.json"
    if geo == "base" and zf.exists():
        from shapely.geometry import Polygon
        zones = json.loads(zf.read_text())
        out["pocket"] = columns(Polygon(zones["courtyard_C2"]["ring"]), shape, cell) & inside
        out["square"] = columns(Polygon(zones["square"]["ring"]), shape, cell) & inside
        out["pocket_name"], out["square_name"] = "courtyard C2", "square"
    elif geo == "twobox":
        lee = np.zeros(inside.shape, bool); lee[15:35, 37:45] = True
        out.update(pocket=lee, square=inside.copy(), pocket_name="lee of the slab (no courtyard in this case)", square_name="whole site")
    else:
        out.update(pocket=None, square=inside.copy(), pocket_name="none", square_name="whole site")
    return out


# ---------- facades and floors ----------
def facade_faces_of(h):
    return facade_faces(h.air, h.cell) * h.use


def facade_faces(air, cell):
    """Number of wall faces per air cell [z, y, x], walls of solids of at least MIN_WALL only. A corner cell has two."""
    solid = ~air
    tall = (solid.cumprod(0).sum(0) * cell) >= MIN_WALL        # height of the solid that stands on the ground
    n = np.zeros(air.shape)
    for key, (axis, step) in WALLS.items():
        near = np.roll(tall, -step, axis=axis - 1)             # is the column behind this face a real building?
        n += wall_mask(air, key) & near[None]
    return n


def wmean(q, weight):
    w = np.where(np.isfinite(q), weight, 0.0)
    return float((np.nan_to_num(q) * w).sum() / w.sum()) if w.sum() > 0 else float("nan")


def level_profile(h, faces, cols):
    """Per level: wall faces, area-weighted mean and p90 of T', mean wind speed, in the cells at the facades."""
    speed = np.sqrt(h.u ** 2 + h.v ** 2 + h.w ** 2)
    rows = []
    for k in range(len(h.z)):
        f = faces[k] * cols
        n = int(f.sum())
        ok = n >= MIN_FACES
        rows.append(dict(level=k, cells=n, T_mean=wmean(h.T[k], f) if ok else None,
                         T_p90=float(np.percentile(np.repeat(h.T[k][f > 0], f[f > 0].astype(int)), 90)) if ok else None,
                         wind=wmean(speed[k], f) if ok else None))
    return rows


def floor_rows(levels, cell):
    """3 m floors on 5 m levels, no interpolation: a floor takes the value of the cell that holds its middle."""
    out = []
    for n in range(int(len(levels) * cell // FLOOR_M)):
        zf = (n + 0.5) * FLOOR_M
        r = levels[int(zf // cell)]
        if r["T_mean"] is None:
            break
        out.append(dict(floor=n + 1, z_m=zf, **r))
    return out


def floors_doc(h, pl):
    """Content of floors.json. `floors` = all facades; `street` and `courtyard` separate; `pocket` = facades of the studied courtyard."""
    faces = facade_faces_of(h)
    sides = {"floors": pl["inside"], "street": pl["inside"] & ~pl["yard"], "courtyard": pl["yard"]}
    if pl["pocket"] is not None:
        sides["pocket"] = pl["pocket"]
    doc = {k: floor_rows(level_profile(h, faces, c), h.cell) for k, c in sides.items()}
    return dict(case=h.case, direction=h.direction, unit="K above the inflow air", wind_unit="m/s", floor_height_m=FLOOR_M, cell_m=h.cell,
                method="L6: mean over the 5 m air cells that touch a facade, weighted by wall area; buildings below 10 m and light wells below 150 m2 left out",
                level_note="Level 0 is the mean of the air from 0 to 5 m, not a value at head height.", note="Floors with the same `level` share one 5 m cell and are not independent values.", pocket_name=pl["pocket_name"],
                provenance=dict(T=provenance_T(h), wind=h.meta.get("provenance", {}).get("wind", "real")), **doc)


def write_floors(case, direction):
    h = load_heat(case, direction)
    doc = floors_doc(h, places(case, h.T.shape, h.cell))
    path = paths.ensure(paths.RESULTS / "web" / case / str(direction) / "floors.json")
    path.write_text(json.dumps(doc))
    return path, doc


# ---------- balances ----------
class Balance:
    """The solver's own face fluxes, rebuilt from the saved wind, T' and K, so that every balance closes."""

    def __init__(self, h):
        self.h = h
        wind = WindField(h.u, h.v, h.w, h.cell, h.z, h.direction, h.meta.get("u_ref", 5.0), "real: saved")
        F, fl, self.info = from_wind(wind)
        if not (fl == h.air).all():
            raise ValueError("air mask of T' and of the saved wind differ")
        K = h.meta.get("K", 2.0)
        self.K = diffusivity(wind, "constant", K=float(K))[0] if isinstance(K, (int, float)) else diffusivity(wind, K)[0]
        self.F, self.fl = F, fl
        self.tr = tr = Transport(F, fl, h.cell, self.K, h.meta.get("scheme", "vanleer"))
        t = np.nan_to_num(h.T).ravel()
        tr.psi = np.zeros(len(tr.p)) if tr.scheme == "upwind" else tr.limiter(t)
        pos = tr.un >= 0
        U, D = np.where(pos, tr.p, tr.q), np.where(pos, tr.q, tr.p)
        self.t, self.Tf = t, t[U] + 0.5 * tr.psi * (t[D] - t[U])
        self.adv, self.dif = tr.un * self.Tf, tr.d * (t[tr.p] - t[tr.q])        # m3 K / s, p -> q
        self.k = tr.p // (fl.shape[1] * fl.shape[2])
        self.up = tr.q - tr.p == fl.shape[1] * fl.shape[2]                        # horizontal faces

    def source(self):
        """Heating per cell in m3 K / s, recovered from the balance of every cell."""
        self.tr.A = self.tr.matrix(self.tr.psi)
        return ((self.tr.A @ self.t - self.tr.rhs_b) * self.fl.ravel()).reshape(self.fl.shape)

    def through(self, plane, cols):
        """Upward heat flux in kW through the horizontal plane z = plane, over the given columns."""
        k = int(round(plane / self.h.cell)) - 1
        nxy = cols.size
        m = self.up & (self.k == k) & cols.ravel()[self.tr.p % nxy]
        a = m.sum() * self.h.cell ** 2
        mean = float(self.adv[m].sum()) * KW
        dif = float(self.dif[m].sum()) * KW
        w = self.tr.un[m]
        return dict(plane_m=(k + 1) * self.h.cell, area_m2=float(a), mean_kW=mean, diffusive_kW=dif, total_kW=mean + dif,
                    net_flow_m3s=float(w.sum()), exchange_m3s=float(np.abs(w).sum() / 2))

    def volume(self, cv):
        """Air and heat balance of a set of cells. `heat_out_kW` equals the heat released inside."""
        tr, i = self.tr, cv.ravel()
        s = i[tr.p].astype(float) - i[tr.q]                                     # +1 out through p, -1 out through q
        flow = s * tr.un
        b = i[tr.b]
        V = float(cv.sum()) * self.h.cell ** 3
        qin = float(-np.minimum(flow, 0).sum() - np.minimum(tr.ub[b], 0).sum())
        out = float((s * (self.adv + self.dif)).sum() + (np.maximum(tr.ub, 0) * self.t[tr.b])[b].sum()) * KW
        return dict(volume_m3=V, T_mean=float(self.t[i].mean()), air_in_m3s=qin, ach=3600 * qin / V, net_flow_m3s=float(flow.sum() + tr.ub[b].sum()),
                    heat_out_kW=out, heat_in_kW=float(self.source()[cv].sum()) * KW)

    def purge(self, cv):
        """Fresh-air changes per hour: volume flow that would remove a tracer released evenly in cv. Counts returning air as not fresh."""
        c = Transport(self.F, self.fl, self.h.cell, self.K, self.tr.scheme).solve(np.where(cv, self.h.cell ** 3, 0.0), tol=1e-4)
        return 3600.0 / float(c[cv].mean())


def main_hour():
    p = paths.WEATHER / "choice.json"
    return json.loads(p.read_text())["main_hour"] if p.exists() else None


def utci_slope(hour=None):
    """(best, low, high, text): K of UTCI per K of air at the wind the SDK UTCI map was made with. No fallback without weather."""
    hour = hour or main_hour()
    if hour is None:
        return None
    from . import walls
    wind = float(json.loads((paths.WEATHER / "choice.json").read_text())["hours"][hour]["wind"])
    b, lo, hi = (float(v) for v in walls.utci_slope(wind))
    return b, lo, hi, f"{b:.2f} K UTCI per K of air at {wind:g} m/s ({lo:.2f} to {hi:.2f}), UTCI polynomial, radiation and vapour fixed (walls.utci_slope)"


def to_metres(q, n=int(SIZE_M)):
    """5 m columns [y, x] -> 1 m grid of the SDK maps: each metre takes the value of its cell, nothing is smoothed."""
    c = 5
    return np.repeat(np.repeat(q, c, 0), c, 1)[:n, :n]


POCKET_TOP = 20.0         # m, height H of a sheltered pocket in the Richardson number


def region_richardson(h, cols, top=POCKET_TOP):
    """Ri with the mean T' and the rms 3D wind of the air below `top` in the given columns."""
    m = h.use & (h.z < top)[:, None, None] & cols
    dT, U = float(h.T[m].mean()), float(np.sqrt((h.u ** 2 + h.v ** 2 + h.w ** 2)[m].mean()))
    return dict(Ri=float(richardson(dT, U, top)), dT_K=dT, H_m=top, U_ms=U)


def warmest_pocket(h, pl, flush=False):
    """Richardson number (formula of transport.py) of the warmest sheltered pocket: each closed courtyard and the named pocket
    are candidates, z < POCKET_TOP. The canopy mean hides where passive heat fails (contract, decision 13)."""
    from scipy import ndimage
    lab, n = ndimage.label(pl["yard"])
    cand = [("closed courtyard", lab == i + 1) for i in range(n) if (lab == i + 1).sum() >= 6]
    if pl["pocket"] is not None:
        cand.append((pl["pocket_name"], pl["pocket"]))
    s2, low = h.u ** 2 + h.v ** 2 + h.w ** 2, (h.z < POCKET_TOP)[:, None, None]
    best = None
    for name, c in cand:
        m = h.use & low & c
        if not m.any():
            continue
        dT, U = float(h.T[m].mean()), float(np.sqrt(s2[m].mean()))
        if best is None or dT > best["dT_K"]:
            j, i = np.nonzero(c)
            best = dict(cells=m, Ri=float(richardson(dT, U, POCKET_TOP)), dT_K=dT, H_m=POCKET_TOP, U_ms=U, where=name,
                        centre_m=[float((i.mean() + .5) * h.cell), float((j.mean() + .5) * h.cell)], columns=int(c.sum()))
    if best:
        m = best.pop("cells")
        best["flush_time_s"] = 3600 / Balance(h).volume(m)["ach"] if flush else None
    return best


# ---------- the list of measures ----------
def flows_of(bal, h, pl, roof_plane, purge):
    out = dict(site=bal.through(roof_plane, pl["inside"]))
    if pl["pocket"] is not None:
        cv = h.use & (h.z < YARD_TOP)[:, None, None] & pl["pocket"]
        out.update(ach=bal.volume(cv)["ach"], pocket=bal.through(YARD_TOP, pl["pocket"]))
        if purge:
            out["fresh"] = bal.purge(cv)
    return out


_FLOWS = {}


def balances(h, pl, roof_plane, purge=True):
    """Balances of one file, computed once: they do not depend on the design it is compared with."""
    key = (str(heat_path(h.case, h.direction, h.tag)), roof_plane, purge, float(np.nansum(h.T)))
    if key not in _FLOWS:
        _FLOWS[key] = flows_of(Balance(h), h, pl, roof_plane, purge)
    return _FLOWS[key]


def measures(h, pl, roof_plane=20.0, common=None, common_walls=None, bal=None, purge=True):
    """{metric: (value, unit, provenance, scales with the heat flux?)}. `common` = cells that are air in every compared design."""
    air = h.use if common is None else h.use & common
    T = np.where(air, h.T, np.nan)
    speed = np.where(air, np.sqrt(h.u ** 2 + h.v ** 2 + h.w ** 2), np.nan)
    low, yard = (h.z < CANOPY_TOP)[:, None, None], (h.z < YARD_TOP)[:, None, None]
    faces = facade_faces_of(h) * air
    if common_walls is not None:           # a facade cell counts only if it is one in every compared design
        faces = faces * common_walls
    pt, pw = provenance_T(h), h.meta.get("provenance", {}).get("wind", "real")
    out = {}

    def put(name, v, unit, prov, heat):
        out[name] = (float(v), unit, prov, heat)

    put("dT_facade_street", wmean(T, faces * low * (pl["inside"] & ~pl["yard"])), "K", pt, True)
    put("dT_facade_courtyards", wmean(T, faces * low * pl["yard"]), "K", pt, True)
    put("dT_square_2m5", wmean(T[0], pl["square"]), "K", pt, True)
    slope = utci_slope()
    if slope:
        put("utci_shift_square", slope[0] * out["dT_square_2m5"][0], "K UTCI", pt, True)
    put("wind_square_2m5", wmean(speed[0], pl["square"]), "m/s", pw, False)
    flows = balances(h, pl, roof_plane, purge) if bal is None else flows_of(bal, h, pl, roof_plane, purge)
    for part in ("total", "mean", "diffusive"):
        put(f"roof_flux_site_{part}", flows["site"][f"{part}_kW"], "kW", pt, True)
    if pl["pocket"] is not None:
        P = pl["pocket"]
        put("dT_facade_pocket", wmean(T, faces * yard * P), "K", pt, True)
        put("dT_air_pocket", wmean(T, yard * P), "K", pt, True)
        put("wind_pocket", wmean(speed, yard * P), "m/s", pw, False)
        put("ach_pocket", flows["ach"], "1/h", pw, False)
        if "fresh" in flows:
            put("ach_fresh_pocket", flows["fresh"], "1/h", "mocked", False)
        for part in ("total", "mean", "diffusive"):
            put(f"roof_flux_pocket_{part}", flows["pocket"][f"{part}_kW"], "kW", pt, True)
        rp = region_richardson(h, pl["pocket"])
        put("richardson_pocket", rp["Ri"], "-", pt, True)
    if pl["pocket"] is not None:
        put("flush_time_pocket", 3600 / flows["ach"], "s", pw, False)
    ri = warmest_pocket(h, pl)
    if ri:
        put("richardson_warmest_pocket", ri["Ri"], "-", pt, True)
    if "richardson" in h.meta:
        put("richardson", h.meta["richardson"], "-", pt, True)
    if "budget" in h.meta:
        put("budget", h.meta["budget"], "-", pt, False)
    return out
