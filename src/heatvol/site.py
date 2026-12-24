"""L1: fetch the site, clean the meshes, check them, write data/site/base.json.

Tile frame: origin = south-west corner of the 256 m square, x east, y north, z up, metres.
A building is {"coordinates": [x, y, z, ...], "indices": [a, b, c, ...]}, one closed mesh.
"""
import json
from collections import Counter

import numpy as np
import shapely
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .paths import SITE, ensure

SIZE = 256.0
CENTRE = (48.22322, 16.38653)   # lat, lon: middle of Volkertplatz in OpenStreetMap (way 38148290)
CONTEXT = 384.0                 # the 3D API refuses |x| or |y| beyond 384 m from the site centre
WELD = 0.001                    # m, vertices closer than this are one vertex
EDGE_MARGIN = 1.0               # stay 1 m inside that limit
GRID = 0.01                     # m, node grid of rebuilt meshes
PINCH = 0.10                    # m


# ---------- frame ----------
def site_polygon(centre=CENTRE, size=SIZE, trim=0.01):
    """GeoJSON square, south-west corner at centre - size/2. The side is 1 cm short on purpose: a side of
    exactly 256 m makes the SDK plan two wind tiles instead of one (20 tokens instead of 10, checked)."""
    from infrared_sdk import local_to_lon_lat, lon_lat_to_local
    lat, lon = centre
    h = size / 2
    sw = local_to_lon_lat((lon, lat), -h, -h)
    e = size - trim
    ring = [list(local_to_lon_lat(sw, x, y)) for x, y in ((0, 0), (e, 0), (e, e), (0, e), (0, 0))]
    got = lon_lat_to_local(sw, *ring[2])
    if max(abs(got[0] - size), abs(got[1] - size)) > 2 * trim:
        raise ValueError(f"site is {got} m, expected {size}")
    return {"type": "Polygon", "coordinates": [ring]}


def frame_corner(centre=CENTRE, size=SIZE):
    """[lon, lat] of the tile origin."""
    from infrared_sdk import local_to_lon_lat
    return [float(v) for v in local_to_lon_lat((centre[1], centre[0]), -size / 2, -size / 2)[:2]]


# ---------- mesh checks ----------
def weld(mesh, tol=WELD):
    """(points, triangles) after joining vertices that round to the same millimetre."""
    c = np.asarray(mesh["coordinates"], float).reshape(-1, 3)
    t = np.asarray(mesh["indices"], int).reshape(-1, 3)
    key, inverse = np.unique(np.round(c / tol).astype(np.int64), axis=0, return_inverse=True)
    return key * tol, inverse.ravel()[t]


def mesh_report(mesh):
    """Topology and volume of one mesh, judged after welding at 1 mm. closed = every edge belongs to exactly two
    triangles, which run along it in opposite directions, no triangle has collapsed, and the volume is positive."""
    p, t = weld(mesh)
    directed = Counter()
    for a, b, d in t.tolist():
        directed.update(((a, b), (b, d), (d, a)))
    und = Counter()
    for (a, b), n in directed.items():
        und[(min(a, b), max(a, b))] += n
    q = p[t]
    volume = float(np.einsum("ij,ij->i", q[:, 0], np.cross(q[:, 1], q[:, 2])).sum() / 6)
    crowded = [e for e, n in und.items() if n > 2]
    boundary = sum(1 for n in und.values() if n == 1)
    unpaired = sum(1 for (a, b), n in directed.items() if directed.get((b, a), 0) != n)
    collapsed = int(((t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2]) | (t[:, 0] == t[:, 2])).sum())
    return {"boundary_edges": boundary, "crowded_edges": len(crowded), "unpaired_edges": unpaired,
            "collapsed": collapsed, "crowded_at": [p[list(e)].tolist() for e in crowded], "volume": volume,
            "zmin": float(p[:, 2].min()), "zmax": float(p[:, 2].max()), "triangles": len(t),
            "closed": not (boundary or crowded or unpaired or collapsed) and volume > 0}


def roof_faces(mesh):
    """[(triangle polygon, z)] for the upward faces. Expects horizontal roofs (LoD1), which this source has."""
    c = np.asarray(mesh["coordinates"], float).reshape(-1, 3)
    t = np.asarray(mesh["indices"], int).reshape(-1, 3)
    p = c[t]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    length = np.linalg.norm(n, axis=1)
    up = (length > 1e-9) & (n[:, 2] > 0.5 * length)
    return [(Polygon(q[:, :2]), float(q[:, 2].mean())) for q in p[up] if q[:, 2].mean() > 0.5]   # not flat remnants


def clean_polygon(g, tol=0.02):
    """Valid polygons only, small slits closed, slivers dropped."""
    g = g.buffer(tol, join_style=2).buffer(-tol, join_style=2)
    g = shapely.simplify(g, tol)
    parts = getattr(g, "geoms", [g])
    return [shapely.set_precision(p, 0.001) for p in parts if p.geom_type == "Polygon" and p.area > 0.5]


def prism(poly, z0, z1):
    """Closed outward prism of a polygon, holes allowed."""
    poly = shapely.geometry.polygon.orient(poly)
    rings = [list(poly.exterior.coords)[:-1]] + [list(r.coords)[:-1] for r in poly.interiors]
    pts = [p[:2] for r in rings for p in r]
    slot = {p: i for i, p in enumerate(pts)}
    if len(slot) != len(pts):
        raise ValueError("a polygon ring touches itself")
    n = len(pts)
    idx = []
    for tri in shapely.constrained_delaunay_triangles(poly).geoms:
        a, b, d = (slot[p[:2]] for p in list(shapely.geometry.polygon.orient(tri).exterior.coords)[:3])
        idx += [a, d, b, n + a, n + b, n + d]
    at = 0
    for r in rings:                      # exterior is counter-clockwise, holes clockwise: walls face out in both
        m = len(r)
        for i in range(m):
            a, b = at + i, at + (i + 1) % m
            idx += [a, b, n + b, a, n + b, n + a]
        at += m
    coords = [v for z in (z0, z1) for x, y in pts for v in (x, y, z)]
    return {"coordinates": [float(v) for v in coords], "indices": idx}


def join(meshes):
    coords, idx = [], []
    for m in meshes:
        k = len(coords) // 3
        coords += m["coordinates"]
        idx += [i + k for i in m["indices"]]
    return {"coordinates": coords, "indices": idx}


def stepped_solid(areas):
    """One surface for a solid with horizontal roofs. areas = [(z, footprint of everything at least z high)], z rising.

    The plan is cut into faces of one height each. All faces share their nodes, and every wall is cut at every roof
    level, so no corner lies in the middle of a neighbour's edge."""
    levels = [0.0] + [z for z, _ in areas]
    lines = shapely.union_all([g.boundary for _, g in areas], grid_size=GRID)
    faces = []
    for f in shapely.polygonize(shapely.get_parts(lines)).geoms:
        at = f.representative_point()
        k = sum(g.contains(at) for _, g in areas)
        if k:
            faces.append((shapely.geometry.polygon.orient(f), k))
    slot, idx, sides = {}, [], {}

    def node(p, k):
        return slot.setdefault((round(p[0], 3), round(p[1], 3), k), len(slot))

    for f, k in faces:
        for tri in shapely.constrained_delaunay_triangles(f).geoms:
            a, b, d = list(shapely.geometry.polygon.orient(tri).exterior.coords)[:3]
            idx += [node(a, k), node(b, k), node(d, k), node(a, 0), node(d, 0), node(b, 0)]
        for r in (f.exterior, *f.interiors):
            c = [(round(p[0], 3), round(p[1], 3)) for p in r.coords]
            for a, b in zip(c, c[1:]):
                sides[a, b] = k                       # the face lies to the left of a -> b
    for (a, b), k in sides.items():
        for i in range(sides.get((b, a), 0), k):      # wall above the lower neighbour, facing right
            lo_a, lo_b, hi_a, hi_b = node(a, i), node(b, i), node(a, i + 1), node(b, i + 1)
            idx += [lo_a, lo_b, hi_b, lo_a, hi_b, hi_a]
    return {"coordinates": [float(v) for x, y, k in slot for v in (x, y, levels[k])], "indices": idx}


def rebuild(mesh, clip=None):
    """Closed solid from the roof levels. Used when a mesh is not closed or crosses the context limit.

    Where a building touches itself at one corner, four walls share one vertical edge. A filled square of
    2 x PINCH m at that corner turns the contact into a real joint."""
    faces = roof_faces(mesh)
    areas, below = [], None
    for z in sorted({round(z, 2) for _, z in faces}):
        area = unary_union([p.buffer(0) for p, q in faces if q >= z - 0.005])
        if clip is not None:
            area = area.intersection(clip)
        area = unary_union(clean_polygon(area))
        if below is not None:                         # steps thinner than 10 cm are survey noise
            step = below.difference(area).buffer(-0.05, join_style=2).buffer(0.05, join_style=2)
            area = below.difference(step)
        area = unary_union([p for p in getattr(area, "geoms", [area]) if p.geom_type == "Polygon" and p.area > 0.5])
        if area.is_empty:
            break
        areas.append((z, area))
        below = area
    if not areas:
        return None
    for _ in range(6):
        out = stepped_solid(areas)
        r = mesh_report(out)
        if not r["crowded_edges"]:
            break
        for a, b in r["crowded_at"]:
            fill, top = box(a[0] - PINCH, a[1] - PINCH, a[0] + PINCH, a[1] + PINCH), max(a[2], b[2])
            areas = [(z, unary_union([g, fill]) if z <= top + 0.005 else g) for z, g in areas]
    return out


def clean(mesh):
    """(mesh, method). Tries the SDK cleaner at three roundings, then rebuilds."""
    from infrared_sdk.geometry import clean_mesh
    raw = np.asarray(mesh["coordinates"], float)
    for digits in (4, 3, 2):
        r = clean_mesh(np.round(raw, digits), mesh["indices"])
        out = {"coordinates": r.coordinates.tolist(), "indices": r.indices.astype(int).tolist()}
        if mesh_report(out)["closed"]:
            return out, f"clean_mesh@{digits}"
    out = rebuild(mesh)
    if out is None or not mesh_report(out)["closed"]:
        raise ValueError("mesh cannot be closed")
    return out, "rebuilt"


# ---------- footprints, rasters ----------
def footprint(mesh):
    return unary_union([p.buffer(0) for p, _ in roof_faces(mesh)])


def height_raster(buildings, cell=1.0, size=SIZE, samples=1):
    """(height [y, x], index of the building or -1). A cell belongs to what covers its centre."""
    n = int(np.ceil(size / cell))
    xy = (np.arange(n) + 0.5) * cell
    X, Y = np.meshgrid(xy, xy)
    H, who = np.zeros((n, n)), np.full((n, n), -1)
    window = box(0, 0, n * cell, n * cell)
    for b, mesh in enumerate(buildings.values()):
        for level in sorted({z for _, z in roof_faces(mesh)}):
            g = unary_union([p.buffer(0) for p, z in roof_faces(mesh) if z == level])
            if not g.intersects(window):
                continue
            shapely.prepare(g)
            hit = shapely.contains_xy(g, X, Y) & (H < level)
            H[hit], who[hit] = level, b
    return H, who


def courtyards(buildings, min_area=150.0, min_height=6.0, size=SIZE):
    """Enclosed open spaces fully inside the site, largest first. Party-wall slits up to 1 m are closed."""
    solid = [footprint(m) for m in buildings.values() if max(m["coordinates"][2::3]) >= min_height]
    u = unary_union(solid).buffer(0.5, join_style=2).buffer(-0.5, join_style=2)
    holes = [Polygon(r) for p in getattr(u, "geoms", [u]) for r in p.interiors]
    window = box(0, 0, size, size)
    return sorted((h for h in holes if h.area >= min_area and window.contains(h)), key=lambda h: -h.area)


# ---------- fetch and select ----------
def fetch(centre=CENTRE, size=SIZE, client=None):
    from infrared_sdk import InfraredClient
    client = client or InfraredClient()
    poly = site_polygon(centre, size)
    area = client.buildings.get_area(poly)
    if area.failed_tiles:
        raise RuntimeError(f"building tiles missing: {area.failed_tiles}")
    return poly, area


def select(raw, size=SIZE):
    """Clean every building and cut the ones that cross the 384 m context limit."""
    half = size / 2
    lim = CONTEXT - EDGE_MARGIN
    window = box(half - lim, half - lim, half + lim, half + lim)
    out, log = {}, {"dropped_outside": 0, "clipped": 0, "methods": Counter(), "repaired_ids": []}
    for key, mesh in raw.items():
        xy = np.asarray(mesh["coordinates"], float).reshape(-1, 3)[:, :2]
        if np.abs(xy - half).max() <= lim:
            m, how = clean(mesh)
        else:
            m, how = rebuild(mesh, window), "clipped"
            if m is not None and not mesh_report(m)["closed"]:
                raise ValueError(f"{key}: the cut mesh is not closed")
            if m is None:
                log["dropped_outside"] += 1
                continue
            log["clipped"] += 1
        log["methods"][how] += 1
        if how == "rebuilt":
            log["repaired_ids"].append(key)
        out[key] = m
    log["methods"] = dict(log["methods"])
    return out, log


def save_case(case, buildings, meta):
    reports = {k: mesh_report(m) for k, m in buildings.items()}
    bad = [k for k, r in reports.items() if not r["closed"] or r["zmin"] < -0.01 or r["zmax"] >= 100]
    if bad:
        raise ValueError(f"{case}: open, sunken or taller than 100 m: {bad}")
    if meta.get("provenance") not in ("real", "model", "mocked"):
        raise ValueError("provenance must be real, model or mocked")
    sw = frame_corner()
    doc = {"meta": {"case": case, "size_m": int(SIZE), "sw_lonlat": sw, "centre_lonlat": [CENTRE[1], CENTRE[0]],
                    "frame": "tile: SW corner, x east, y north, z up, m",
                    "buildings": len(buildings), "triangles": sum(r["triangles"] for r in reports.values()),
                    "max_height_m": max((r["zmax"] for r in reports.values()), default=0.0), **meta},
           "buildings": {k: {"coordinates": m["coordinates"], "indices": m["indices"],
                             "height_m": round(reports[k]["zmax"], 3)} for k, m in buildings.items()}}
    path = ensure(SITE / f"{case}.json")
    path.write_text(json.dumps(doc))
    return path


def load_case(case):
    doc = json.loads((SITE / f"{case}.json").read_text())
    return doc["buildings"], doc["meta"]


def build_base():
    poly, area = fetch()
    raw = {k: {"coordinates": list(m.coordinates), "indices": list(m.indices)} for k, m in area.buildings.items()}
    b, log = select(raw)
    meta = {"polygon": poly, "overture_release": area.overture_release,
            "source": "Infrared SDK buildings.get_area (Overture)", "cleaning": log, "provenance": "real",
            "note": "As built, Volkertplatz, 1020 Vienna. Flat roofs and flat ground; passages into courtyards are "
                    "missing in the source. Buildings outside the square are context, cut 383 m from the centre.",
            "sdk_warnings": [str(w)[:200] for w in area.warnings]}
    return save_case("base", b, meta), log


if __name__ == "__main__":
    print(build_base())
    b, meta = load_case("base")
    H, _ = height_raster(b)
    print("built share", (H >= 6).mean().round(3), "max height", meta["max_height_m"], "triangles", meta["triangles"])
    print("courtyards m2", [round(c.area) for c in courtyards(b)])
