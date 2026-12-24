"""L2: the 3D run plan as data, and the only place that builds a 3D request."""
import json
import sys
from collections import Counter

import numpy as np

from .paths import SITE
from .types import SIZE_M as SIZE

HOT = (140, 320, 230, 50)     # two peaks of the hot-hour wind rose and the two directions across them
U_RUN = 5.0
SLICES = (5, 10, 15, 20, 30, 40, 60)
TWOBOX_SLICES = (10, 30)       # mirror and rot90 repeat the settings of the twobox run

PLAN = {
    "empty": dict(case="empty", directions=(0, 90, 180, 270), order=1, need="firm",
        question="How large is the solver's own noise with no building, and is the inflow the same from four sides?",
        expect="U/Uref 1.00 at 10 m, log profile with z0 near 0.3 m, |w| below 0.02, spread near 0.03 Uref at 2.5 m",
        rule="If the four directions differ by more than 0.05 Uref below 30 m, report a direction bias and stop "
             "before the variants. Otherwise store noise_empty = 95th percentile of the spread."),
    "mirror": dict(case="mirror", directions=(90,), order=2, need="firm", lines=True, slices=TWOBOX_SLICES,
        question="Does the solver give the mirrored field for the mirrored two-box case, wind from 90?",
        expect="Mean difference to twobox/270 near 0.04 Uref, the level already seen upstream of the boxes",
        rule="Above 0.08 Uref mean below 30 m: symmetry fails, raise the noise floor to that value."),
    "rot90": dict(case="rot90", directions=(180,), order=3, need="firm", lines=True, slices=TWOBOX_SLICES,
        question="Does the solver give the rotated field for the rotated two-box case, wind from 180?",
        expect="Same level as mirror",
        rule="Same limit as mirror. If only rot90 fails, the lattice axes matter: say so for the oblique hot winds."),
    "base": dict(case="base", directions=HOT, order=4, need="firm", gust=True, lines=True,
        question="How does the wind move through the volume of the block as built, for the four hot-hour directions?",
        expect="Mean speed in closed courtyards below 0.3 Uref, vertical speed at the windward walls of the square",
        rule="Gate G2: mask IoU above 0.80 with best shift (0, 0), inflow 0.95 to 1.05 Uref at 10 m. "
             "If either fails, do not submit gap and tower."),
    "base-mast": dict(case="base", directions=HOT, order=5, need="firm", mast=True, gust=True, lines=True,
        question="How much does the field change when a thin mast as high as the tower puts base on the tower's solver grid?",
        expect="Same grid origin and top level as tower. Mean change 0.03 to 0.06 Uref below 30 m away from the mast",
        rule="Mast = mocked. If its grid is not the tower's, stop before gap and tower. Tower is compared with base-mast. "
             "base-mast minus base is the noise floor for gap: grid shift, domain height and the mast's own small wake."),
    "gap": dict(case="gap", directions=HOT, order=6, need="firm", gust=True, lines=True,
        question="Does one missing parcel ventilate courtyard C2, and what does it do to the square?",
        expect="Courtyard speed rises clearly for winds with a component through the gap, little change for others",
        rule="A change below the base-mast floor is reported as unresolved. No rerun to make it larger."),
    "tower": dict(case="tower", directions=HOT, order=7, need="firm", gust=True, lines=True,
        question="Does a 60 m tower on the next parcel bring air down into the square and the courtyard?",
        expect="Downwash on the windward side, w below -0.2 Uref near the tower, faster corners at 1.75 m",
        rule="As gap."),
    "base-3m": dict(case="base", directions=HOT, order=8, need="firm", model="district-fast",
        question="Do the conclusions survive a coarser solver mesh, 3 m instead of 2 m cells?",
        expect="Differences of 0.05 to 0.10 Uref in the streets, larger in courtyards of 12 m width",
        rule="If courtyard means move by more than the gap effect, call the gap result mesh dependent."),
    "base-u2": dict(case="base", directions=(140, 320), order=9, need="firm", speed=2.0,
        question="Is the ratio U/Uref independent of the wind speed, so one run can serve the calm hot hour?",
        expect="Ratios equal within the base-mast floor, because the solver has no heat",
        rule="If they differ by more, load_wind must refuse speeds outside 4 to 6 m/s and L6 drops the calm hour."),
    "tower-neutral": dict(case="tower-neutral", directions=HOT, order=10, need="if gap AND tower are above the floor",
        question="With the same built volume as today, does moving mass from the gap to the tower help?",
        expect="Between gap and tower",
        rule="Run only if L6 needs it for the main finding. Needs a new case from L1."),
    "base-dir2": dict(case="base", directions=(95, 185, 275, 5), order=11, need="if the ranking changes with direction",
        question="Does the ranking of the variants hold for the four directions in between?",
        expect="Same ranking as the hot-hour directions", rule="Base only gives context. Variants need the reserve."),
    "reserve": dict(case=None, directions=(), order=12, need="one failed GPU run",
        question="Repeat of a run that failed on the GPU.", expect="-", rule="Only for event Failed in the ledger."),
}


def bad_edges(mesh):
    """Edges that are not used exactly once in each direction. The solver silently drops a mesh with a crowded edge:
    W5500821 (17.6 m high) was air in the first base, gap and tower runs, one edge had four triangles."""
    n, t = Counter(), mesh["indices"]
    for i in range(0, len(t), 3):
        n.update(((t[i], t[i + 1]), (t[i + 1], t[i + 2]), (t[i + 2], t[i])))
    return sum(1 for (a, b), v in n.items() if v != 1 or n.get((b, a), 0) != 1)


def centred(mesh, size=SIZE, shift=(0.0, 0.0)):
    """Tile frame -> request frame: the origin moves to the site centre."""
    c = list(mesh["coordinates"])
    c[0::3] = [round(x - size / 2 + shift[0], 4) for x in c[0::3]]
    c[1::3] = [round(y - size / 2 + shift[1], 4) for y in c[1::3]]
    c[2::3] = [round(z, 4) for z in c[2::3]]
    return {"coordinates": c, "indices": [int(i) for i in mesh["indices"]]}


def build_request(buildings, directions, speed=U_RUN, model="district-standard", gust=False, lines=False,
                  shift=(0.0, 0.0), centre=None, size=SIZE, slices=SLICES):
    """Local checks for everything /v1/check lets through, see the probe table in the plan."""
    if not 1 <= len(directions) <= 4 or len(set(directions)) != len(directions):
        raise ValueError("1 to 4 different directions")
    if any(int(d) != d or not 0 <= d < 360 for d in directions):
        raise ValueError("whole degrees from 0 to 359")
    if centre is None:
        raise ValueError("centre (lat, lon) is required")
    if not buildings:
        raise ValueError("the API refuses an empty geometry list, use the `empty` case")
    bad = [k for k, m in buildings.items() if bad_edges(m)]
    if bad:
        raise ValueError(f"the solver would drop these meshes, an edge is not used once in each direction: {bad}")
    geo = {k: centred(m, size, shift) for k, m in buildings.items()}
    for k, m in geo.items():
        if max(map(abs, m["coordinates"][0::3] + m["coordinates"][1::3])) > size / 2 + 256:
            raise ValueError(f"{k} is beyond the context limit")
        if max(m["coordinates"][2::3]) >= 100 or min(m["coordinates"][2::3]) < -0.01:
            raise ValueError(f"{k}: height outside 0 to 100 m")
    quantities = ["speed", "direction"] + (["gust"] if gust else [])
    return {"model": model,
            "site": {"origin": {"lat": centre[0], "lon": centre[1]}, "size_m": int(size), "geometries": geo},
            "wind": {"speed_ms": speed, "directions_deg": [int(d) for d in directions]},
            "outputs": {"ground": {"heights_m": [1.75], "quantities": quantities},
                        "slices": {"heights_m": list(slices)},
                        "volume": {"tier": "full"}, "streamlines": lines}}


def load_site(case):
    """(buildings, (lat, lon) of the centre) from the case file of L1."""
    doc = json.loads((SITE / f"{case}.json").read_text())
    lon, lat = doc["meta"]["centre_lonlat"]
    if doc["meta"]["size_m"] != SIZE:
        raise ValueError(f"{case}: site is {doc['meta']['size_m']} m")
    return doc["buildings"], (lat, lon)


def add_mast(mesh, height, side=4.0):
    """Grow a square mast out of the largest flat roof triangle that holds it. One closed mesh, the footprint stays.
    side >= 2 * sqrt(2) m always contains the centre of a 2 m solver cell, whatever the wind direction; 2 m does not."""
    from shapely import Polygon, constrained_delaunay_triangles
    from shapely.affinity import rotate
    from shapely.geometry import box
    c, t = np.array(mesh["coordinates"], float).reshape(-1, 3), np.array(mesh["indices"], int).reshape(-1, 3)
    fits = []
    for n, tri in enumerate(t):
        p = c[tri]
        if np.ptp(p[:, 2]) < 1e-6 and p[0, 2] > 0.5 and np.cross(p[1] - p[0], p[2] - p[0])[2] > 0:
            poly = Polygon(p[:, :2])
            for fx in np.arange(.1, .9, .05):
                for fy in np.arange(.1, .95 - fx, .05):
                    x, y = p[0, :2] + fx * (p[1, :2] - p[0, :2]) + fy * (p[2, :2] - p[0, :2])
                    for turn in range(0, 90, 5):
                        q = rotate(box(x - side / 2, y - side / 2, x + side / 2, y + side / 2), turn)
                        if poly.contains(q):
                            fits.append((poly.exterior.distance(q), n, q, p[0, 2]))
    if not fits:
        raise ValueError("no roof triangle is large enough for the mast")
    _, n, q, roof = max(fits, key=lambda f: f[0])
    if not height > roof:
        raise ValueError("mast is not higher than the roof")
    ring = list(q.exterior.coords)[:-1]
    ring = ring if q.exterior.is_ccw else ring[::-1]
    k = len(c)
    pts = [tuple(c[i, :2]) for i in t[n]] + ring
    ids = [int(i) for i in t[n]] + [k + i for i in range(4)]

    def nearest(xy):
        return ids[int(np.argmin([np.hypot(xy[0] - a, xy[1] - b) for a, b in pts]))]
    new = []
    for g in constrained_delaunay_triangles(Polygon(pts[:3], [ring])).geoms:
        r = list(g.exterior.coords)[:3]
        new.append([nearest(v) for v in (r if g.exterior.is_ccw else r[::-1])])
    for a in range(4):
        b = (a + 1) % 4
        new += [[k + a, k + b, k + 4 + b], [k + a, k + 4 + b, k + 4 + a]]
    new += [[k + 4, k + 5, k + 6], [k + 4, k + 6, k + 7]]
    c = np.vstack([c] + [[[x, y, z] for x, y in ring] for z in (roof, height)])
    out = {"coordinates": [float(v) for v in c.ravel()], "indices": [int(i) for i in np.vstack([np.delete(t, n, 0), new]).ravel()]}
    if bad_edges(out):
        raise ValueError("the mesh with the mast is not closed")
    return out


def with_mast(base):
    """base plus a mast on the tower parcel, as high as the tower. Mocked: it only serves to fix the solver grid."""
    tower, _ = load_site("tower")
    changed = [k for k in base if tower.get(k) != base[k]]
    if len(changed) != 1 or set(tower) != set(base):
        raise ValueError(f"tower must differ from base in one parcel, not {changed}")
    k = changed[0]
    return {**base, k: add_mast(base[k], max(tower[k]["coordinates"][2::3]))}


def request_for(run):
    p = PLAN[run]
    buildings, centre = load_site(p["case"])
    if p.get("mast"):
        buildings = with_mast(buildings)
    return build_request(buildings, p["directions"], p.get("speed", U_RUN), p.get("model", "district-standard"),
                         p.get("gust", False), p.get("lines", False), p.get("shift", (0.0, 0.0)), centre, slices=p.get("slices", SLICES))


if __name__ == "__main__":
    from .lbm import call, digest
    for name, p in sorted(PLAN.items(), key=lambda kv: kv[1]["order"]):
        if p["case"] is None or not (SITE / f"{p['case']}.json").exists():
            print(f"{p['order']:2d} {name:14s} no request yet ({p['need']})")
            continue
        try:
            r = request_for(name)
        except ValueError as e:
            print(f"{p['order']:2d} {name:14s} REFUSED: {e}")
            continue
        ans = call("POST", "/v1/check", r) if "check" in sys.argv else {"ok": "not checked"}
        print(f"{p['order']:2d} {name:14s} {len(r['site']['geometries']):4d} meshes {len(json.dumps(r)) / 1e3:7.0f} kB "
              f"{digest(r)} ok={ans['ok']}")
