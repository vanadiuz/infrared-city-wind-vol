"""L1: design variants and test cases. Every case is written with save_case, so it passes the same mesh checks."""
import copy
import json

import numpy as np

from .paths import RESULTS, SITE, ensure
from .site import SIZE, clean_polygon, courtyards, footprint, load_case, mesh_report, prism, roof_faces, save_case

GAP_PARCEL = "W5487996"     # 16.7 m high, north side of courtyard C2, faces the square
TOWER_PARCEL = "W5702286"   # 24.8 m high, next to the gap parcel, same block, same courtyard
TOWER_HEIGHT = 60.0


def block_mesh(x0, x1, y0, y1, h):
    from shapely.geometry import box
    return prism(box(x0, y0, x1, y1), 0.0, h)


# ---------- variants of the real site ----------
def gap(base):
    """Remove one parcel. No mesh is cut, so the neighbours keep their party walls."""
    b = {k: m for k, m in base.items() if k != GAP_PARCEL}
    before, after = courtyards(base), courtyards(b)
    if len(after) != len(before) - 1:
        raise ValueError(f"the gap must open exactly one courtyard: {len(before)} -> {len(after)}")
    return b, {"removed": [GAP_PARCEL], "removed_volume_m3": mesh_report(base[GAP_PARCEL])["volume"],
               "opened_courtyard_m2": round(sum(c.area for c in before) - sum(c.area for c in after), 1)}


def tower(base, height=TOWER_HEIGHT, parcel=TOWER_PARCEL):
    """Same footprint, new height."""
    if not height < 100:
        raise ValueError("the SDK wind model clips buildings at 100 m")
    b = copy.deepcopy(base)
    parts = clean_polygon(footprint(base[parcel]))
    if len(parts) != 1:
        raise ValueError("the tower parcel is not one polygon")
    b[parcel] = prism(parts[0], 0.0, height)
    return b, {"replaced": [parcel], "height_m": height,
               "old_height_m": mesh_report(base[parcel])["zmax"],
               "added_volume_m3": mesh_report(b[parcel])["volume"] - mesh_report(base[parcel])["volume"]}


def neutral_tower_height(base):
    """Tower height that puts the volume removed by `gap` on the tower parcel."""
    area = footprint(base[TOWER_PARCEL]).area
    return mesh_report(base[TOWER_PARCEL])["volume"] / area + mesh_report(base[GAP_PARCEL])["volume"] / area


def zones(base):
    """Named areas for averages, always taken from the BASE geometry so every variant uses the same cells."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    yard = max((c for c in courtyards(base) if 40 < c.centroid.x < 100 and c.centroid.y < 80), key=lambda c: c.area)
    corners = Polygon([(66, 76), (84, 139), (178, 113), (160, 50)])      # read off the map, inside the facades
    tall = unary_union([footprint(m) for m in base.values() if max(m["coordinates"][2::3]) >= 6])
    if corners.intersects(tall.buffer(1.0)):
        raise ValueError("the square zone touches a building")
    return {"courtyard_C2": yard, "square": corners, "gap_parcel": footprint(base[GAP_PARCEL]),
            "tower_parcel": footprint(base[TOWER_PARCEL])}


# ---------- test cases ----------
def twobox():
    """The boxes as sent on 2026-12-24."""
    return {"tower": block_mesh(113, 143, 113, 143, 60), "slab": block_mesh(168, 188, 78, 178, 20)}


def twobox_solver():
    """The boxes as the solver SAW them: its 2 m cells have edges on odd metres, so the slab moved 1 m
    west and 1 m south (measured in g_1p75_speed_270.json). `mirror` and `rot90` start from this shape."""
    return {"tower": block_mesh(113, 143, 113, 143, 60), "slab": block_mesh(167, 187, 77, 177, 20)}


def transform(buildings, f):
    """Apply f(x, y) -> (x, y). Triangle order is flipped when f is a reflection."""
    out = {}
    for k, m in buildings.items():
        c = np.asarray(m["coordinates"], float).reshape(-1, 3).copy()
        c[:, 0], c[:, 1] = f(c[:, 0].copy(), c[:, 1].copy())
        t = np.asarray(m["indices"], int).reshape(-1, 3)
        o = np.array(f(0.0, 0.0)), np.array(f(1.0, 0.0)), np.array(f(0.0, 1.0))
        a, b = o[1] - o[0], o[2] - o[0]
        if a[0] * b[1] - a[1] * b[0] < 0:
            t = t[:, ::-1]
        out[k] = {"coordinates": c.ravel().tolist(), "indices": t.ravel().tolist()}
    return out


def mirror(b, size=SIZE):
    """East-west reflection. Wind 270 becomes 90."""
    return transform(b, lambda x, y: (size - x, y))


def rot90(b, size=SIZE):
    """Quarter turn counter-clockwise. Wind 270 (blowing east) becomes 180 (blowing north)."""
    return transform(b, lambda x, y: (size - y, x))


def empty():
    """The API refuses an empty geometry list, so one 2 m cube stands outside the site, at the context edge."""
    return {"dummy": block_mesh(505, 507, 505, 507, 2)}


def reflect_x(q, cell=5.0, size=SIZE):
    """Value at size - x for every column, linear between two columns. The volume is 260 m wide on a 256 m site, so
    reversing the array would reflect about 130 m, not 128 m, and miss by 4 m. NaN where a needed cell is NaN or
    the mirror point lies outside the cell centres (the last column of the 5 m field)."""
    n = q.shape[-1]
    at = size / cell - 1 - np.arange(n)                    # column number of the mirror point
    low = np.floor(at + 1e-9).astype(int)
    part = np.where(np.abs(at - low) < 1e-9, 0.0, at - low)
    high = low + (part > 0)
    ok = (low >= 0) & (high < n)
    out = np.full(q.shape, np.nan)
    out[..., ok] = (1 - part[ok]) * q[..., low[ok]] + part[ok] * q[..., high[ok]]
    return out


def mirror_field(u, v, w, cell=5.0, size=SIZE):
    """Field of the mirrored case expressed in the frame of the original. Arrays [z, y, x]."""
    return -reflect_x(u, cell, size), reflect_x(v, cell, size), reflect_x(w, cell, size)


def unrotate_field(u, v, w, cell=5.0, size=SIZE):
    """Field of the rot90 case turned back by -90 degrees about the site centre: q(x, y) = q'(size - y, x)."""
    def back(q):
        return np.swapaxes(reflect_x(q, cell, size), -1, -2)
    return back(v), -back(u), back(w)


NOTES = {
    "gap": "Design change (our assumption) on real geometry: parcel W5487996 (16.7 m, 314 m2, L-shaped) is removed. The "
           "closed courtyard C2 (565 m2) gets an opening about 19 m wide to Volkertplatz. The side wing of the parcel also "
           "separated C2 from a second yard (270 m2, south of the tower parcel); that yard is now joined to C2 by a passage "
           "about 4.8 m wide (one 5 m output cell), so air can also pass between the two yards. Plausible: a demolished or unbuilt "
           "parcel; no other wall moves. Expected: air exchange in C2 for winds with a northerly part, little for the others.",
    "tower": "Design change (our assumption) on real geometry: parcel W5702286 (24.8 m) is rebuilt as a 60 m prism on the "
             "same footprint (380 m2). It stands on the square beside the gap parcel and does not touch courtyard C2. Plausible "
             "as an infill tower, but above 35 m Vienna applies its high-rise rules. Expected: downwash into the "
             "square and changed pressure over C2, about 40 m above its neighbours. It adds 14588 m3, gap removes 5254 m3.",
    "empty": "Synthetic. The API refuses an empty list, so one 2 m cube stands outside the site at the context edge.",
    "mirror": "Synthetic. Two boxes mirrored east-west; wind 90 compares with twobox at 270. Starts from the shape the solver "
              "saw (slab x 167 to 187, y 77 to 177), 1 m west and south of the slab in twobox.json.",
    "rot90": "Synthetic. Two boxes turned 90 degrees counter-clockwise; wind 180 compares with twobox at 270. Starts from the "
             "shape the solver saw (slab x 167 to 187, y 77 to 177), 1 m west and south of the slab in twobox.json.",
}


def build_all():
    """gap, tower, empty, mirror, rot90 and zones.json. twobox.json is the coordinator's fixture and stays untouched."""
    base, meta = load_case("base")
    common = {k: meta[k] for k in ("polygon", "source", "overture_release")}
    changed = {"gap": gap(base), "tower": tower(base)}
    for name, (b, info) in changed.items():
        save_case(name, b, {**common, "derived_from": "base", "change": info, "provenance": "mocked", "note": NOTES[name]})
    tests = {"empty": empty(), "mirror": mirror(twobox_solver()), "rot90": rot90(twobox_solver())}
    for name, b in tests.items():
        save_case(name, b, {"source": "synthetic", "derived_from": "synthetic", "provenance": "mocked", "note": NOTES[name]})
    z = {k: {"area_m2": g.area, "ring": [list(p[:2]) for p in g.exterior.coords]} for k, g in zones(base).items()}
    ensure(SITE / "zones.json").write_text(json.dumps(z))
    return {n: i for n, (_, i) in changed.items()}, neutral_tower_height(base)


# ---------- figure ----------
def draw(path=RESULTS / "figures" / "site.png"):
    """Three cases, whole site above and the changed corner below. Polygons are drawn in x, y, so north is up."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.6), constrained_layout=True)
    z = zones(load_case("base")[0])
    titles = {"base": "base: as built (real)", "gap": "gap: parcel removed (mocked design change)",
              "tower": f"tower: parcel raised to {TOWER_HEIGHT:.0f} m (mocked design change)"}
    for col, case in enumerate(titles):
        b, _ = load_case(case)
        faces = sorted(((h, p) for m in b.values() for p, h in roof_faces(m)), key=lambda t: t[0])
        for row, window in enumerate(((0, 256, 0, 256), (35, 135, 0, 100))):
            a = axes[row, col]
            pc = PolyCollection([np.asarray(p.exterior.coords)[:, :2] for _, p in faces], array=[h for h, _ in faces],
                                cmap="Blues", clim=(0, 30), edgecolors="face", linewidths=0.3)
            a.add_collection(pc)
            for m in b.values():
                g = footprint(m)
                for q in getattr(g, "geoms", [g]):
                    a.plot(*q.exterior.xy, color="0.25", lw=0.4)
            a.plot(*z["courtyard_C2"].exterior.xy, color="tab:green", lw=2)
            if case != "base":
                a.plot(*z["gap_parcel" if case == "gap" else "tower_parcel"].exterior.xy, color="tab:red", lw=2.5,
                       ls="--" if case == "gap" else "-")
            a.set(xlim=window[:2], ylim=window[2:], aspect="equal", xlabel="x east (m)", ylabel="y north (m)")
            a.annotate("N", (0.06, 0.97), (0.06, 0.86), xycoords="axes fraction", ha="center", weight="bold",
                       bbox=dict(fc="white", ec="none", pad=1), arrowprops=dict(arrowstyle="-|>", color="k", lw=2))
        axes[0, col].set_title(titles[case], fontsize=10.5)
        c = z["courtyard_C2"].centroid
        axes[1, col].text(c.x, c.y, "C2", ha="center", va="center", color="tab:green", weight="bold")
        axes[1, col].text(116, 62, "Volkertplatz", ha="center", fontsize=9)
    for col, key, text, colour in ((1, "gap_parcel", "open", "tab:red"), (2, "tower_parcel", "60 m", "white")):
        c = z[key].centroid
        axes[1, col].text(c.x, c.y, text, ha="center", va="center", color=colour, weight="bold")
    fig.colorbar(pc, ax=axes, shrink=0.6, extend="max", label="roof height above ground (m)")
    fig.suptitle("Building geometry, 256 m around Volkertplatz, Vienna. Green: courtyard C2. Red: changed parcel.")
    fig.savefig(ensure(path), dpi=110)
    plt.close(fig)
    return path


if __name__ == "__main__":
    info, h = build_all()
    print(info)
    print("volume-neutral tower height", round(h, 1), "m")
    print(draw())
