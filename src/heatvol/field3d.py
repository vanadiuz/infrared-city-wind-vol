"""L2: decode ir-field3d/1 and hand out WindField objects."""
import gzip
import json
import struct

import numpy as np

from .paths import RESULTS
from .types import Z_TOP, WindField

LID_Z = Z_TOP       # 125 m: above this the twobox inflow profile bends (U/Uref 1.93 at 132 m, 1.65 at 142 m)


def solid(w):
    return ~w.fluid


def speed(w):
    return np.sqrt(w.u ** 2 + w.v ** 2 + w.w ** 2)


def decode(blob):
    """bytes -> (header, u, v, w) as ratios U/U_ref, NaN where the file says invalid."""
    if blob[:5] != b"IRF3D":
        raise ValueError("not an ir-field3d file")
    n = struct.unpack("<I", blob[8:12])[0]
    h = json.loads(blob[12:12 + n])
    if h.get("format") != "ir-field3d/1":
        raise ValueError(f"unknown format {h.get('format')}")
    dt = {"uint8": "u1", "uint16-le": "<u2"}[h["dtype"]]
    shape = h["nz"], len(h["quantities"]), h["ny"], h["nx"]
    raw = np.frombuffer(blob, dt, offset=12 + n)
    if raw.size != np.prod(shape):
        raise ValueError(f"payload has {raw.size} values, header says {shape}")
    raw = raw.reshape(shape)
    f = np.where(raw == h["invalid"], np.nan, (raw.astype(float) - h["offset"]) * h["scale"])
    limit = (np.iinfo(dt).max - h["offset"]) * h["scale"]
    if np.nanmax(np.abs(f)) >= 0.999 * limit:
        raise ValueError(f"values clipped at {limit:.2f}: use the full tier")
    u, v, w = (f[:, h["quantities"].index(q)] for q in "uvw")
    if not (np.isnan(u) == np.isnan(w)).all() or not (np.isnan(u) == np.isnan(v)).all():
        raise ValueError("u, v, w have different masks")
    return h, u, v, w


def load(path):
    with gzip.open(path) as f:
        return decode(f.read())


def load_wind(case, direction, u_ref, tier="full"):
    """Contract interface. Ratios are multiplied by the 10 m speed asked for, so one run serves every speed."""
    if not u_ref > 0:
        raise ValueError("u_ref must be positive")
    name = f"field3d_{int(direction):03d}" + (".lo" if tier == "lo" else "") + ".bin.gz"
    h, u, v, w = load(RESULTS / case / "wind" / name)
    if h["bearing_deg"] != direction:
        raise ValueError(f"file holds {h['bearing_deg']} deg")
    z = np.array(h["levels_m"], float)
    if tier == "full" and not np.allclose(np.diff(z), h["cell_m"]):
        raise ValueError("levels are not equidistant")
    if h["origin_tile_m"] != [0.0, 0.0]:
        raise ValueError(f"field origin moved: {h['origin_tile_m']}")
    k = z <= LID_Z
    return WindField(u[k] * u_ref, v[k] * u_ref, w[k] * u_ref, h["cell_m"], z[k], direction, u_ref,
                     f"real: Infrared LBM, screening grade, {case}")


def ground(case, direction, height="1p75", quantity="speed"):
    """1 m ground or slice grid, m/s at the speed of the RUN (not a ratio). NaN in buildings."""
    kind = "g" if height == "1p75" else "s"
    d = json.loads((RESULTS / case / "sdk" / f"{kind}_{height}_{quantity}_{int(direction):03d}.json").read_text())
    return np.array(d["output"], float)


# ---------- checks on a finished run ----------
def height_map(buildings, cell=1.0, size=256):
    """Highest roof above each cell centre [y, x], 0 = open. Own small version, so L2 can test masks without L1."""
    n = int(np.ceil(size / cell))
    H = np.zeros((n, n))
    for m in buildings.values():
        c = np.asarray(m["coordinates"], float).reshape(-1, 3)
        for a, b, d in c[np.asarray(m["indices"], int).reshape(-1, 3)]:
            area = (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0])
            if area <= 1e-6:                                     # walls and downward faces
                continue
            p = np.array([a, b, d])
            i0, j0 = np.maximum(np.floor(p[:, :2].min(0) / cell).astype(int), 0)
            i1, j1 = np.minimum(np.ceil(p[:, :2].max(0) / cell).astype(int) + 1, n)
            if i0 >= i1 or j0 >= j1:
                continue
            X, Y = np.meshgrid((np.arange(i0, i1) + .5) * cell, (np.arange(j0, j1) + .5) * cell)
            s = ((b[1] - d[1]) * (X - d[0]) + (d[0] - b[0]) * (Y - d[1])) / area
            t = ((d[1] - a[1]) * (X - d[0]) + (a[0] - d[0]) * (Y - d[1])) / area
            r = 1 - s - t
            hit = (s >= -1e-9) & (t >= -1e-9) & (r >= -1e-9)
            z = np.round(s * a[2] + t * b[2] + r * d[2], 6)
            part = H[j0:j1, i0:i1]
            part[hit] = np.maximum(part[hit], z[hit])
    return H


def mask_fit(w, heights):
    """(IoU as sent, best IoU, its shift). The solver snaps walls to 2 m cells, so solids may sit up to 1 m off."""
    ny, nx = w.u.shape[1:]
    n = heights.shape[0]
    y, x = (np.arange(ny) + .5) * w.cell, (np.arange(nx) + .5) * w.cell
    score = {}
    for dx in (0, -1, 1):
        for dy in (0, -1, 1):
            iy, ix = np.floor(y - dy).astype(int), np.floor(x - dx).astype(int)
            oy, ox = (iy >= 0) & (iy < n), (ix >= 0) & (ix < n)
            want = heights[np.ix_(iy[oy], ix[ox])][None] > w.z[:, None, None]
            have = solid(w)[:, oy][:, :, ox]
            score[dx, dy] = float((want & have).sum() / max((want | have).sum(), 1))
    best = max(score, key=score.get)
    return score[0, 0], score[best], best


def missing_buildings(run, buildings, direction, min_cells=10):
    """Buildings that were sent but are air in the 1 m ground grid. mask_iou does not show a single one of them."""
    air, out = np.isfinite(ground(run, direction)), []
    for name, m in buildings.items():
        q = height_map({name: m}, 1.0, air.shape[0]) > 2.0
        e = q.copy()                                              # without the rim: walls move by up to 1 m
        e[1:-1, 1:-1] = q[1:-1, 1:-1] & q[2:, 1:-1] & q[:-2, 1:-1] & q[1:-1, 2:] & q[1:-1, :-2]
        if e.sum() >= min_cells and air[e].mean() > 0.5:
            out.append(name)
    return out


def quality(w, heights=None):
    """Numbers for the gate G2 entry. `heights` is the 1 m height raster of the case, for the mask test."""
    inside = w.z <= LID_Z
    rad = np.deg2rad(w.direction)
    blow = -np.array([np.sin(rad), np.cos(rad)])                 # unit vector the wind blows TOWARDS
    along = w.u * blow[0] + w.v * blow[1]
    ny, nx = w.u.shape[1:]
    X, Y = np.meshgrid((np.arange(nx) + .5) * w.cell, (np.arange(ny) + .5) * w.cell)
    s = (X - X.mean()) * blow[0] + (Y - Y.mean()) * blow[1]
    edge = s <= np.quantile(s, 0.08)                             # the 8 % of columns furthest upwind
    k10 = np.interp(10.0, w.z, np.nanmean(along[:, edge], axis=1))
    # in a city the upwind edge is sheltered at 10 m, so compare 85 to 110 m with the log law, z0 = 0.32 m (A2.6)
    hi = (w.z >= 85) & (w.z <= 110)
    aloft = float(np.mean(np.nanmean(along[hi][:, edge], axis=1) / w.u_ref / (np.log(w.z[hi] / .32) / np.log(10 / .32)))) if hi.any() else float("nan")
    out = {"levels": len(w.z), "top_m": float(w.z[-1]), "solid_share_2p5m": float(solid(w)[0].mean()),
           "inflow_ratio_10m": float(k10 / w.u_ref), "aloft_vs_log": aloft, "w_min": float(np.nanmin(w.w[inside])),
           "w_max": float(np.nanmax(w.w[inside])), "speed_max_ratio": float(np.nanmax(speed(w)[inside]) / w.u_ref),
           "mean_cross_ratio": float(np.nanmean((w.u * -blow[1] + w.v * blow[0])[inside]) / w.u_ref)}
    if heights is not None:
        out["mask_iou"], out["mask_iou_best"], out["mask_shift_m"] = mask_fit(w, heights)
    return out


def noise_floor(a, b, z_max=30.0):
    """Mean and 95th percentile of |a - b| over common fluid cells, per component, in units of U_ref."""
    k = a.z <= z_max
    out = {}
    for q in "uvw":
        d = np.abs(getattr(a, q)[k] / a.u_ref - getattr(b, q)[k] / b.u_ref)
        out[q] = (float(np.nanmean(d)), float(np.nanpercentile(d, 95)))
    return out


def zone_masks(w):
    """L1 zones on the 5 m cells [y, x], True where the cell centre is inside."""
    import shapely

    from .paths import SITE
    ny, nx = w.u.shape[1:]
    X, Y = np.meshgrid((np.arange(nx) + .5) * w.cell, (np.arange(ny) + .5) * w.cell)
    zones = json.loads((SITE / "zones.json").read_text())
    return {k: shapely.contains_xy(shapely.Polygon(z["ring"]), X, Y) for k, z in zones.items()}


def versus(run_a, run_b, direction, z_max=30.0, u_ref=5.0):
    """Compare two runs of the site. Fields: noise_floor(). Zones: mean speed of a and b over common air cells, / Uref."""
    a, b = load_wind(run_a, direction, u_ref), load_wind(run_b, direction, u_ref)
    k, both = a.z <= z_max, a.fluid & b.fluid
    sa, sb = speed(a) / u_ref, speed(b) / u_ref
    out = {"uvw_mean_p95": noise_floor(a, b, z_max), "zones": {}}
    d = np.abs(sa - sb)[k][both[k]]
    out["speed_mean_p95"] = (float(d.mean()), float(np.percentile(d, 95)))
    for name, m in zone_masks(a).items():
        q = both & m & k[:, None, None]
        if q.sum() >= 10:
            out["zones"][name] = {"a": float(sa[q].mean()), "b": float(sb[q].mean()), "delta": float((sb - sa)[q].mean()),
                                  "p95": float(np.percentile(np.abs(sb - sa)[q], 95)), "cells": int(q.sum())}
    return out


def grid_origin(run, direction, cell=2.0):
    """Origin of the solver cells in the wind frame (towards the wind, across it), modulo one cell, and the misfit share.
    The API does not return it. On the right grid every cell is all solid or all air in the 1 m masks.
    Fitted on 2026-12-24: base and gap (1.06, 0.94) for all winds, tower (1.33, 0.67)."""
    x = np.arange(256) + .5 - 128
    X, Y = np.meshgrid(x, x)
    t = np.deg2rad(direction)
    A, B, m = X * np.sin(t) + Y * np.cos(t), X * np.cos(t) - Y * np.sin(t), np.isnan(ground(run, direction)).ravel().astype(float)

    def misfit(a, b):
        i, j = np.floor((A - a) / cell).astype(int) + 500, np.floor((B - b) / cell).astype(int) + 500
        k = (i * 1000 + j).ravel()
        n, s = np.bincount(k), np.bincount(k, m)
        return np.minimum(s, n - s).sum() / m.size
    best = min((misfit(a, b), a, b) for a in np.arange(0, cell, .1) for b in np.arange(0, cell, .1))
    best = min((misfit(a, b), a, b) for a in best[1] + np.arange(-.1, .11, .02) for b in best[2] + np.arange(-.1, .11, .02))
    return round(best[1] % cell, 2), round(best[2] % cell, 2), float(best[0])


def sent_buildings(run):
    """What the run really received, in the tile frame: from its request file, so also right for base-mast."""
    from .paths import RUNS
    r = json.loads((RUNS / f"{run}.request.json").read_text())["site"]
    out = {}
    for k, m in r["geometries"].items():
        c = np.array(m["coordinates"], float)
        c[0::3] += r["size_m"] / 2
        c[1::3] += r["size_m"] / 2
        out[k] = {"coordinates": c.tolist(), "indices": m["indices"]}
    return out


def gate(q):
    """Reasons why one direction fails gate G2, empty list = pass. No building may be missing, whatever the overlap says."""
    why = [f"building {k} is air" for k in q["missing"]]
    if q["mask_shift_m"] != (0, 0) or q["mask_iou"] < 0.80:
        why.append(f"mask IoU {q['mask_iou']:.2f}, best shift {q['mask_shift_m']}")
    if not 0.9 <= q["aloft_vs_log"] <= 1.15:
        why.append(f"wind above the roofs is {q['aloft_vs_log']:.2f} of the log profile")
    if q["speed_max_ratio"] >= 3 or abs(q["mean_cross_ratio"]) >= 0.05 or not q["w_min"] < 0 < q["w_max"]:
        why.append("speed, cross wind or w out of range")
    return why


def review(run, u_ref=5.0):
    """Gate G2 for one run: print quality() per direction and draw it, buildings on top, north up."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buildings = sent_buildings(run)
    H = height_map(buildings)
    dirs = sorted(int(p.name[8:-7]) for p in (RESULTS / run / "wind").glob("field3d_*.bin.gz") if ".lo." not in p.name)
    fig, ax = plt.subplots(2, len(dirs), figsize=(5 * len(dirs) + 1, 9.6), squeeze=False, layout="constrained")
    out = {}
    for j, d in enumerate(dirs):
        w = load_wind(run, d, u_ref)
        out[d] = {**quality(w, H), "missing": missing_buildings(run, buildings, d)}
        n = w.u.shape[1] * w.cell
        for i, (f, z, cm, lim) in enumerate(((speed(w), 2.5, "viridis", (0, 1.2)), (w.w, 12.5, "RdBu_r", (-.4, .4)))):
            k = int(np.argmin(abs(w.z - z)))
            a = ax[i, j]
            a.set_facecolor("0.75")
            im = a.imshow(f[k] / u_ref, origin="lower", extent=(0, n, 0, n), cmap=cm, vmin=lim[0], vmax=lim[1])
            a.contour(np.arange(H.shape[1]) + .5, np.arange(H.shape[0]) + .5, H > z, levels=[.5], colors="k", linewidths=.7)
            t = np.deg2rad(d)
            a.annotate("", (128 - 25 * np.sin(t), 128 - 25 * np.cos(t)), (128 + 25 * np.sin(t), 128 + 25 * np.cos(t)),
                       arrowprops=dict(arrowstyle="->", color="red", lw=2))
            a.set_title(f"{'speed' if i == 0 else 'w (up)'} / U10, z = {w.z[k]} m, wind from {d}")
            a.set_xlabel("x east (m)")
        fig.colorbar(im, ax=ax[1, j], shrink=.7)
        fig.colorbar(ax[0, j].images[0], ax=ax[0, j], shrink=.7)
    fig.suptitle(f"{run}: 3D wind, real solver output, screening grade, not validated. North up, outlines = buildings as sent")
    path = RESULTS / run / "wind" / "review.png"
    fig.savefig(path, dpi=75)
    plt.close(fig)
    return out, path


if __name__ == "__main__":
    import sys
    numbers, png = review(sys.argv[1])
    for deg, q in numbers.items():
        print(deg, {k: round(v, 4) if isinstance(v, float) else v for k, v in q.items()})
    print(png)
    fails = {deg: gate(q) for deg, q in numbers.items() if gate(q)}
    print("G2 PASS" if not fails else f"G2 FAIL {fails}")
    sys.exit(bool(fails))
