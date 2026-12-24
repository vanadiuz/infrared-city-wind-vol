"""L6: report figures. usage: python -m heatvol.figures [case ...]   needs results/summary.json from heatvol.compare.

All widths 176 mm. Compared designs share one colour scale. Wind: blue ramp; w: blue down, red up; T': orange ramp
(same colours as the viewer). Every figure says which part is real, model or mocked.
"""
from __future__ import annotations
import json, sys, textwrap, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from . import compare as cp
from . import floors as fl
from . import paths

INK, INK2, GRID, SOLID = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOR = {"base": "#257de0", "gap": "#f47230", "tower": "#00b894", "cool": "#6a4ce2"}
MARK = {"base": "o", "gap": "s", "tower": "^", "cool": "D"}
NAME = {"base": "as built", "gap": "gap", "tower": "tower", "cool": "less ground heat", "base-mast": "as built, tower grid", "twobox": "two boxes (test case)"}
W = 176 / 25.4
HEAT = LinearSegmentedColormap.from_list("heat", ["#fff0e4", "#f9b58a", "#f47230", "#b8480f", "#6b2606"])
WIND = LinearSegmentedColormap.from_list("wind", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#7e1414"])
for _c in (HEAT, WIND, DIV):
    _c.set_bad(SOLID)
REAL = "REAL: 3D wind (Infrared LBM, screening grade, not validated)."
SNAP = "We treat the 3D wind as one SNAPSHOT: T' is what this moment would give if it held, not a mean condition."
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": SOLID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": .6, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "xtick.major.width": .6, "ytick.major.width": .6, "axes.titlesize": 8.5, "axes.titlelocation": "left", "axes.titlecolor": INK})


def heat_label(h):
    p = h.meta.get("provenance", {})
    q = [k for k in ("q_ground", "q_roof", "q_wall") if p.get(k) == "mocked"]
    m = [k for k in ("q_ground", "q_roof", "q_wall") if p.get(k) == "model"]
    names = {"q_ground": "ground", "q_roof": "roof", "q_wall": "wall"}
    s = SNAP + f"\nMOCKED: T', because K ({h.meta.get('K')} m²/s) " + (f"and the {', '.join(names[k] for k in q)} heat flux are" if q else "is") + " assumed."
    return s + (f" MODEL: {', '.join(names[k] for k in m)} heat flux from SDK temperatures." if m else "")


def finish(fig, name, *notes):
    """Provenance strip below the panels, then save."""
    if any(SNAP in n for n in notes):                       # contract 16: this caveat comes first
        notes = (SNAP, *(n.replace(SNAP, "").strip() for n in notes))
    notes = [n for n in notes if n]
    text = "\n".join(textwrap.fill(q, 138) for n in notes for q in n.split("\n"))
    fig.supxlabel(text, x=0.01, ha="left", fontsize=7, color=INK2)
    p = paths.ensure(paths.RESULTS / "figures" / f"{name}.png")
    fig.savefig(p, dpi=220, facecolor="white")
    plt.close(fig)
    return p


def blow(direction):
    a = np.deg2rad(direction)
    return np.array([-np.sin(a), -np.cos(a)])


def title(fig, text, direction=None):
    """Figure title. With a direction: north arrow and wind arrow (points where the air goes) at the right end of the title row."""
    fig.suptitle(text + ("\n " if direction is not None else ""), fontsize=8.5, x=.01, ha="left", color=INK)
    if direction is None:
        return
    w, h = fig.get_size_inches()
    at = lambda x, y: (1 - x / w, 1 - y / h)                    # inches from the top right corner
    arrow = lambda p, q, c, lw: fig.add_artist(matplotlib.patches.FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle="-|>", color=c, lw=lw, mutation_scale=8, shrinkA=0, shrinkB=0))
    arrow(at(.95, .36), at(.95, .08), INK, .9)
    fig.text(*at(1.07, .22), "N", fontsize=7.5, color=INK, ha="center", va="center")
    d = blow(direction) * .14
    arrow(at(.2 + d[0], .22 + d[1]), at(.2 - d[0], .22 - d[1]), COLOR["base"], 1.6)
    fig.text(*at(.42, .22), "wind", fontsize=7.5, color=INK, ha="right", va="center")


def plan(ax, q, air2d, cell, cmap, vmin, vmax, step=1):
    """Map on the site. Buildings grey with the outline the solver sees."""
    ny, nx = q.shape
    im = ax.imshow(np.where(np.isfinite(q), q, np.nan), origin="lower", extent=(0, nx * cell, 0, ny * cell), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    outline(ax, ~air2d, cell if air2d.shape == q.shape else 5.0)
    ax.set(xlim=(0, 256), ylim=(0, 256), xlabel="x east (m)", ylabel="y north (m)", xticks=range(0, 251, 50), yticks=range(0, 251, 50), aspect="equal")
    return im


def outline(ax, solid, cell, color=INK, lw=.5):
    """Exact cell edges of a mask."""
    s = np.pad(solid, 1)
    seg = []
    for j, i in zip(*np.nonzero(s[1:-1, 1:] != s[1:-1, :-1])):
        seg.append([(i * cell, j * cell), (i * cell, (j + 1) * cell)])
    for j, i in zip(*np.nonzero(s[1:, 1:-1] != s[:-1, 1:-1])):
        seg.append([(i * cell, j * cell), ((i + 1) * cell, j * cell)])
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(seg, colors=color, linewidths=lw))


def centre(pl, cell):
    j, i = np.nonzero(pl["pocket"] if pl["pocket"] is not None else pl["inside"])
    return np.array([(i.mean() + .5) * cell, (j.mean() + .5) * cell])


def cut(h, c0, step=2.5, top=70.0):
    """Vertical section along the wind through c0. Nearest 5 m cell, no interpolation. s grows downwind."""
    e = blow(h.direction)
    s = np.arange(-400, 400, step)
    x, y = c0[0] + s * e[0], c0[1] + s * e[1]
    ok = (x > 0) & (x < 255) & (y > 0) & (y < 255)
    s, x, y = s[ok], x[ok], y[ok]
    i, j = (x // h.cell).astype(int), (y // h.cell).astype(int)
    n = int(top // h.cell)
    g = lambda q: q[:n][:, j, i]
    return dict(s=s, x=x, y=y, T=g(np.where(h.use, h.T, np.nan)) if hasattr(h, "use") else g(h.T), along=g(h.u) * e[0] + g(h.v) * e[1], w=g(h.w), z=h.z[:n], top=n * h.cell, i=i, j=j)


def show_cut(ax, c, q, cmap, vmin, vmax, arrows=True):
    ext = (c["s"][0] - 1.25, c["s"][-1] + 1.25, 0, c["top"])
    im = ax.imshow(q, origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    if arrows:
        k = slice(None, None, 4)
        ax.quiver(c["s"][k], c["z"][::1], c["along"][:, k], c["w"][:, k], color=INK, scale=130, width=.0017, headwidth=4)
    ax.annotate("", xy=(ext[0] + 34, c["top"] * .94), xytext=(ext[0] + 5, c["top"] * .94), arrowprops=dict(arrowstyle="-|>", color=COLOR["base"], lw=1.6, mutation_scale=9))
    ax.text(ext[0] + 38, c["top"] * .94, "wind", va="center", fontsize=7.5, color=INK)
    ax.set(xlabel="distance along the wind (m)", ylabel="z (m)")
    return im


def section(case, direction):
    """Section along the wind: w and T'."""
    h = fl.load_heat(case, direction)
    pl = fl.places(case, h.T.shape, h.cell)
    c = cut(h, centre(pl, h.cell))
    fig, ax = plt.subplots(2, 1, figsize=(W, 4.7), sharex=True, layout="constrained")
    m = np.ceil(np.nanpercentile(np.abs(c["w"]), 99) * 2) / 2 or .5
    im = show_cut(ax[0], c, c["w"], DIV, -m, m)
    ax[0].set(title=f"Vertical wind w (colour) and wind in the section (arrows), {NAME.get(case, case)}, from {direction}°, {h.meta.get('u_ref', 5):g} m/s at 10 m   REAL", xlabel="")
    fig.colorbar(im, ax=ax[0], label="w, up positive (m/s)", extend="both", pad=.01)
    v = scale_T([h])
    im = show_cut(ax[1], c, c["T"], HEAT, 0, v)
    ax[1].set_title("Air temperature excess T'   MOCKED")
    fig.colorbar(im, ax=ax[1], label="T' (K)", extend="max", pad=.01)
    return finish(fig, f"section_{case}", REAL + " " + heat_label(h), f"Section through the {pl['pocket_name']} at distance 0. Cells are 5 m, buildings grey. Line A-B in the plan figure.")


def scale_T(hs, q=99):
    """Common upper end of the T' colour scale below 30 m."""
    if hs[0].case in fl.VARIANTS:                          # every design of the site gets one scale, also in separate figures
        hs = [fl.load_heat(c, hs[0].direction) for c in fl.VARIANTS if (hs[0].direction, "") in fl.available(c)]
    v = max(np.nanpercentile(h.T[h.z < 30][h.use[h.z < 30]], q) for h in hs)
    return max(np.ceil(v * 5) / 5, .2)


def plans(cases, direction, name):
    """T' in the lowest cell (0 to 5 m) with wind arrows, one map per design, one colour scale."""
    hs = [fl.load_heat(c, direction) for c in cases]
    v = scale_T(hs)
    n = len(hs)
    rows = 1 if n < 4 else 2
    fig, ax = plt.subplots(rows, -(-n // rows), figsize=(W, {1: 3.1, 2: 6.4}[rows] if n > 1 else 5.6), squeeze=False, layout="constrained", sharey=True, sharex=True)
    for a, h in zip(ax.flat, hs):
        im = plan(a, np.where(h.use[0], h.T[0], np.nan), h.air[0], h.cell, HEAT, 0, v)
        k = slice(1, None, 3)
        X, Y = np.meshgrid((np.arange(h.T.shape[2]) + .5) * h.cell, (np.arange(h.T.shape[1]) + .5) * h.cell)
        a.quiver(X[k, k], Y[k, k], h.u[0][k, k], h.v[0][k, k], color=INK, scale=90 if n > 1 else 110, width=.004 if n > 1 else .0025)
        pl = fl.places(h.case, h.T.shape, h.cell)
        c = cut(h, centre(pl, h.cell))
        a.plot(c["x"][[0, -1]], c["y"][[0, -1]], color=INK2, lw=.7)
        for i, t in ((0, "A"), (-1, "B")):
            a.text(np.clip(c["x"][i], 8, 248), np.clip(c["y"][i], 8, 248), t, fontsize=8, color=INK, ha="center", va="center", bbox=dict(boxstyle="circle,pad=.15", fc="white", ec=INK2, lw=.5))
        a.set_title(NAME.get(h.case, h.case))
        if a not in ax[:, 0]:
            a.set_ylabel("")
        if a not in ax[-1]:
            a.set_xlabel("")
    fig.colorbar(im, ax=ax, label="T', mean of 0–5 m (K)", extend="max", pad=.01)
    title(fig, f"Air temperature excess, mean of 0–5 m (colour, MOCKED) and wind there (arrows, REAL), wind from {direction}°", direction)
    return finish(fig, name, REAL + " Light wells below 150 m² left out (grey).", heat_label(hs[0]))


def profile(h, pl, side):
    faces = fl.facade_faces_of(h)
    r = fl.level_profile(h, faces, pl["inside"] & ~pl["yard"] if side == "street" else pl[side])
    return h.z, np.array([np.nan if q["T_mean"] is None else q["T_mean"] for q in r])          # NaN: too few wall cells on this level


def k_band(case, d, pl, side):
    """Lowest and highest profile over all K on disk."""
    ps = [profile(fl.load_heat(case, d, t), pl, side) for t in [""] + cp.k_tags(case, d)]
    return ps[0][0], np.min([p[1] for p in ps], 0), np.max([p[1] for p in ps], 0)


def sides_of(pl):
    s = [("street", "street side")]
    if pl["yard"].any():
        s.append(("yard", "courtyard side, all courtyards"))
    if pl["pocket"] is not None:
        s.append(("pocket", pl["pocket_name"]))
    return s


def floor_axis(a, zmax, text):
    a.set(ylim=(0, zmax), xlabel="mean T' in the air cells at the facades (K)", yticks=np.arange(0, zmax + 1, 6))
    a.set_title(text)
    a.grid(color=GRID, lw=.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)


def floors_by_direction(case, dirs):
    """One design: a thin line per wind direction, thick mean, band for the range of K."""
    h = fl.load_heat(case, dirs[0])
    pl = fl.places(case, h.T.shape, h.cell)
    ss = sides_of(pl)
    fig, ax = plt.subplots(1, len(ss), figsize=(W, 3.5), sharey=True, layout="constrained", squeeze=False)
    top = 0
    for a, (side, text) in zip(ax[0], ss):
        P = [profile(fl.load_heat(case, d), pl, side) for d in dirs]
        B = [k_band(case, d, pl, side) for d in dirs]
        z = P[0][0]
        a.fill_betweenx(z, np.mean([b[1] for b in B], 0), np.mean([b[2] for b in B], 0), color=COLOR["base"], alpha=.15, lw=0)
        if len(dirs) > 1:
            order = np.argsort([p[1][0] for p in P])
            for i in order:
                a.plot(P[i][1], z, color=INK2, lw=.8)
            text += "\nwind " + " < ".join(f"{dirs[i]}°" for i in order)
        a.plot(np.mean([p[1] for p in P], 0), z, color=COLOR["base"], lw=2, marker="o", ms=4, mec="white", mew=.6)
        top = max(top, min(z[np.isfinite(P[0][1])].max() + 5, 60))
        floor_axis(a, top, text)
        a.set_xlim(left=0)
    ax[0, 0].set_ylabel("height (m), grid line every 2 floors")
    L = [Line2D([], [], color=COLOR["base"], lw=2, marker="o", ms=4), plt.Rectangle((0, 0), 1, 1, color=COLOR["base"], alpha=.15, lw=0)]
    names = ["mean of the directions" if len(dirs) > 1 else f"wind from {dirs[0]}°", "range over the K values tested"]
    if len(dirs) > 1:
        L.append(Line2D([], [], color=INK2, lw=.8)); names.append("one wind direction")
    ax[0, -1].legend(L, names, frameon=False, fontsize=7, labelcolor=INK2, loc="upper right")
    title(fig, f"How warm is the air in front of each floor? {NAME.get(case, case)}   T' MOCKED")
    return finish(fig, f"floors_{case}", REAL + " " + heat_label(h), "Above each panel: wind directions from cool to warm at 0–5 m. One point per 5 m cell layer: two 3 m floors can share a point. Buildings below 10 m have no facade here.")


def pairs_of(cases, direction):
    """[(reference run, design)] with heat for this wind. The reference has the solver grid of the design."""
    out = [(cp.REFERENCE.get(c, cases[0]), c) for c in cases[1:]]
    return [(a, c) for a, c in out if (direction, "") in fl.available(a) and (direction, "") in fl.available(c)]


def floors_designs(cases, direction, note):
    """Each design with its own reference run: same faces, one wind."""
    prs = pairs_of(cases, direction)
    H = {c: fl.load_heat(c, direction) for p in prs for c in p}
    any_h = next(iter(H.values()))
    pl = fl.places(cases[0], any_h.T.shape, any_h.cell)
    ss = [q for q in sides_of(pl) if q[0] != "yard"]
    fig, ax = plt.subplots(len(ss), len(prs), figsize=(W, 2.5 * len(ss) + .9), sharey=True, sharex=True, layout="constrained", squeeze=False)
    warm = 0.0
    for k, (a_run, b) in enumerate(prs):
        _, walls = cp.common([H[a_run], H[b]])
        for a, (side, text) in zip(ax[:, k], ss):
            cols = pl["inside"] & ~pl["yard"] if side == "street" else pl[side]
            for c, col in ((a_run, INK2), (b, COLOR.get(b, INK))):
                r = [q for q in fl.level_profile(H[c], walls, cols) if q["T_mean"] is not None]
                a.plot([q["T_mean"] for q in r], [H[c].z[q["level"]] for q in r], color=col, lw=1.8 if c == b else 1.2, marker=MARK.get(c, "o"), ms=4.5, mec="white", mew=.6,
                       label="as built" if c == a_run else NAME.get(c, c))
                warm = max([warm] + [q["T_mean"] for q in r])
            floor_axis(a, 36, text)
            if a is not ax[-1, k]:
                a.set_xlabel("")
        ax[-1, k].set_xlabel("mean T' at the facades (K)")
        ax[0, k].legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper right")
    ax[0, 0].set_xlim(0, warm * 1.06)                    # shared: set once all lines are drawn
    for a in ax[:, 0]:
        a.set_ylabel("height (m)")
    title(fig, f"Mean T' at the facades that both cases of a pair share, wind from {direction}°   T' MOCKED")
    return finish(fig, "floors_designs", REAL + " " + heat_label(any_h), "Grid line every 2 floors. The tower is compared with a second run of the city as built on the tower's grid, so its grey line differs a little.", note)


def variants_diff(cases, direction, cell_floor, note):
    """Design minus base: map at 2.5 m and section. White where the change of a cell is inside the noise."""
    prs = [(fl.load_heat(a, direction), fl.load_heat(c, direction)) for a, c in pairs_of(cases, direction)]
    b, vs = prs[0][0], [v for _, v in prs]
    pl = fl.places(cases[0], b.T.shape, b.cell)
    m = max(np.ceil(max(np.nanpercentile(np.abs((v.T - a.T)[a.z < 30]), 99.5) for a, v in prs) * 5) / 5, .2)
    white = LinearSegmentedColormap.from_list("dw", ["#0e3d7e", "#338ced", "#cce3fd", "#ffffff", "#fbd0cf", "#ec4647", "#7e1414"])
    white.set_bad(SOLID)
    fig, ax = plt.subplots(2, len(vs), figsize=(W, 5.2), squeeze=False, layout="constrained", height_ratios=[1.75, 1])
    for k, (b, v) in enumerate(prs):
        limit = np.full(len(b.z), .02) if v.case in cp.SAME_WIND else cell_floor
        d = np.where(b.use & v.use, v.T - b.T, np.nan)
        q = np.where(np.isfinite(d) & (np.abs(d) < limit[:, None, None]), 0.0, d)
        im = plan(ax[0, k], q[0], b.air[0] & v.air[0], b.cell, white, -m, m)
        outline(ax[0, k], pl["pocket"] if pl["pocket"] is not None else pl["inside"], b.cell, INK, 1.3)
        ax[0, k].set_title(f"{NAME.get(v.case, v.case)} minus as built")
        s = cut(SimpleT(b, q, v), centre(pl, b.cell), top=70)
        show_cut(ax[1, k], s, s["T"], white, -m, m, arrows=False)
        ax[1, k].set_title("section through C2 along the wind" if k == 0 else "same section")
        if k:
            ax[0, k].set_ylabel(""); ax[1, k].set_ylabel("")
    fig.colorbar(im, ax=ax, label="change of T' (K), white: inside the noise", extend="both", pad=.01, shrink=.8)
    title(fig, f"Change of T' (0–5 m) against as built, wind from {direction}°   MOCKED", direction)
    return finish(fig, "variants_diff", REAL + " " + heat_label(b), f"White: |change| below {cell_floor[0]:.2f} K in the 0–5 m layer (95 % of cells differ less between two runs of the same city, or by the wind-error estimate if larger). "
                  "For less ground heat the wind is identical, white is below 0.02 K. Thick line: C2. Grey: solid in either design.", note)


def SimpleT(h, T, other):
    """View of one field for a cut: T replaced, wind from the other design."""
    return fl.SimpleNamespace(**{**vars(other), "T": T, "case": h.case, "use": np.isfinite(T)})


def cell_noise(case, direction, members=8):
    """95 % noise of T' of one cell, per level: p95 over cells of the spread under wind errors, as in compare.wind_noise."""
    from scipy import ndimage
    from .project import from_wind
    from .transport import Transport
    from .types import WindField
    rng = np.random.default_rng(1)
    h = fl.load_heat(case, direction); bal = fl.Balance(h); S = bal.source(); Ts = []
    for _ in range(members):
        n = [ndimage.gaussian_filter(rng.standard_normal(h.u.shape), cp.CORR / h.cell / 2) for _ in range(3)]
        q = [a + cp.WIND_SIGMA * e / e.std() for a, e in zip((h.u, h.v, h.w), n)]
        F, air, _ = from_wind(WindField(*q, h.cell, h.z, h.direction, h.meta.get("u_ref", 5.0), "perturbed"))
        Ts.append(np.where(air, Transport(F, air, h.cell, bal.K).solve(np.where(air, S, 0.0)), np.nan))
    sd = np.nanstd(Ts, 0, ddof=1)
    est = 2 * np.sqrt(2) * np.array([np.nanpercentile(a, 95) if np.isfinite(a).any() else 0 for a in sd])
    if (direction, "") not in fl.available("base-mast"):
        return est
    o = fl.load_heat("base-mast", direction)
    d = np.where(h.use & o.use, np.abs(o.T - h.T), np.nan)
    return np.maximum(est, [np.nanpercentile(a, 95) if np.isfinite(a).any() else 0 for a in d])


def sdk_vs_3d(case, direction):
    """Both wind models near the ground, and their difference."""
    q = cp.wind_pair(case, direction)
    if q is None:
        return None
    S, L = q
    st = cp.pair_stats(S, L)
    fig, ax = plt.subplots(1, 3, figsize=(W, 4.1), layout="constrained", sharey=True)
    v = np.ceil(np.nanpercentile(np.r_[S.ravel(), L.ravel()], 99.5))
    im = None
    for a, g, t in ((ax[0], S, "SDK wind-speed   MODEL"), (ax[1], L, "3D solver, 1.75 m   REAL")):
        im = plan(a, g, np.isfinite(g), 1.0, WIND, 0, v); a.set_title(t)
    fig.colorbar(im, ax=ax[:2], label="wind speed (m/s)", extend="max", location="bottom", shrink=.6, pad=.02)
    d = S - L
    m = np.ceil(np.nanpercentile(np.abs(d), 99))
    im = plan(ax[2], d, np.isfinite(d), 1.0, DIV, -m, m)
    ax[2].set_title("SDK minus 3D")
    fig.colorbar(im, ax=ax[2], label="difference (m/s)", extend="both", location="bottom", shrink=.9, pad=.02)
    for a in ax[1:]:
        a.set_ylabel("")
    title(fig, f"Two wind models near the ground, {NAME.get(case, case)}, wind from {direction}°, 5 m/s at 10 m", direction)
    u0, extra = cp.undisturbed(), []
    if u0:
        n = cp.pair_stats(S / u0[0], L / u0[1])
        extra = [f"Each divided by its own undisturbed speed ({u0[0]:.2f} and {u0[1]:.2f} m/s, two-box run): bias {n['bias']:+.2f}, mean absolute difference {n['mae']:.2f}, same r. The SDK may be a mean, the 3D wind a snapshot."]
    return finish(fig, f"sdk_vs_3d_{case}", f"SDK minus 3D: bias {st['bias']:+.2f}, mean absolute difference {st['mae']:.2f}, rms {st['rmse']:.2f} m/s, r = {st['r']:.2f}, n = {st['n']} (1 m cells).", *extra,
                  "Both are Infrared products and neither is ground truth. Screening grade. Grey: buildings.")


def utci(case, direction):
    """SDK UTCI map, the shift caused by T', and the sum."""
    hour = fl.main_hour()
    p = paths.RESULTS / case / "sdk" / f"utci_{hour}.npz"
    if not p.exists():
        return None
    with np.load(p) as d:
        U = d["grid"].astype(float)
    U = np.where(cp.zones_1m(case)[0]["all open air"], U, np.nan)              # the SDK map has values on some of our buildings
    h = fl.load_heat(case, direction)
    b, lo_s, hi_s, src = fl.utci_slope(hour)
    dU = fl.to_metres(np.where(h.use[0], h.T[0], np.nan)) * b
    dU = np.where(np.isfinite(U), dU, np.nan)
    fig, ax = plt.subplots(1, 2, figsize=(W, 5.0), layout="constrained", sharey=True)
    lo, hi = np.nanpercentile(U, (1, 99))
    a = plan(ax[0], U, np.isfinite(U), 1.0, HEAT, np.floor(lo), np.ceil(hi))
    ax[0].set_title("SDK UTCI near the ground   MODEL")
    fig.colorbar(a, ax=ax[0], label="UTCI (°C)", extend="both", location="bottom", shrink=.8, pad=.02)
    a = plan(ax[1], dU, np.isfinite(U), 1.0, HEAT, 0, max(np.ceil(np.nanpercentile(dU, 99) * 5) / 5, .2))
    ax[1].set_title("UTCI added by T' (0–5 m mean)   MOCKED")
    ax[1].set_ylabel("")
    fig.colorbar(a, ax=ax[1], label="UTCI shift (K)", extend="max", location="bottom", shrink=.8, pad=.02)
    title(fig, f"Felt heat and the part that city heat in the air can add, {NAME.get(case, case)}, wind from {direction}°", direction)
    return finish(fig, f"utci_{case}", f"Two different quantities: UTCI holds sun, radiation, wind and humidity; T' is only extra air temperature.",
                  "The SDK map on the left uses the station wind everywhere, not the wind between the buildings.",
                  f"Slope {b:.2f} K UTCI per K ({lo_s:.2f} to {hi_s:.2f}). " + heat_label(h))


def utci_designs(cases):
    """What each design changes in the SDK UTCI: shade part and local-wind part, main hour. T' is not in it."""
    hour, base = fl.main_hour(), cases[0]
    qs = [(c, cp.utci_split(base, c)) for c in cases[1:]]
    if not qs or any(q is None for _, q in qs):
        return None
    g = lambda c, n: np.load(paths.RESULTS / c / "sdk" / f"{n}_{hour}.npz")["grid"].astype(float)
    fig, ax = plt.subplots(len(qs), 2, figsize=(W, 3.3 * len(qs) + .5), squeeze=False, sharex=True, sharey=True, layout="constrained")
    for r, (c, q) in zip(ax, qs):
        air = cp.zones_1m(base)[0]["all open air"] & cp.zones_1m(c)[0]["all open air"]
        U = {(x, n): g(x, n) for x in (base, c) for n in ("utci", "utci_wind")}
        kept = np.logical_or.reduce([np.abs(U[x, "utci_wind"] - U[x, "utci"]) < 1e-3 for x in (base, c)])
        shade = np.where(air, U[c, "utci"] - U[base, "utci"], np.nan)
        wind = np.where(air & ~kept, U[c, "utci_wind"] - U[base, "utci_wind"], np.nan) - shade
        for a, m, t, k in ((r[0], shade, "shade part", "shade"), (r[1], wind, "local-wind part (SDK wind)", "wind")):
            im = plan(a, m, air, 1.0, DIV, -4, 4)
            z = q["zones"]
            a.set_title(f"{NAME.get(c, c)}: {t}\nsquare {z['square'][k]:+.2f} K, C2 {z['courtyard C2'][k]:+.2f} K, all {z['all open air'][k]:+.2f} K")
        r[1].set_ylabel("")
    for a in ax[0]:
        a.set_xlabel("")
    fig.colorbar(im, ax=ax, label="change of UTCI against as built (K)", extend="both", pad=.01, shrink=.7)
    title(fig, "Felt heat, design minus as built: shade against wind   MODEL (SDK UTCI)", fl.load_heat(base, 140).direction if (140, "") in fl.available(base) else 0)
    return finish(fig, "utci_designs", f"Grey: buildings, and {qs[0][1]['masked_share']:.1%} of the air cells where the SDK kept the station wind (left out of the wind part).",
                  "Local wind here is the SDK wind, not the 3D wind. The extra air temperature T' is not included.")


SUMMARY_ROWS = (("dT_facade_pocket", "T' at the C2 facades"), ("dT_facade_street", "T' at the street facades"), ("dT_square_2m5", "T' on the square, 0–5 m"),
                ("ach_fresh_pocket", "fresh air changes in C2"), ("wind_pocket", "wind in C2"), ("wind_square_2m5", "wind on the square, 0–5 m"))


def summary(doc):
    """Change against as built in its own unit, one panel per measure, one dot per wind direction."""
    rows = [r for r in doc["comparisons"] if r["direction"] != "mean"]
    if not rows:
        return None
    vs, main = list(dict.fromkeys(r["b"] for r in rows)), doc["main_direction"]
    fig, ax = plt.subplots(2, 3, figsize=(W, 5.0), layout="constrained")
    for a, (k, t) in zip(ax.flat, SUMMARY_ROWS):
        a.axvline(0, color=SOLID, lw=.8)
        for y, v in enumerate(vs):
            q = [r for r in rows if r["b"] == v and r["metric"] == k]
            if not q:
                a.text(0, y, "  same wind", va="center", fontsize=7, color=INK2)
            for r in sorted(q, key=lambda r: r["direction"] == main):
                big, c = r["direction"] == main, COLOR.get(v, INK2)
                if big:
                    a.barh(y, 2 * r["noise_floor"], left=-r["noise_floor"], height=.62, color=GRID, lw=0, zorder=0)
                    a.plot([r["delta_low"], r["delta_high"]], [y, y], color=c, lw=1.6, alpha=.6, zorder=1)
                a.plot(r["delta"], y, MARK.get(v, "o"), ms=8 if big else 4.5, mfc=c if r["indication"] else "white", mec=c, mew=1.1, zorder=3 if big else 2)
            other = sorted(r["direction"] for r in q if r["indication"] and r["direction"] != main)
            if other and v not in cp.SAME_WIND:
                a.text(.99, y + .42, "filled: " + ", ".join(f"{o}°" for o in other), transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6.5, color=INK2)
        m = max([abs(r[q]) for r in rows if r["metric"] == k for q in ("delta", "delta_low", "delta_high", "noise_floor")] + [1e-6]) * 1.15
        a.set(xlim=(-m, m), ylim=(len(vs) - .45, -.55), xlabel="change (" + next((r["unit"] for r in rows if r["metric"] == k), "") + ")")
        a.set_yticks(range(len(vs)), [NAME.get(v, v) for v in vs] if a in ax[:, 0] else [""] * len(vs), color=INK)
        a.set_title(t)
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
        a.tick_params(axis="y", length=0)
    L = [Line2D([], [], ls="", marker="o", ms=8, mfc=INK2, mec=INK2), Line2D([], [], ls="", marker="o", ms=4.5, mfc=INK2, mec=INK2), Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=INK2), plt.Rectangle((0, 0), 1, 1, color=GRID, lw=0)]
    fig.legend(L, [f"wind of the hour, {main}°, line: range over K", "other wind directions", "open: unresolved (noise, sign or averaging height)", "noise floor (two runs, same city)"], loc="outside upper left", ncols=2, frameon=False, fontsize=7, labelcolor=INK2)
    return finish(fig, "summary", SNAP, "Filled markers of gap and tower are indications from one pair of snapshots, not resolved findings. Less ground heat shares the wind of as built: no wind noise.",
                  REAL + " MOCKED: every T' (K and heat fluxes assumed).", "The gap also joins C2 to a second yard; the designs have different volumes.")


def k_note(doc, metric=cp.PRIMARY):
    """The pre-set primary difference of each design with its K range, for the foot of the comparison figures."""
    rows = [r for r in doc["comparisons"] if r["metric"] == metric and r["direction"] == doc["main_direction"]]
    return "T' at the C2 facades, change [range over K], noise floor: " + "; ".join(
        f"{NAME.get(r['b'], r['b'])} {r['delta']:+.2f} [{r['delta_low']:+.2f}, {r['delta_high']:+.2f}] K, " + ("same wind, no wind noise" if r["b"] in cp.SAME_WIND else f"{r['noise_floor']:.2f} K, {'indication' if r['indication'] else 'unresolved'}") for r in rows) + "."


def draw(cases):
    doc = json.loads((paths.RESULTS / "summary.json").read_text())
    main = doc["main_direction"]
    out = []
    for c in cases:
        dirs = cp.available_main(c)
        d = main if main in dirs else dirs[0]
        out += [section(c, d), floors_by_direction(c, dirs), plans([c], d, f"plan_{c}")] + ([] if c in cp.SAME_WIND else [sdk_vs_3d(c, d), utci(c, d)])
    if len(cases) > 1:
        out += [plans(cases, main, "plan_designs"), floors_designs(cases, main, k_note(doc)), variants_diff(cases, main, cell_noise(cases[0], main), k_note(doc)), summary(doc), utci_designs([c for c in cases if c not in cp.SAME_WIND])]
    return [p for p in out if p]


if __name__ == "__main__":
    warnings.simplefilter("ignore", RuntimeWarning)
    for p in draw(sys.argv[1:] or cp.cases_on_disk()):
        print(p)
