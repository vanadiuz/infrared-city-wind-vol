"""Staggered face-flux grid. Scalars sit in cell centres, normal velocities on faces. Axis order z, y, x."""
from __future__ import annotations
import numpy as np
from scipy import ndimage

def ax(a, s):
    """Index tuple that takes slice or index `s` on axis `a`."""
    t = [slice(None)] * 3; t[a] = s; return tuple(t)

def seal_dead_pockets(fluid):
    """A fluid pocket with no open boundary has no steady state (heat goes in and never leaves). Make it solid."""
    lab, n = ndimage.label(fluid)
    openb = set(np.unique(lab[-1]))
    for a in (1, 2):
        for e in (0, -1): openb |= set(np.unique(lab[ax(a, e)]))
    keep = np.isin(lab, [i for i in openb if i]); return keep, int(fluid.sum() - keep.sum())

def light_wells(fluid, max_cells=4):
    """Air cells in closed shafts: per level, areas of at most max_cells cells (4 = 100 m2 at 5 m) walled in on all sides.
    The wind is not resolved there, so their T' is set by the assumed K and the staircase geometry."""
    out = np.zeros_like(fluid)
    for k, f in enumerate(fluid):
        lab, n = ndimage.label(f)
        if n == 0: continue
        size = np.bincount(lab.ravel(), minlength=n + 1); edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        ok = size <= max_cells; ok[0] = False; ok[edge] = False; out[k] = ok[lab]
    return out

def face_wind(wind, fluid=None):
    """Cell centres -> faces. Interior: mean of both sides. Solid: 0. Open boundary: value of the boundary cell."""
    fluid = wind.fluid if fluid is None else fluid; F = []
    for a, q in enumerate((wind.w, wind.v, wind.u)):
        q = np.where(fluid, np.nan_to_num(q), 0.0); shp = list(q.shape); shp[a] += 1; f = np.zeros(shp)
        lo, hi = ax(a, slice(None, -1)), ax(a, slice(1, None))
        f[ax(a, slice(1, -1))] = 0.5 * (q[lo] + q[hi]) * (fluid[lo] & fluid[hi])
        f[ax(a, 0)] = 0.0 if a == 0 else q[ax(a, 0)]; f[ax(a, -1)] = q[ax(a, -1)]
        F.append(f)
    return F, fluid

def open_masks(fluid):
    """Per axis: boolean face array, True where the face may carry a flux (fluid-fluid, or an open outer boundary)."""
    M = []
    for a in range(3):
        shp = list(fluid.shape); shp[a] += 1; m = np.zeros(shp, bool)
        m[ax(a, slice(1, -1))] = fluid[ax(a, slice(None, -1))] & fluid[ax(a, slice(1, None))]
        m[ax(a, 0)] = False if a == 0 else fluid[ax(a, 0)]; m[ax(a, -1)] = fluid[ax(a, -1)]
        M.append(m)
    return M

def divergence(F):
    """Sum of outgoing normal velocities per cell, m/s (divide by the cell size for 1/s)."""
    return sum(np.diff(F[a], axis=a) for a in range(3))

def refine(F, fluid):
    """Split each cell in 2x2x2. Normal velocity is linear inside a cell (Raviart-Thomas), so div stays the same."""
    r = lambda q, axes: q if not axes else r(np.repeat(q, 2, axes[0]), axes[1:])
    out = []
    for a in range(3):
        n = F[a].shape[a]; shp = list(F[a].shape); shp[a] = 2 * n - 1; f = np.zeros(shp)
        f[ax(a, slice(None, None, 2))] = F[a]
        f[ax(a, slice(1, None, 2))] = 0.5 * (F[a][ax(a, slice(None, -1))] + F[a][ax(a, slice(1, None))])
        out.append(r(f, [b for b in range(3) if b != a]))
    return out, r(fluid, [0, 1, 2])

def coarsen(F, fluid):
    """Merge 2x2x2 cells and average the face velocities: exact in volume flow. A coarse cell is fluid if >= half is."""
    nz, ny, nx = (n // 2 * 2 for n in fluid.shape); fl = fluid[:nz, :ny, :nx]
    b = fl.reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).sum((1, 3, 5)) >= 4; out = []
    for a in range(3):
        n = [nz, ny, nx]; n[a] += 1; q = F[a][:n[0], :n[1], :n[2]][ax(a, slice(None, None, 2))]
        for c in range(3):
            if c != a:
                s = list(q.shape); s[c:c + 1] = [s[c] // 2, 2]; q = q.reshape(s).mean(c + 1)
        out.append(q)
    for a, m in enumerate(open_masks(b)): out[a] = out[a] * m
    return out, b
