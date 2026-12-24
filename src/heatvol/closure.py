"""Eddy diffusivity K [m2/s] in cell centres. Every option here is an ASSUMPTION: the wind API returns no turbulence."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from .types import KAPPA

def fit_log_law(z, u, zmax=60.0):
    """u = (ustar/kappa) ln(z/z0), least squares in ln z. Returns ustar, z0, rms misfit."""
    m = (z <= zmax) & np.isfinite(u); s, c = np.polyfit(np.log(z[m]), u[m], 1)
    return KAPPA * s, float(np.exp(-c / s)), float(np.sqrt(np.mean((np.polyval((s, c), np.log(z[m])) - u[m]) ** 2)))

def inflow_profile(wind):
    """Mean wind component along the wind on the boundary faces where air enters."""
    d = np.deg2rad(wind.direction); ex, ey = -np.sin(d), -np.cos(d); s = wind.u * ex + wind.v * ey
    side = {0: s[:, :, 0], 1: s[:, :, -1], 2: s[:, 0], 3: s[:, -1]}[int(np.argmax([ex, -ex, ey, -ey]))]
    return wind.z, np.nanmean(side, 1)

def wall_distance(fluid, cell):
    """Distance from each fluid centre to the nearest solid face, ground included (staircase geometry)."""
    pad = np.concatenate([np.zeros((1,) + fluid.shape[1:], bool), fluid]); d = ndimage.distance_transform_edt(pad)[1:]
    return np.maximum(d - 0.5, 0.5) * cell * fluid

def strain(wind):
    """|S| = sqrt(2 Sij Sij). One-sided at solids. The no-slip jump at a solid is NOT resolved and is not added."""
    q = [wind.w, wind.v, wind.u]; c = wind.cell; fl = wind.fluid; g = np.zeros((3, 3) + fl.shape)
    for i in range(3):
        for j in range(3):
            f = np.where(fl, np.nan_to_num(q[i]), 0.0); lo = np.zeros_like(f); hi = np.zeros_like(f); n = np.zeros(f.shape)
            a = [slice(None)] * 3; b = a.copy(); a[j] = slice(None, -1); b[j] = slice(1, None); a, b = tuple(a), tuple(b)
            ok = fl[a] & fl[b]; df = (f[b] - f[a]) / c * ok
            lo[b] += df; hi[a] += df; n[b] += ok; n[a] += ok
            g[i, j] = (lo + hi) / np.maximum(n, 1)
    S = 0.5 * (g + g.transpose(1, 0, 2, 3, 4)); return np.sqrt(2 * (S * S).sum((0, 1))) * fl

def diffusivity(wind, kind="constant", K=2.0, pr_t=0.85, l_max=10.0, k_min=0.05, k_max=20.0):
    """constant: K. height: kappa ustar min(z, l_max/kappa)/Pr_t. mixing: l^2 |S| / Pr_t, l = min(kappa d, l_max)."""
    fl = wind.fluid; meta = dict(kind=kind, pr_t=pr_t, label="mocked closure")
    if kind == "constant": return np.where(fl, K, 0.0), meta | dict(K=K)
    if kind == "height":
        us, z0, e = fit_log_law(*inflow_profile(wind)); k = KAPPA * us * np.minimum(wind.z, l_max / KAPPA) / pr_t
        k = np.broadcast_to(k[:, None, None], fl.shape); meta |= dict(ustar=us, z0=z0, fit_rms=e)
    elif kind == "mixing":
        l = np.minimum(KAPPA * wall_distance(fl, wind.cell), l_max); k = l * l * strain(wind) / pr_t
    else: raise ValueError(kind)
    clipped = float(np.mean((k[fl] < k_min) | (k[fl] > k_max))); k = np.clip(k, k_min, k_max)
    return np.where(fl, k, 0.0), meta | dict(clipped=clipped, l_max=l_max, k_min=k_min, k_max=k_max)
