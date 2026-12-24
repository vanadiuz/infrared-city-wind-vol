"""Nearest divergence-free face wind (discrete Helmholtz projection)."""
from __future__ import annotations
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from .grid import ax, open_masks, divergence, face_wind, seal_dead_pockets

def poisson(fluid, W=None):
    """SPD matrix -div(W grad) on fluid cells. phi = 0 half a cell outside each open boundary, no flux at solids.
    W: face weights sigma^2 (list like F). None = 1: smallest change in the least-squares sense."""
    N = fluid.size; idx = np.arange(N).reshape(fluid.shape); P, Q, V = [], [], []; diag = np.zeros(N)
    M = open_masks(fluid)
    for a in range(3):
        m = M[a][ax(a, slice(1, -1))]; P.append(idx[ax(a, slice(None, -1))][m]); Q.append(idx[ax(a, slice(1, None))][m])
        V.append(np.ones(int(m.sum())) if W is None else W[a][ax(a, slice(1, -1))][m])
        for e in (0, -1): diag[idx[ax(a, e)][M[a][ax(a, e)]]] += 2.0 if W is None else 2.0 * W[a][ax(a, e)][M[a][ax(a, e)]]
    p, q = np.concatenate(P), np.concatenate(Q); o = np.concatenate(V)
    diag += np.bincount(p, o, N) + np.bincount(q, o, N) + (~fluid).ravel()
    return sp.coo_matrix((np.r_[-o, -o, diag], (np.r_[p, q, np.arange(N)], np.r_[q, p, np.arange(N)])), (N, N)).tocsr(), M

def correct(F, phi, M, W=None):
    """u <- u - W grad(phi), with the same stencil as poisson()."""
    out = []
    for a in range(3):
        f = F[a].copy(); g = np.diff(phi, axis=a); m = M[a] * (1.0 if W is None else W[a]); i = ax(a, slice(1, -1))
        f[i] -= g * m[i]; f[ax(a, 0)] -= 2 * phi[ax(a, 0)] * m[ax(a, 0)]; f[ax(a, -1)] += 2 * phi[ax(a, -1)] * m[ax(a, -1)]
        out.append(f)
    return out

def project(F, fluid, rtol=1e-10, W=None):
    A, M = poisson(fluid, W); d = divergence(F) * fluid; its = [0]
    dinv = 1.0 / A.diagonal(); J = sl.LinearOperator(A.shape, lambda x: dinv * x)
    phi, info = sl.cg(A, -d.ravel(), rtol=rtol, maxiter=4000, M=J, callback=lambda _: its.__setitem__(0, its[0] + 1))
    if info: raise RuntimeError(f"projection did not converge ({info})")
    G = correct(F, phi.reshape(fluid.shape), M, W); d1 = divergence(G) * fluid
    ch = np.concatenate([(G[a] - F[a])[M[a]] for a in range(3)]); vel = np.concatenate([F[a][M[a]] for a in range(3)])
    rms = lambda q: float(np.sqrt(np.mean(np.square(q))))
    return G, dict(iterations=its[0], div_rms_before=rms(d[fluid]), div_rms_after=rms(d1[fluid]), div_max_after=float(np.abs(d1).max()),
                   change_rms=rms(ch), change_max=float(np.abs(ch).max()), face_velocity_rms=rms(vel),
                   change_relative=rms(ch) / rms(vel), phi_max=float(np.abs(phi).max()))

def from_wind(wind):
    """WindField -> (divergence-free face velocities, fluid mask without dead pockets, report)."""
    fluid, sealed = seal_dead_pockets(wind.fluid); F, fluid = face_wind(wind, fluid); G, info = project(F, fluid)
    info["sealed_cells"] = sealed; return G, fluid, info
