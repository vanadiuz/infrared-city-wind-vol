"""L5: independent verification. Tries to break the heat solver and the wind data, and says so when it does.

    python -m heatvol.checks                      all checks on `twobox`     -> results/checks/report.json
    python -m heatvol.checks --case twobox base   more cases in one report
    python -m heatvol.checks --mutate             planted bugs               -> results/checks/mutations.json

Every row: id, value, op, threshold, reason, status (pass | fail | not-run), kind, provenance, note.
kind `gate` = our code must pass it. kind `watch` = a property of an external model or of the chosen assumptions:
it is reported and never repaired here. Missing data gives `not-run`, never `pass`.
Exact solutions, power sums and the second solver below use their own constants and formulas on purpose:
a constant taken from the code under test cannot reveal that it is wrong there.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import gzip
import importlib
import json
import math
import os
import platform
import struct
import sys
import time
import warnings

import numpy as np

from . import paths
from .types import HeatInputs, WindField

RCP = 1206.0                     # J/(m3 K), typed in again on purpose
SITE = 256.0                     # m
CENTRE = 128.0                   # m, mirror and rotation axis (NOT the middle of the 260 m wide field)
PROV = ("real", "model", "mocked")
SOLVER_MODULES = ("grid", "project", "transport", "closure")


class NotRun(Exception):
    """Input or interface is missing. The check is reported as not-run."""


# ------------------------------------------------------------------------------------------------ code under test
class Solver:
    """The heat solver under test. `auto` takes heatvol.transport and falls back to design/ref/B, and says which."""

    def __init__(self, which="auto"):
        which = os.environ.get("HEATVOL_SOLVER", which)
        self.mod, self.name = {}, None
        if which in ("auto", "heatvol"):
            try:
                self.mod = {m: importlib.import_module(f"heatvol.{m}") for m in SOLVER_MODULES}
                self.name = "heatvol"
            except ModuleNotFoundError:
                if which == "heatvol":
                    raise
        if self.name is None:
            sys.path.insert(0, str(paths.REPO / "design/ref/B"))
            self.mod = {m: importlib.import_module(m) for m in SOLVER_MODULES}
            self.name = "design/ref/B (stand-in, lane L4 not on disk)"

    def solve(self, wind, inputs, K, **kw):
        return self.mod["transport"].solve(wind, inputs, K, **kw)

    def faces(self, wind):
        """Face velocities the solver really uses: [w, v, u] arrays, the fluid mask, info."""
        return self.mod["project"].from_wind(wind)

    def part(self, module, name):
        try:
            return getattr(self.mod[module], name)
        except AttributeError as e:
            raise NotRun(f"{module}.{name} does not exist in {self.name}") from e


# ------------------------------------------------------------------------------------------------ report rows
class Report:
    def __init__(self, solver=None, quiet=False):
        self.rows, self.solver, self.quiet = [], solver, quiet

    def check(self, cid, title, kind, fn, op, threshold, reason, provenance="mocked", unit="1", note=""):
        """fn() returns a value or (value, detail). NotRun -> not-run. Any other exception -> fail, with its text."""
        assert provenance in PROV and kind in ("gate", "watch") and op in ("<", ">")
        value = detail = None
        t = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got = fn()
            value, detail = got if isinstance(got, tuple) else (got, None)
            value = float(value)
            status = "pass" if np.isfinite(value) and (value < threshold if op == "<" else value > threshold) else "fail"
        except NotRun as e:
            status, note = "not-run", f"{note + '; ' if note else ''}{e}"
        except Exception as e:                                          # a crash is a finding, not a pass
            status, note = "fail", f"{note + '; ' if note else ''}raised {type(e).__name__}: {str(e)[:200]}"
        if value is not None and not np.isfinite(value):
            value = None
        self.rows.append(dict(id=cid, title=title, kind=kind, value=value, unit=unit, op=op, threshold=threshold,
                              reason=reason, status=status, provenance=provenance, note=note, detail=detail,
                              seconds=round(time.time() - t, 2)))
        if not self.quiet:
            shown = "      -" if value is None else f"{value:10.3g}"
            print(f"{status:8s}{kind:6s}{cid:22s}{shown} {op} {threshold:<8g}{title}{'  [' + note + ']' if note else ''}",
                  flush=True)

    def status(self):
        return {r["id"]: r["status"] for r in self.rows}


# ------------------------------------------------------------------------------------------------ synthetic cases
def wind_of(u, v, w, h, direction=270, u_ref=5.0):
    return WindField(u, v, w, h, (np.arange(u.shape[0]) + 0.5) * h, direction, u_ref, "synthetic")


def no_walls(shape):
    return {k: np.zeros(shape) for k in ("xm", "xp", "ym", "yp")}


PROVENANCE = dict(q_ground="mocked", q_roof="mocked", q_wall="mocked", t_air="mocked")


def plate_exact(x, z, L, H, U, K, q0, modes=20000):
    """Exact T' for uniform wind U over ground with flux q0 sin^2(pi x / L), closed at z = H.
    Same boundary conditions as the solver: total flux 0 at the inlet, dT/dx = 0 at the outlet. Cosine series in z,
    each mode solves U X' - K X'' + K k^2 X = c q(x)/(rho cp H) with two exponentials."""
    a, g0, T = 2 * np.pi / L, q0 / (2 * RCP * H), np.zeros((len(z), len(x)))
    for block in np.array_split(np.arange(modes), 20):
        k = block * np.pi / H
        g = g0 * np.where(block == 0, 1.0, 2.0)
        root = np.sqrt(U * U + 4 * K * K * k * k)
        rp, rm = (U + root) / (2 * K), -2 * K * k * k / (U + root)
        G = K * (a * a + k * k)
        A = -g / (G + U * U * a * a / G)
        B = U * a * A / G
        with np.errstate(divide="ignore", invalid="ignore"):
            const = np.where(block == 0, 0.0, g / (K * k * k))
        lin = np.where(block == 0, g / U, 0.0)
        # C1 exp(rm x) + C2 exp(rp (x - L)): the two boundary conditions
        X0, dX0, dXL = const + A, lin + B * a, lin + B * a
        m11, m12 = U - K * rm, (U - K * rp) * np.exp(-rp * L)
        m21, m22 = rm * np.exp(rm * L), rp
        b1, b2 = -(U * X0 - K * dX0), -dXL
        det = m11 * m22 - m12 * m21
        C1, C2 = (b1 * m22 - m12 * b2) / det, (m11 * b2 - m21 * b1) / det
        X = (C1[:, None] * np.exp(rm[:, None] * x) + C2[:, None] * np.exp(rp[:, None] * (x - L)) + const[:, None]
             + lin[:, None] * x + A[:, None] * np.cos(a * x) + B[:, None] * np.sin(a * x))
        with np.errstate(all="ignore"):                                 # numpy on macOS raises false flags in matmul
            T += np.cos(np.outer(z, k)) @ X
    if not np.isfinite(T).all():
        raise ArithmeticError("the exact solution is not finite")
    return T


def plate_error(sut, h, L=100.0, H=60.0, U=2.0, K=5.0, q0=200.0, **kw):
    nx, nz = int(round(L / h)), int(round(H / h))
    one = np.ones((nz, 3, nx))
    e = np.arange(nx + 1) * h
    prim = 0.5 * (e - L / (2 * np.pi) * np.sin(2 * np.pi * e / L))               # integral of sin^2
    q = q0 * np.diff(prim) / h
    inp = HeatInputs(np.tile(q, (3, 1)), np.zeros((3, nx)), no_walls(one.shape), 30.0, PROVENANCE)
    T = sut.solve(wind_of(U * one, 0 * one, 0 * one, h, u_ref=U), inp, K, **kw).T
    ex = plate_exact((np.arange(nx) + 0.5) * h, (np.arange(nz) + 0.5) * h, L, H, U, K, q0)
    return float(np.sqrt(np.mean((T[:, 1] - ex) ** 2)) / np.sqrt(np.mean(ex ** 2))), float(T[0, 1].mean() / ex[0].mean())


def plate_order(sut, hs=(5.0, 2.5, 1.25), **kw):
    e = [plate_error(sut, h, **kw) for h in hs]
    o = [math.log2(e[i][0] / e[i + 1][0]) for i in range(len(e) - 1)]
    return o[-1], dict(cell_m=list(hs), rel_l2=[q[0] for q in e], street_level_ratio=[q[1] for q in e], order=o)


def downwash_error(sut, h=2.5, L=100.0, H=60.0, a=0.1, K=5.0, q0=200.0):
    """Air comes down on a hot plate and leaves sideways: u = a (x - L/2), w = -a z.
    Exact: T(z) = q/(rho cp K) * integral_z^H exp(-a s^2 / 2K) ds. The only exact solution here that needs w."""
    from scipy.special import erf
    nx, nz = int(L / h), int(H / h)
    x, z = (np.arange(nx) + 0.5) * h, (np.arange(nz) + 0.5) * h
    u = np.broadcast_to(a * (x - L / 2), (nz, 3, nx)).copy()
    w = np.broadcast_to((-a * z)[:, None, None], (nz, 3, nx)).copy()
    inp = HeatInputs(np.full((3, nx), q0), np.zeros((3, nx)), no_walls(u.shape), 30.0, PROVENANCE)
    T = sut.solve(wind_of(u, 0 * u, w, h), inp, K).T[:, 1, nx // 4: 3 * nx // 4].mean(1)
    c = math.sqrt(a / (2 * K))
    ex = q0 / (RCP * K) * math.sqrt(math.pi) / (2 * c) * (erf(c * H) - erf(c * z))
    return float(np.abs(T - ex).max() / ex.max()), dict(numeric=T[:4].tolist(), exact=ex[:4].tolist())


BOX = dict(k=4, y=(7, 12), x=(8, 14))            # solid cells of the synthetic box; not square, not centred
FLUX = dict(ground=100.0, roof=200.0, xm=50.0, xp=80.0, ym=110.0, yp=140.0)


def box_case(h=5.0, shape=(12, 20, 24), U=3.0, V=1.0, W=0.2):
    """One block in an oblique wind. Raw field: uniform, cut out at the solid. The solver has to project it."""
    s = np.zeros(shape, bool)
    s[: BOX["k"], slice(*BOX["y"]), slice(*BOX["x"])] = True
    f = lambda q: np.where(s, np.nan, q * np.ones(shape))
    return wind_of(f(U), f(V), f(W), h, 252, 3.2), s


def box_inputs(s, flux=FLUX, only=None):
    """Fluxes placed by hand, cell by cell, without any mask function of the solver."""
    on = lambda n: flux[n] if only in (None, n) else 0.0
    nz, ny, nx = s.shape
    k, (y0, y1), (x0, x1) = BOX["k"], BOX["y"], BOX["x"]
    qw = no_walls(s.shape)
    qw["xm"][:k, y0:y1, x0 - 1], qw["xp"][:k, y0:y1, x1] = on("xm"), on("xp")
    qw["ym"][:k, y0 - 1, x0:x1], qw["yp"][:k, y1, x0:x1] = on("ym"), on("yp")
    foot = s[0]
    return HeatInputs(np.where(foot, 0.0, on("ground")), np.where(foot, on("roof"), 0.0), qw, 30.0, PROVENANCE)


WALL_SIDE = dict(xm=(0, 0, 1), xp=(0, 0, -1), ym=(0, 1, 0), yp=(0, -1, 0))     # air cell -> building, by outward normal


def wrong_keys(inputs, fluid):
    """Share of the wall heat on air cells that have no building on the side the key names."""
    s = np.pad(~fluid, 1)
    core = (slice(1, -1),) * 3
    bad = total = 0.0
    for k, step in WALL_SIDE.items():
        q = np.abs(np.nan_to_num(inputs.q_wall[k]))
        n = min(len(q), len(fluid))
        has = np.roll(s, [-i for i in step], (0, 1, 2))[core]
        total += q[:n].sum()
        bad += q[:n][~(has & fluid)[:n]].sum()
    if not total:
        raise NotRun("no wall heat in these inputs")
    return float(bad / total)


def box_power(h=5.0, shape=(12, 20, 24), only=None):
    """Heating power in W from the size of the box, with pencil and paper."""
    k, ly, lx = BOX["k"] * h, (BOX["y"][1] - BOX["y"][0]) * h, (BOX["x"][1] - BOX["x"][0]) * h
    area = dict(ground=shape[1] * h * shape[2] * h - lx * ly, roof=lx * ly, xm=ly * k, xp=ly * k, ym=lx * k, yp=lx * k)
    return sum(FLUX[n] * area[n] for n in area if only in (None, n))


def heat_out(sut, wind, T):
    """W leaving through the open sides, from T' and the face wind. Does not use the solver's own budget."""
    F, fl, _ = sut.faces(wind)
    t = np.where(fl, np.nan_to_num(T), 0.0)
    out = (np.maximum(F[0][-1], 0) * t[-1]).sum()
    out += (np.maximum(F[1][:, -1], 0) * t[:, -1]).sum() + (np.maximum(-F[1][:, 0], 0) * t[:, 0]).sum()
    out += (np.maximum(F[2][:, :, -1], 0) * t[:, :, -1]).sum() + (np.maximum(-F[2][:, :, 0], 0) * t[:, :, 0]).sum()
    return float(out * wind.cell ** 2 * RCP)


def box_budget(sut):
    """Largest error of (heat out)/(power by hand) over: all sources together, then each surface alone."""
    w, s = box_case()
    d = {}
    for only in (None, *FLUX):
        r = sut.solve(w, box_inputs(s, only=only), 2.0)
        d[only or "all"] = heat_out(sut, w, r.T) / box_power(only=only) - 1
    return max(map(abs, d.values())), d


def box_hotspot(sut):
    """Heat one surface at a time: the hottest cell must touch that surface. Value = surfaces with a wrong place."""
    w, s = box_case()
    k, (y0, y1), (x0, x1) = BOX["k"], BOX["y"], BOX["x"]
    rule = dict(roof=lambda z, y, x: z == k and y0 <= y < y1 and x0 <= x < x1,
                xm=lambda z, y, x: x == x0 - 1 and z < k and y0 <= y < y1, xp=lambda z, y, x: x == x1 and z < k and y0 <= y < y1,
                ym=lambda z, y, x: y == y0 - 1 and z < k and x0 <= x < x1, yp=lambda z, y, x: y == y1 and z < k and x0 <= x < x1)
    d = {}
    for n, ok in rule.items():
        T = sut.solve(w, box_inputs(s, only=n), 0.5).T
        at = [int(i) for i in np.unravel_index(np.nanargmax(T), T.shape)]
        d[n] = dict(hottest_zyx=at, ok=bool(ok(*at)))
    g = box_inputs(s, only="ground")                                    # one hot ground tile, off the diagonal
    q = np.zeros_like(g.q_ground)
    q[3, 17] = 500.0
    g.q_ground = q
    T = sut.solve(w, g, 0.5).T
    at = [int(i) for i in np.unravel_index(np.nanargmax(T), T.shape)]
    d["ground_tile"] = dict(hottest_zyx=at, ok=at == [0, 3, 17])
    return sum(not v["ok"] for v in d.values()), d


def second_solver(F, fluid, h, K, power):
    """First-order upwind finite volumes, written cell by cell and solved directly. Shares no code with lane L4."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl
    nz, ny, nx = fluid.shape
    num = -np.ones(fluid.shape, int)
    num[fluid] = np.arange(fluid.sum())
    A, b = sp.lil_matrix((fluid.sum(),) * 2), np.zeros(fluid.sum())
    steps = ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))
    for k, j, i in np.argwhere(fluid):
        me = num[k, j, i]
        b[me] = power[k, j, i] / RCP
        for ax, sgn in steps:
            face = [k, j, i]
            face[ax] += sgn > 0
            out = sgn * F[ax][tuple(face)] * h * h                      # m3/s out of this cell
            nb = [k, j, i]
            nb[ax] += sgn
            inside = 0 <= nb[ax] < fluid.shape[ax]
            if inside and not fluid[tuple(nb)]:
                continue
            A[me, me] += max(out, 0.0)
            if inside:
                A[me, num[tuple(nb)]] += min(out, 0.0) - K * h
                A[me, me] += K * h
    T = np.full(fluid.shape, np.nan)
    T[fluid] = sl.spsolve(A.tocsr(), b)
    return T


def twin(sut):
    """Largest difference to the second solver on the block case, first-order scheme."""
    import inspect
    if "scheme" not in inspect.signature(sut.part("transport", "solve")).parameters:
        raise NotRun("solve() has no scheme switch")
    w, s = box_case()
    r = sut.solve(w, box_inputs(s), 2.0, scheme="upwind")
    F, fl, _ = sut.faces(w)
    h, k, (y0, y1), (x0, x1) = w.cell, BOX["k"], BOX["y"], BOX["x"]
    q = np.zeros(s.shape)
    q[0][~s[0]] += FLUX["ground"]
    q[k, y0:y1, x0:x1] += FLUX["roof"]
    q[:k, y0:y1, x0 - 1] += FLUX["xm"]
    q[:k, y0:y1, x1] += FLUX["xp"]
    q[:k, y0 - 1, x0:x1] += FLUX["ym"]
    q[:k, y1, x0:x1] += FLUX["yp"]
    T = second_solver(F, fl, h, 2.0, q * h * h)
    return float(np.nanmax(np.abs(T - r.T)) / np.nanmax(T))


def divergence_left(sut, wind):
    F, fl, _ = sut.faces(wind)
    d = sum(np.diff(F[a], axis=a) for a in range(3))
    into_solid = max(np.abs(F[a][tuple(slice(1, -1) if b == a else slice(None) for b in range(3))]
                            [np.logical_xor(np.take(fl, range(fl.shape[a] - 1), a), np.take(fl, range(1, fl.shape[a]), a))]).max(initial=0)
                     for a in range(3))
    return float(max(np.abs(d[fl]).max(), into_solid, np.abs(F[0][0]).max()))


def turned(wind, inputs, how):
    """Mirror (north-south) or rotate (90 deg counter-clockwise) a scene. Returns scene and the way back for T'."""
    q = inputs.q_wall
    if how == "mirror":
        f = lambda a: a[..., ::-1, :]
        w = WindField(f(wind.u), -f(wind.v), f(wind.w), wind.cell, wind.z, (180 - wind.direction) % 360, wind.u_ref, "synthetic")
        qw = dict(xm=f(q["xm"]), xp=f(q["xp"]), ym=f(q["yp"]), yp=f(q["ym"]))
        back = f
    else:                                                               # (x, y) -> (Y - y, x)
        f = lambda a: np.swapaxes(a, -1, -2)[..., ::-1]
        back = lambda a: np.swapaxes(a[..., ::-1], -1, -2)
        w = WindField(-f(wind.v), f(wind.u), f(wind.w), wind.cell, wind.z, (wind.direction - 90) % 360, wind.u_ref, "synthetic")
        qw = dict(xm=f(q["yp"]), xp=f(q["ym"]), ym=f(q["xm"]), yp=f(q["xp"]))
    return w, HeatInputs(f(inputs.q_ground), f(inputs.q_roof), qw, inputs.t_air, inputs.provenance), back


def invariance(sut, how):
    w, s = box_case()
    inp = box_inputs(s)
    a = sut.solve(w, inp, 2.0).T
    if how in ("mirror", "rot90"):
        w2, i2, back = turned(w, inp, how)
        b = back(sut.solve(w2, i2, 2.0).T)
    elif how == "double_flux":
        i2 = HeatInputs(2 * inp.q_ground, 2 * inp.q_roof, {k: 2 * v for k, v in inp.q_wall.items()}, 30.0, PROVENANCE)
        b = sut.solve(w, i2, 2.0).T / 2
    else:                                                               # wind and K doubled: T' must halve
        w2 = WindField(2 * w.u, 2 * w.v, 2 * w.w, w.cell, w.z, w.direction, 2 * w.u_ref, "synthetic")
        b = sut.solve(w2, inp, 4.0).T * 2
    return float(np.nanmax(np.abs(a - b)) / np.nanmax(a))


def mms_order(sut, scheme, ns=(12, 24)):
    """Manufactured solution in a closed swirl, T' = 0 on all sides. Needs the class Transport(dirichlet=...)."""
    Tr = sut.part("transport", "Transport")
    pi, L, K, err = np.pi, 100.0, 2.0, []
    for n in ns:
        h, c, e = L / n, (np.arange(n) + 0.5) / n, np.arange(n + 1) / n
        s, S, one = np.sin(pi * c), np.sin(pi * e), np.ones((n, n, n))
        d = np.diff(S) * n / pi
        F = [-(d[None, None, :] * S[:, None, None]) * np.ones((1, n, 1)), -(d[None, None, :] * S[None, :, None]) * np.ones((n, 1, 1)),
             (S[None, None, :] * (d[None, :, None] + d[:, None, None])) * np.ones((n, n, 1))]
        x, y, z = c[None, None, :], c[None, :, None], c[:, None, None]
        sn, cs = lambda q: np.sin(pi * q), lambda q: np.cos(pi * q)
        g, g1, g2 = (1 + x / 2) * sn(x), sn(x) / 2 + (1 + x / 2) * pi * cs(x), pi * cs(x) - (1 + x / 2) * pi ** 2 * sn(x)
        u, v, w = sn(x) * (cs(y) + cs(z)), -cs(x) * sn(y), -cs(x) * sn(z)
        T = g * sn(y) * sn(z)
        rhs = (u * g1 * sn(y) * sn(z) + v * g * pi * cs(y) * sn(z) + w * g * sn(y) * pi * cs(z)) / L \
            - K / L ** 2 * (g2 - 2 * pi ** 2 * g) * sn(y) * sn(z)
        N = Tr(F, one.astype(bool), h, K, scheme, dirichlet=0.0).solve(rhs * h ** 3)
        err.append(float(np.sqrt(np.mean((N - T) ** 2))))
    o = [math.log2(err[i] / err[i + 1]) for i in range(len(err) - 1)]
    return o[-1], dict(n=list(ns), l2=err, order=o)


def false_diffusion(sut, U=2.0, K=2.0, h=5.0, n=60, nz=21):
    """Point source, wind at 45 deg to the grid. Growth of the plume width gives the K that really acts."""
    Tr = sut.part("transport", "Transport")
    c = U / math.sqrt(2)
    F = [np.zeros((nz + 1, n, n)), np.full((nz, n + 1, n), c), np.full((nz, n, n + 1), c)]
    S = np.zeros((nz, n, n))
    S[nz // 2, 10, 10] = 1000.0
    P = Tr(F, np.ones(S.shape, bool), h, K).solve(S).sum(0)
    j, i = np.mgrid[:n, :n] - 10
    along, cross = (i + j) * h / math.sqrt(2), (i - j) * h / math.sqrt(2)
    xs = np.array([m * h / math.sqrt(2) for m in range(14, 44)])
    var = [(P * cross ** 2)[np.abs(along - a) < 1e-3].sum() / P[np.abs(along - a) < 1e-3].sum() for a in xs]
    Ke = np.polyfit(xs, var, 1)[0] * U / 2
    return Ke / K - 1, dict(K_physical=K, K_acting=float(Ke), first_order_would_give=K + U * h / 2 / math.sqrt(2))


def heat_checks(R, sut):
    """Case-independent: exact solutions, budgets counted by hand, symmetries, a second solver."""
    ex, by = "exact solution, synthetic wind", "synthetic block"
    R.check("H01.order", "order of accuracy, hot plate, exact solution", "gate", lambda: plate_order(sut), ">", 1.5,
            "scheme is second order in smooth flow; 1.5 leaves room for the limiter and the inlet corner", note=ex)
    R.check("H02.amplitude", "error of T' at 2.5 m cells, hot plate", "gate", lambda: plate_error(sut, 2.5)[0], "<", 0.05,
            "fixes flux units, rho cp, cell area and K at once; well below the K uncertainty of a factor 2", note=ex)
    R.check("H03.downwash", "error of T' under descending air", "gate", lambda: downwash_error(sut), "<", 0.05,
            "same limit as H02; the exact solution needs w with the right sign", note=ex)
    R.check("H04.mms", "order of accuracy in a 3D swirl (manufactured)", "gate", lambda: mms_order(sut, "vanleer"), ">", 1.5,
            "as H01, with all three velocity components", note="uses class Transport")
    R.check("H05.false_diffusion", "extra diffusion at 45 deg, share of K = 2", "gate", lambda: false_diffusion(sut), "<", 0.10,
            "the grid must not add more than a tenth of the smallest K we interpret", note="uses class Transport")
    R.check("H06.second_solver", "max difference to an independent solver", "gate", lambda: twin(sut), "<", 1e-6,
            "same equations, first-order scheme: only linear solver tolerance may remain", note=by)
    R.check("H07.power_by_hand", "heat out against power counted by hand", "gate", lambda: box_budget(sut), "<", 1e-5,
            "conservative scheme; ground, roof and each wall alone, so a lost wall cannot hide", note=by)
    R.check("H08.hot_place", "surfaces whose heat appears in the wrong place", "gate", lambda: box_hotspot(sut), "<", 0.5,
            "the hottest cell touches the only heated surface", unit="count", note=by)
    w, s = box_case()
    R.check("H09.divergence", "largest leftover divergence or flow into a wall", "gate", lambda: divergence_left(sut, w), "<", 1e-6,
            "leftover divergence acts as a false heat source; 1e-6 m/s is far below 0.1 % of the wind", unit="m/s", note=by)
    for i, (how, why) in enumerate((("mirror", "mirrored scene"), ("rot90", "scene turned by 90 deg"), ("double_flux", "linear in the flux"),
                                    ("double_wind_and_K", "T' halves when wind and K double"))):
        R.check(f"H1{i}.{how}", why, "gate", lambda how=how: invariance(sut, how), "<", 1e-5,
                "a property of the equations, so only solver tolerance may remain", note=by)

    def positive():
        T = sut.solve(w, box_inputs(s), 0.5).T
        return max(0.0, -float(np.nanmin(T)) / float(np.nanmax(T)))
    R.check("H14.positivity", "most negative T' over largest T'", "gate", positive, "<", 1e-6,
            "heating only and cool inflow: T' cannot fall below zero", note=by)

    def claims():
        r = sut.solve(w, box_inputs(s), 2.0)
        return abs(r.budget - heat_out(sut, w, r.T) / box_power())
    R.check("H15.budget_claim", "solver's own budget minus ours", "gate", claims, "<", 1e-5, "the number quoted in the report must be true", note=by)

    def ri():
        r = sut.solve(w, box_inputs(s), 2.0)
        m = r.meta.get("richardson_bulk")
        if not m or not {"dT_K", "H_m", "U_ms"} <= set(m):
            raise NotRun("meta has no richardson_bulk with dT_K, H_m, U_ms")
        low = (w.z < 4 * w.cell)[:, None, None] & ~s                     # the block is 4 cells high
        sp = np.sqrt(w.u ** 2 + w.v ** 2 + w.w ** 2)
        mine = 9.81 / 300.0 * r.T[low].mean() * 4 * w.cell / np.mean(sp[low] ** 2)
        return abs(r.richardson / mine - 1), dict(solver=m, ours=float(mine))
    R.check("H16.richardson", "Richardson number against our own from T' and wind", "gate", ri, "<", 1e-2, "g/T0 T' H / U^2, contract decision 5", note=by)

    def labels():
        p = sut.solve(w, box_inputs(s), 2.0).meta.get("power_W")
        if not p or "wall_xm" not in p:
            raise NotRun("meta has no power_W per wall")
        e = {k: p["wall_" + k if k in WALL_SIDE else k] / box_power(only=k) - 1 for k in FLUX}
        return max(map(abs, e.values())), e
    R.check("H17.wall_labels", "power reported per surface against power by hand", "gate", labels, "<", 1e-9,
            "xm = wall that looks west (contract 12). T' cannot reveal an exchanged name, only this can", note=by)
    R.check("H18.input_labels", "share of wall heat under a wrong wall key", "gate", lambda: wrong_keys(box_inputs(s), ~s), "<", 1e-9,
            "each key must have a building on the side it names", note=by)


# ------------------------------------------------------------------------------------------------ wind on disk
def decode_all(case, direction, tier="full"):
    """Own reader of ir-field3d/1. All levels, ratios U/U_ref."""
    p = paths.RESULTS / case / "wind" / f"field3d_{direction:03d}{'.lo' if tier == 'lo' else ''}.bin.gz"
    if not p.exists():
        raise NotRun(f"no {p.relative_to(paths.ROOT)}")
    b = gzip.open(p).read()
    n = struct.unpack_from("<I", b, 8)[0]
    h = json.loads(b[12:12 + n])
    raw = np.frombuffer(b[12 + n:], "<u2" if h["dtype"] == "uint16-le" else "u1").reshape(h["nz"], 3, h["ny"], h["nx"])
    v = (raw.astype(float) - h["offset"]) * h["scale"]
    v[raw == h["invalid"]] = np.nan
    return h, {q: v[:, i] for i, q in enumerate(h["quantities"])}


def load(case, direction, u_ref=5.0):
    """The wind as every other lane sees it: through the loader of lane L2."""
    if not (paths.RESULTS / case / "wind" / f"field3d_{direction:03d}.bin.gz").exists():
        raise NotRun(f"no 3D field for {case}, {direction} deg")
    from .field3d import load_wind
    return load_wind(case, direction, u_ref)


def directions(case):
    d = paths.RESULTS / case / "wind"
    return sorted(int(p.name[8:-7]) for p in d.glob("field3d_*.bin.gz") if ".lo." not in p.name) if d.exists() else []


def run_speed(case, direction):
    """10 m speed of the run: ground and slice grids are stored at that speed, the 3D field as a ratio."""
    p = paths.RESULTS / case / "wind" / "wind.json"
    if not p.exists():
        raise NotRun(f"no wind.json for {case}")
    return float(next(h["u_ref_ms"] for h in json.loads(p.read_text())["hours"] if int(h["bearing"]) == direction))


def plane(case, direction, height, quantity="speed"):
    p = paths.RESULTS / case / "sdk" / f"{'g' if height == '1p75' else 's'}_{height}_{quantity}_{direction:03d}.json"
    if not p.exists():
        raise NotRun(f"no {p.name} for {case}")
    return np.array(json.loads(p.read_text())["output"], float)


def buildings(case):
    p = paths.SITE / f"{case}.json"
    if not p.exists():
        raise NotRun(f"no data/site/{case}.json")
    return json.loads(p.read_text())["buildings"]


def roof_of(mesh, margin, n):
    """Roof height of one building on a 1 m raster. Top faces must look up."""
    top, c1 = np.zeros((n, n)), np.arange(n) + 0.5 - margin
    c = np.asarray(mesh["coordinates"], float).reshape(-1, 3)
    for a, b, d in c[np.asarray(mesh["indices"], int).reshape(-1, 3)]:
        nrm = np.cross(b - a, d - a)
        if nrm[2] <= 1e-9:
            continue
        t = np.array([a, b, d])
        ix = np.where((c1 >= t[:, 0].min()) & (c1 <= t[:, 0].max()))[0]
        iy = np.where((c1 >= t[:, 1].min()) & (c1 <= t[:, 1].max()))[0]
        if not (len(ix) and len(iy)):
            continue
        X, Y = np.meshgrid(c1[ix], c1[iy])
        e = [(q[0] - p[0]) * (Y - p[1]) - (q[1] - p[1]) * (X - p[0]) for p, q in ((a, b), (b, d), (d, a))]
        hit = np.minimum(np.minimum(e[0], e[1]), e[2]) >= 0
        h = a[2] - (nrm[0] * (X - a[0]) + nrm[1] * (Y - a[1])) / nrm[2]
        box = np.ix_(iy, ix)
        top[box] = np.where(hit, np.maximum(top[box], h), top[box])
    return top


def roof_heights(case, margin=10):
    """All buildings of the site file on a 1 m raster, from -margin to SITE + margin + 4."""
    n = int(SITE) + 2 * margin + 4
    top = np.zeros((n, n))
    for m in buildings(case).values():
        top = np.maximum(top, roof_of(m, margin, n))
    return top


MIN_AREA, MIN_HEIGHT, MIN_SOLID = 50.0, 5.0, 0.5       # m2 inside the site, m, share


def occupancy(case, w=None, ground=None):
    """Building by building: which share of its inside is solid? Whole-site overlap cannot see one missing building.
    With `w`: 5 m cells whose centre is at least 1 m inside the building. With `ground`: 1 m map at 1.75 m."""
    from scipy.ndimage import minimum_filter
    n, share, small = int(SITE) + 4, {}, []
    for k, m in buildings(case).items():
        xy = np.asarray(m["coordinates"], float).reshape(-1, 3)
        if xy[:, 0].max() < 0 or xy[:, 1].max() < 0 or xy[:, 0].min() > SITE or xy[:, 1].min() > SITE:
            continue
        top = roof_of(m, 0, n)
        area = float((top[:256, :256] > 0).sum())
        if area < MIN_AREA or top.max() < MIN_HEIGHT:
            continue
        core = minimum_filter(top, 3)
        if ground is not None:
            inside, solid = core[:256, :256] > 2.75, np.isnan(ground)
        else:
            i = (np.arange(w.u.shape[2]) * w.cell + w.cell / 2).astype(int)
            inside, solid = core[np.ix_(i, i)][None] > w.z[:, None, None] + 1, ~w.fluid
        if inside.sum() < 2:
            small.append(k)
            continue
        share[k] = dict(solid=float(solid[inside].mean()), cells=int(inside.sum()), area_m2=area, height_m=float(top.max()))
    if not share:
        raise NotRun("no building of the stated size inside the site")
    bad = {k: v for k, v in share.items() if v["solid"] < MIN_SOLID}
    return len(bad), dict(missing=bad, tested=len(share), too_small_to_test=len(small), lowest_share=min(v["solid"] for v in share.values()),
                          rule=f"at least {MIN_AREA:.0f} m2 inside the site and {MIN_HEIGHT:.0f} m high, less than {MIN_SOLID:.0%} solid")


def open_edges(case):
    """Edges that do not belong to exactly two triangles, per building. `closed` alone (no edge used once) is not enough:
    an edge shared by four triangles passes that test and leaves inside and outside undefined."""
    bad = {}
    for k, m in buildings(case).items():
        c = np.round(np.asarray(m["coordinates"], float).reshape(-1, 3), 3)      # corners closer than 1 mm are one
        _, i = np.unique(c, axis=0, return_inverse=True)                # same place = same corner
        t = i.ravel()[np.asarray(m["indices"], int).reshape(-1, 3)]
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        cnt = np.unique(e, axis=0, return_counts=True)[1]
        flat = int(((t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2]) | (t[:, 2] == t[:, 0])).sum())
        if (cnt != 2).any() or flat:
            bad[k] = dict(collapsed_triangles=flat, edges_used_once=int((cnt == 1).sum()), edges_used_more_than_twice=int((cnt > 2).sum()))
    return len(bad), bad


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def mask_place(case, w, margin=10):
    """Share of cells whose state contradicts the site file, for the site moved by one output cell, minus the same in place.
    The solver snaps EACH wall to its 2 m cells, so any wall may be up to 1 m off: a cell counts only if it is solid
    where no building is within 1 m, or air where everything within 1 m is building. Moving the whole site by 1 m
    is not the same: in the two-box case the slab moved and the tower did not."""
    from scipy.ndimage import maximum_filter, minimum_filter
    have, top = ~w.fluid, roof_heights(case, margin)
    ny, nx = have.shape[1:]
    if (top[margin:-margin, margin:-margin] > w.z[0]).sum() < 100:
        raise NotRun("no building inside the site")
    hi, lo = maximum_filter(top, 3), minimum_filter(top, 3)

    def at(dx, dy):
        i, j = ((np.arange(n) * w.cell + w.cell / 2 - s).astype(int) + margin for n, s in ((nx, dx), (ny, dy)))
        return np.ix_(j, i)

    def wrong(dx, dy, dz=0.0):
        z, k = np.maximum(w.z - dz, 2.5)[:, None, None], at(dx, dy)     # below 2.5 m open ground would count as building
        return float(((have & ~(hi[k][None] > z - 1)) | (~have & (lo[k][None] > z + 1))).sum() / max(have.sum(), 1))
    c = w.cell
    far = {k: wrong(*k) for k in ((c, 0), (-c, 0), (0, c), (0, -c), (0, 0, c), (0, 0, -c))}
    b, here = min(far, key=far.get), wrong(0, 0)
    return far[b] - here, dict(wrong_in_place=here, wrong_if_moved=far[b], moved_by_xyz_m=b, iou_as_filed=iou(have, top[at(0, 0)][None] > w.z[:, None, None]))


def box_mass(w):
    """Net volume flow out of the box over the inflow, from the outermost cells."""
    f = lambda q: np.nan_to_num(q).sum() * w.cell ** 2
    s = dict(west=-f(w.u[:, :, 0]), east=f(w.u[:, :, -1]), south=-f(w.v[:, 0]), north=f(w.v[:, -1]), top=f(w.w[-1]))
    q_in = -sum(min(v, 0.0) for v in s.values())
    return abs(sum(s.values())) / q_in, {k: float(v) for k, v in s.items()}


def cell_mass(w):
    """rms divergence over rms velocity gradient, central differences, only where all neighbours are air."""
    c = 2 * w.cell
    i = slice(1, -1)
    g = [[(q[2:, i, i] - q[:-2, i, i]) / c, (q[i, 2:, i] - q[i, :-2, i]) / c, (q[i, i, 2:] - q[i, i, :-2]) / c] for q in (w.w, w.v, w.u)]
    d = g[0][0] + g[1][1] + g[2][2]
    ok = np.isfinite(sum(sum(r) for r in g))
    return float(np.sqrt(np.mean(d[ok] ** 2)) / np.sqrt(sum(np.mean(q[ok] ** 2) for r in g for q in r))), dict(cells=int(ok.sum()))


def inflow(w):
    """Mean velocity along and across the stated wind on the 10 % of columns furthest upwind, per level."""
    r = math.radians(w.direction)
    ex, ey = -math.sin(r), -math.cos(r)
    ny, nx = w.u.shape[1:]
    X, Y = np.meshgrid(np.arange(nx) - (nx - 1) / 2, np.arange(ny) - (ny - 1) / 2)
    s = X * ex + Y * ey
    m = s <= np.quantile(s, 0.10)
    return np.nanmean((w.u * ex + w.v * ey)[:, m], 1), np.nanmean((-w.u * ey + w.v * ex)[:, m], 1)


def inflow_u10(w, case):
    """Only where air enters over open ground. In a city the edge of the site is already inside the streets."""
    top, m = roof_heights(case), 10
    r = math.radians(w.direction)
    ex, ey = -math.sin(r), -math.cos(r)
    X, Y = np.meshgrid(np.arange(top.shape[1]) - m - CENTRE, np.arange(top.shape[0]) - m - CENTRE)
    if (top[(X * ex + Y * ey) < -0.7 * CENTRE] >= 3).mean() > 0.01:
        high = (w.z > 90) & (w.z <= 125)
        a = float(np.nanmean(inflow(w)[0][high]))
        raise NotRun(f"buildings on the upwind edge, no open inflow in this file (mean wind at 90 to 125 m: {a:.1f} m/s)")
    a, c = inflow(w)
    k = (w.z < 60) & (a > 0)
    if k.sum() < 4:
        return 1.0, dict(along=a[:4].tolist())
    p = np.polyfit(np.log(w.z[k]), np.log(a[k]), 1)
    u10 = math.exp(np.polyval(p, math.log(10.0)))
    return abs(u10 / w.u_ref - 1), dict(u10=u10, power_law_exponent=float(p[0]), along=a.tolist(), across=c.tolist())


def slice_match(case, w, d):
    """3D field at 10 m against the 1 m slice of the same run. Catches units, shifts and mixed-up levels."""
    g = plane(case, d, "10") * w.u_ref / run_speed(case, d)
    sp = np.sqrt(w.u ** 2 + w.v ** 2 + w.w ** 2)
    k = int(np.searchsorted(w.z, 10.0))
    f = (w.z[k] - 10.0) / (w.z[k] - w.z[k - 1])
    s = f * sp[k - 1] + (1 - f) * sp[k]
    i = (np.arange(51) * 5 + 2)
    m = np.nanmean([g[np.ix_(i + a, i + b)] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
    return float(np.nanmean(np.abs(s[:51, :51] - m)) / w.u_ref), dict(mean_3d=float(np.nanmean(s)), mean_slice=float(np.nanmean(m)))


def direction_match(case, w, d):
    """Median angle between (u, v) at 2.5 m and the direction map at 1.75 m of the same run, where air moves."""
    g = plane(case, d, "1p75", "direction")
    i = np.arange(51) * 5 + 2
    a = np.radians(g[np.ix_(i, i)])
    u, v = w.u[0, :51, :51], w.v[0, :51, :51]
    sp = np.hypot(u, v)
    e = np.degrees(np.arccos(np.clip((-np.sin(a) * u - np.cos(a) * v) / sp, -1, 1)))
    e = e[np.isfinite(e) & (sp > 0.2 * w.u_ref)]
    return float(np.median(e)), dict(p90=float(np.percentile(e, 90)), cells=int(e.size))


def lines_match(case, w, d):
    """Regression slope of the 3D w on w read off the streamlines (dz/ds times speed). 1 = same sign and size."""
    p = paths.RESULTS / case / "wind" / f"lines_{d:03d}.json"
    if not p.exists():
        raise NotRun(f"no lines_{d:03d}.json for {case}")
    b = json.loads((paths.RESULTS / case / "wind" / "wind.json").read_text())["bounds"]
    A, B = [], []
    n = w.fluid.shape
    for ln in json.loads(p.read_text())["lines"]:
        q, s = np.array(ln["p"], float), np.array(ln["s"], float)
        if len(q) < 5:
            continue
        x, y, z = (q[:, 0] - b[0]) / (b[2] - b[0]) * SITE, (q[:, 1] - b[1]) / (b[3] - b[1]) * SITE, q[:, 2]
        wl = (z[4:] - z[:-4]) / 12.0 * s[2:-2] * w.u_ref                 # points sit 3 m apart along the line
        k, j, i = (np.floor(t[2:-2] / w.cell).astype(int) for t in (z, y, x))
        ok = (k >= 0) & (k < n[0]) & (j >= 0) & (j < n[1]) & (i >= 0) & (i < n[2])
        A.append(wl[ok])
        B.append(w.w[k[ok], j[ok], i[ok]])
    A, B = np.concatenate(A), np.concatenate(B)
    ok = np.isfinite(A) & np.isfinite(B) & (np.abs(A) > 0.05 * w.u_ref)
    if ok.sum() < 50:
        raise NotRun("fewer than 50 streamline points with vertical motion")
    return float((A[ok] * B[ok]).sum() / (A[ok] ** 2).sum()), dict(points=int(ok.sum()), correlation=float(np.corrcoef(A[ok], B[ok])[0, 1]))


def loader_match(w, case, d):
    """Loader of lane L2 against the reader in this file."""
    h, q = decode_all(case, d)
    k = np.array(h["levels_m"]) <= 125.0
    if k.sum() != len(w.z):
        return 1.0, dict(levels_loader=len(w.z), levels_here=int(k.sum()))
    e = [np.abs(getattr(w, n) / w.u_ref - q[n][k]) for n in "uvw"]
    masks = all((np.isnan(getattr(w, n)) == np.isnan(q[n][k])).all() for n in "uvw")
    return max(float(np.nanmax(x)) for x in e) if masks else 1.0


def lid(case, d):
    h, q = decode_all(case, d)
    z = np.array(h["levels_m"], float)
    r = math.radians(d)
    m = np.nanmean(q["u"] * -math.sin(r) + q["v"] * -math.cos(r), axis=(1, 2))
    fall = np.where(np.diff(m) < -0.02 * m.max())[0]
    return (float(z[fall[0]]) if len(fall) else float(z[-1])), dict(levels_m=z[-6:].tolist(), mean_ratio=m[-6:].tolist())


def lo_is_copy(case, d):
    hf, f = decode_all(case, d)
    hl, l = decode_all(case, d, "lo")
    k = [hf["levels_m"].index(z) for z in hl["levels_m"]]
    e = {}
    for n in "uvw":
        a = f[n][k]
        a = np.nanmean(np.stack([a[:, i::2, j::2] for i in (0, 1) for j in (0, 1)]), 0)
        e[n] = float(np.nanmean(np.abs(a - l[n])))
    return max(e.values()), e


# ---- symmetry between and inside runs
def grid_flip(q, axis):
    """Value at the mirror point SITE - x of every cell, linear between cells. The field is 260 m wide, the site
    256 m: reversing the array would mirror about 130 m and compare points 4 m apart."""
    q = np.moveaxis(q, axis, -1)
    n = q.shape[-1]
    pos = (SITE - (np.arange(n) + 0.5) * 5.0) / 5.0 - 0.5
    i = np.floor(pos).astype(int)
    f = pos - i
    ok = (i >= 0) & (i + 1 < n)
    out = np.full(q.shape, np.nan)
    out[..., ok] = (1 - f[ok]) * q[..., i[ok]] + f[ok] * q[..., i[ok] + 1]
    return np.moveaxis(out, -1, axis)


def back_to_twobox(w, how):
    """(u, v, w) of the test run seen in the frame of the twobox run."""
    if how == "mirror":                                                 # east-west: x -> 256 - x
        return -grid_flip(w.u, 2), grid_flip(w.v, 2), grid_flip(w.w, 2)
    t = lambda q: grid_flip(np.swapaxes(q, 1, 2), 1)                    # rot90 maps (x, y) to (256 - y, x)
    return t(w.v), -t(w.u), t(w.w)


def spread(a, b, z, u_ref, z_max=30.0):
    """Mean and 95th percentile of the vector difference below z_max, in units of the 10 m speed."""
    k = z <= z_max
    d = np.sqrt(sum((p[k] - q[k]) ** 2 for p, q in zip(a, b))) / u_ref
    d = d[np.isfinite(d)]
    return dict(mean=float(d.mean()), p95=float(np.percentile(d, 95)), cells=int(d.size), z_max=z_max)


def pair(how):
    d = {"mirror": 90, "rot90": 180}[how]
    a, b = load("twobox", 270), load(how, d)
    s = spread((a.u, a.v, a.w), back_to_twobox(b, how), a.z, a.u_ref)
    twice = lambda q: grid_flip(grid_flip(q, 2), 2)
    s["interpolation_alone_mean"] = spread((a.u, a.v, a.w), (twice(a.u), twice(a.v), twice(a.w)), a.z, a.u_ref)["mean"]
    s["speed_maps_1m"] = maps = {}                                      # 256 rows about 128 m: no interpolation needed
    for h in ("1p75", "10", "30"):
        A, B = plane("twobox", 270, h) / run_speed("twobox", 270), plane(how, d, h) / run_speed(how, d)
        e = np.abs(A - (B[:, ::-1] if how == "mirror" else np.rot90(B, 1)))
        maps[h] = dict(mean=float(np.nanmean(e)), p95=float(np.nanpercentile(e, 95)), largest=float(np.nanmax(e)))
    return s["mean"], s


def zone_change(case, a, b, z_max=20.0):
    """Relative change of the mean speed in the named zones of the site, same air cells in both fields."""
    p = paths.SITE / "zones.json"
    if case != "base" or not p.exists():
        return None
    from matplotlib.path import Path
    n, out = a.u.shape[1], {}
    c = (np.arange(n) + 0.5) * a.cell
    X, Y = np.meshgrid(c, c)
    for k, z in json.loads(p.read_text()).items():
        if k in ("square", "courtyard_C2"):
            m = Path(z["ring"]).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(n, n)[None] & (a.z < z_max)[:, None, None] & a.fluid & b.fluid
            va, vb = (float(np.sqrt(f.u ** 2 + f.v ** 2 + f.w ** 2)[m].mean()) for f in (a, b))
            out[k] = dict(change=vb / va - 1, speed_m_s=va, cells=int(m.sum()))
    return out


def repeat(case="base", other=("base-mast", "base-shift", "repeat")):
    for o in other:
        ref = "twobox" if o == "repeat" else case
        ds = [d for d in directions(o) if d in directions(ref)]
        if ds:
            r = {}
            for d in ds:
                a, b = load(ref, d), load(o, d)
                r[d] = spread((a.u, a.v, a.w), (b.u, b.v, b.w), a.z, a.u_ref)
                r[d]["zones"] = zone_change(ref, a, b)
            return max(v["p95"] for v in r.values()), dict(run=o, reference=ref, by_direction=r)
    raise NotRun("no `base-mast`, `base-shift` or `repeat` run on disk")


def zone_repeat(sut=None, case="base", other="base-mast"):
    """Largest change of a courtyard or square mean between two runs of the same buildings. Wind speed, or T' if `sut`.
    T' uses uniform mocked fluxes: only the change counts, not the level."""
    ds = [d for d in directions(other) if d in directions(case)]
    if not ds or not (paths.SITE / "zones.json").exists():
        raise NotRun(f"no `{case}` and `{other}` pair on disk")
    out = {}
    for d in ds:
        a, b = load(case, d), load(other, d)
        if sut:
            f = lambda w: (lambda T: WindField(T, 0 * T, 0 * T, w.cell, w.z, d, w.u_ref, "T' in place of speed"))(np.abs(sut.solve(w, uniform(w.fluid), 2.0).T))
            a, b = f(a), f(b)
        out[d] = {k: v["change"] for k, v in zone_change(case, a, b).items()}
    return max(abs(v) for z in out.values() for v in z.values()), out


def empty_runs():
    ds = directions("empty")
    if not ds:
        raise NotRun("no `empty` run on disk")
    return {d: load("empty", d) for d in ds}


def empty_spread():
    out = {}
    for d, w in empty_runs().items():
        k = w.z <= 30
        out[d] = float(np.nanmax([np.nanpercentile(np.abs(q - np.nanmean(q, (1, 2), keepdims=True))[k], 95) for q in (w.u, w.v, w.w)]) / w.u_ref)
    return max(out.values()), out


def empty_directions():
    ws = empty_runs()
    if len(ws) < 2:
        raise NotRun("`empty` has only one direction")
    p = {d: (inflow(w)[0] / w.u_ref)[w.z <= 30].tolist() for d, w in ws.items()}
    return float(np.ptp(list(p.values()), axis=0).max()), p


def ground_asymmetry(g, u):
    """Mean |g - north-south mirror of g| over u, all open cells of a 1 m map with 256 rows."""
    if g.shape[0] != 256:
        raise NotRun(f"map has {g.shape[0]} rows")
    d = np.abs(g - g[::-1])[np.isfinite(g - g[::-1])] / u
    return float(d.mean()), dict(p95=float(np.percentile(d, 95)), mean_m_s=float(d.mean() * u))


def sdk_map(case, d):
    """Ground wind of the SDK model, m/s, and its file name."""
    p = paths.RESULTS / "twobox_sdk.npy"
    if case == "twobox" and d == 270 and p.exists():
        return np.load(p), p.name
    p = paths.RESULTS / case / "sdk" / f"wind_{d}.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as f:
            m = json.loads(str(f["meta"]))
            if m.get("unit") != "m/s" or abs(m["weather"]["wind"] - run_speed(case, d)) > 1e-9:
                raise NotRun(f"{p.name} is not in m/s at the 10 m speed of the 3D run")
            return np.array(f["grid"], float), p.name
    raise NotRun(f"no SDK wind map for {case}, {d} deg")


def sdk_match(case, d):
    s, name = sdk_map(case, d)
    g, u = plane(case, d, "1p75"), run_speed(case, d)
    if s.shape != g.shape:
        raise NotRun(f"grids differ: {s.shape} and {g.shape}")
    ok = np.isfinite(s) & np.isfinite(g)
    e = s[ok] - g[ok]
    return float(np.corrcoef(s[ok], g[ok])[0, 1]), dict(file=name, bias_m_s=float(e.mean()), mae_m_s=float(np.abs(e).mean()), cells=int(ok.sum()),
                                                         note="both at the 10 m speed of the run; check that the SDK map uses the same", u10=u)


def field_checks(R, case, d, w, extra=True):
    """Checks on one field. `w` comes from the loader, or from a mutation."""
    real, t = "real", f"{case}.{d}"
    R.check(f"W01.loader@{t}", "loader against a second reader", "gate", lambda: loader_match(w, case, d), "<", 5e-5,
            "half of the storage step 1e-4", real)
    R.check(f"W02.place@{t}", "solids fit the site file, not the site moved by one cell", "gate", lambda: mask_place(case, w), ">", 0.02,
            "each wall may sit 1 m off (solver cells of 2 m); a move by one output cell must fit clearly worse", real, note="difference in the share of contradicting cells")
    R.check(f"W03.mass_box@{t}", "net flow through the box over inflow", "watch", lambda: box_mass(w), "<", 0.01, "1 % of the inflow", real)
    R.check(f"W04.mass_cell@{t}", "divergence over velocity gradient", "watch", lambda: cell_mass(w), "<", 0.30,
            "zero for exact data; unrelated components give 0.58, so 0.3 separates a real flow from a scrambled one", real)
    R.check(f"W05.u10@{t}", "inflow at 10 m against the requested speed", "watch", lambda: inflow_u10(w, case), "<", 0.10,
            "speed at 10 m is the input; 10 % allows for buildings close to the edge", real)
    R.check(f"W06.slice10@{t}", "3D field against the 10 m slice", "gate", lambda: slice_match(case, w, d), "<", 0.06,
            "two outputs of one run; 6 % of U10 for 5 m cells against 1 m cells", real)
    R.check(f"W07.direction@{t}", "angle to the direction map at 1.75 m", "gate", lambda: direction_match(case, w, d), "<", 15.0,
            "two outputs of one run, 0.75 m apart in height", real, "deg")
    R.check(f"W08.lines_w@{t}", "w against the slope of the streamlines", "gate", lambda: lines_match(case, w, d), ">", 0.5,
            "a wrong sign gives a negative slope; smoothing by 5 m cells lowers it below 1", real)
    size = f"buildings of {MIN_AREA:.0f} m2 or more and {MIN_HEIGHT:.0f} m or more; half solid separates a snapped wall from a missing house"
    R.check(f"W12.each_building@{t}", "buildings that are mostly air in the 3D field", "gate", lambda: occupancy(case, w=w), "<", 0.5, size, real, "count")
    if extra:
        R.check(f"W13.each_building_1m@{t}", "buildings that are mostly air in the 1 m map at 1.75 m", "gate",
                lambda: occupancy(case, ground=plane(case, d, "1p75")), "<", 0.5, size, real, "count")
        R.check(f"W09.lid@{t}", "height where the mean wind starts to fall", "watch", lambda: lid(case, d), ">", 125.0,
                "levels up to 125 m are used", real, "m")
        R.check(f"W10.lo_is_copy@{t}", "`lo` file against averaged `full`", "watch", lambda: lo_is_copy(case, d), "<", 0.006,
                "8 bit rounding gives 0.005. A pass means `lo` is a rounded copy of `full`: it is no mesh test", real)
        R.check(f"W11.sdk@{t}", "correlation SDK wind with 3D wind at 1.75 m", "watch", lambda: sdk_match(case, d), ">", 0.7,
                "half of the variance shared; neither model is the truth", "model")


# (below = average, above = snapshot, where from). NOT blind limits: when they were written on 2026-12-24 the gust / speed ratios, the mirror
# difference of the whole site, the streaks of design/B/10 and the base / base-mast difference above 40 m had been seen. They are judgement.
SNAPSHOT = dict(
    mirror_wake=(0.05, 0.15, "mean vector difference in the wake, twobox against its mirrored run, over U10. Eddies of a snapshot do not mirror"),
    centreline_v=(0.05, 0.15, "rms side wind on the centre line behind the tower, 30 to 50 m high, over U10. A mean wake has none, shed vortices alternate"),
    upwind_streaks=(0.03, 0.12, "spread of u across the inflow below 20 m over its mean. Natural turbulence has 0.15 to 0.25 near the ground"),
    aloft_two_grids=(0.05, 0.20, "rms vector difference base / base-mast 40 to 120 m high over local speed. Two turbulent snapshots would not agree"),
    gust_floor=(None, None, "lowest 1 % of gust / speed. If speed were one moment, some places would be at their own peak and the ratio near 1"))


def snapshot_evidence():
    """Average or snapshot? Evidence from stored data only. The project treats the field as a snapshot in any case (contract 16).
    Value: votes for snapshot minus votes for average."""
    a, m = load("twobox", 270), load("mirror", 90)
    U, x, y, z = a.u_ref, (np.arange(52) + 0.5) * 5, (np.arange(52) + 0.5) * 5, a.z
    b = back_to_twobox(m, "mirror")
    d = np.sqrt((a.u - b[0]) ** 2 + (a.v - b[1]) ** 2 + (a.w - b[2]) ** 2) / U
    low, wake, lane = z < 60, (x > 145) & (x < 250), (y > 95) & (y < 160)
    open_ = (y < 60) | (y > 200)
    pick = lambda q, k, j, i: q[np.ix_(k, j, i)]
    e = dict(mirror_wake=float(np.nanmean(pick(d, low, lane, wake))))
    mid = (z > 30) & (z < 50)
    # rows at 127.5 and 132.5 m; the axis is 128 m
    v = 0.9 * np.nanmean(a.v[np.ix_(mid, [25], x > 145)], 1) + 0.1 * np.nanmean(a.v[np.ix_(mid, [26], x > 145)], 1)
    e["centreline_v"] = float(np.sqrt(np.nanmean(v ** 2)) / U)
    up = a.u[np.ix_(z < 20, np.ones(52, bool), x < 70)]
    e["upwind_streaks"] = float(np.nanmean(np.nanstd(up, 1) / np.nanmean(up, 1)))
    if directions("base") and directions("base-mast"):
        r = []
        for q in directions("base"):
            f, g = load("base", q), load("base-mast", q)
            k = (f.z > 40) & (f.z < 120)
            r.append(np.nanmean(((f.u - g.u) ** 2 + (f.v - g.v) ** 2 + (f.w - g.w) ** 2)[k]) / np.nanmean((f.u ** 2 + f.v ** 2 + f.w ** 2)[k]))
        e["aloft_two_grids"] = float(np.sqrt(np.mean(r)))
    ratio, sd = [], []
    for q in directions("base"):
        with contextlib.suppress(NotRun):
            G, S = plane("base", q, "1p75", "gust"), plane("base", q, "1p75")
            ok = np.isfinite(G) & np.isfinite(S) & (S > 0.5)
            ratio.append((G / np.where(S > 0, S, np.nan))[ok])
            near = ok & (S > 1.0) & (S < 1.05)
            sd.append(float(G[near].std() / G[near].mean()))
    votes = {}
    for k, val in e.items():
        lo, hi, _ = SNAPSHOT[k]
        votes[k] = "average" if val < lo else "snapshot" if val > hi else "undecided"
    if ratio:
        ratio = np.concatenate(ratio)
        e["gust_floor"], e["gust_spread_at_1_m_s"] = float(np.percentile(ratio, 1)), float(np.mean(sd))
        e["gust_share_below_1p1"] = float((ratio < 1.1).mean())
        votes["gust_floor"] = "average" if e["gust_floor"] > 1.2 else "undecided"
    # reported without a vote
    e["mirror_open_flow"] = float(np.nanmean(pick(d, low, open_, wake)))
    e["mirror_upwind"] = float(np.nanmean(pick(d, low, np.ones(52, bool), x < 100)))
    vf = grid_flip(a.v, 1)
    e["twobox_wake_v_not_antisymmetric"] = float(np.nanmean(np.abs(pick(a.v + vf, low, lane, wake))) / np.nanmean(np.abs(pick(a.v - vf, low, lane, wake))))
    e["centreline_v_sign_changes"] = int(max((np.diff(np.sign(r[np.isfinite(r)])) != 0).sum() for r in v))
    e["residual_divergence"] = cell_mass(a)[0]
    score = sum(q == "snapshot" for q in votes.values()) - sum(q == "average" for q in votes.values())
    verdict = "points to snapshot" if score >= 2 else "points to average" if score <= -2 else "undecided"
    return score, dict(verdict=verdict, votes=votes, evidence=e, limits={k: dict(average_below=v[0], snapshot_above=v[1], what=v[2]) for k, v in SNAPSHOT.items()},
                       no_vote="divergence is zero for a snapshot and for an average of incompressible flow alike, so it cannot decide. "
                               "A solver without inflow turbulence can also give a steady flow, where both are the same.",
                       limits_are_judgement="set after part of the numbers had been seen (gust ratio, whole-site mirror difference, streaks, base / base-mast aloft)",
                       gust_caveat="gust above speed everywhere fits a mean plus a peak from a time series, but also a gust made from one field and a turbulence model",
                       rule="contract 16 stays: we treat the field as a snapshot, because the API does not say")


def run_checks(R, sut=None):
    """Checks that compare runs."""
    why = "smallest difference between two designs that counts in design/B/10 (13 %). Above it, that limit is too low"
    R.check("W27.zone_wind_repeat", "mean speed of square and courtyard, same buildings, other solver grid", "watch", zone_repeat, "<", 0.13, why, "real")
    R.check("S01.snapshot_or_average", "evidence: votes for snapshot minus votes for average", "watch", snapshot_evidence, ">", -1.5,
            "a fail means that the evidence speaks AGAINST a snapshot by two votes or more; the owner's rule stays and the limits say so", "real", "votes")
    if sut:
        R.check("W28.zone_heat_repeat", "mean T' of square and courtyard, same buildings, other solver grid", "watch", lambda: zone_repeat(sut), "<", 0.13, why,
                note="uniform mocked fluxes, K = 2")
    R.check("W20.mirror_run", "twobox against its mirrored run", "watch", lambda: pair("mirror"), "<", 0.08,
            "decision limit of the run plan, mean below 30 m over U10", "real")
    R.check("W21.rot90_run", "twobox against its rotated run", "watch", lambda: pair("rot90"), "<", 0.08, "as W20", "real")
    R.check("W22.empty_spread", "spread of the wind on the empty site, p95 below 30 m", "watch", empty_spread, "<", 0.05,
            "no building, so any structure is solver noise; decision limit of the run plan", "real")
    R.check("W23.empty_directions", "inflow profile between directions", "watch", empty_directions, "<", 0.05, "decision limit of the run plan", "real")
    R.check("W24.repeat", "same site on a shifted solver grid (base-mast), p95 below 30 m", "watch", repeat, "<", 0.15,
            "above this no variant effect of 0.15 U10 could be resolved", "real")
    R.check("W25.asymmetry_3d", "3D ground map, twobox, north against south", "watch",
            lambda: ground_asymmetry(plane("twobox", 270, "1p75"), run_speed("twobox", 270)), "<", 0.05, "one twentieth of U10", "real")
    R.check("W26.asymmetry_sdk", "SDK ground map, twobox, north against south", "watch",
            lambda: ground_asymmetry(sdk_map("twobox", 270)[0], 5.0), "<", 0.05, "as W25", "model")


# ------------------------------------------------------------------------------------------------ heat on a real wind
def uniform(fluid, g=200.0, r=200.0, wall=100.0):
    """MOCKED: the same flux on all ground, roof and wall faces."""
    s, q = ~fluid, no_walls(fluid.shape)
    q["xm"][:, :, :-1], q["xp"][:, :, 1:] = wall * s[:, :, 1:], wall * s[:, :, :-1]
    q["ym"][:, :-1], q["yp"][:, 1:] = wall * s[:, 1:], wall * s[:, :-1]
    q = {k: np.where(fluid, v, 0.0) for k, v in q.items()}
    return HeatInputs(np.where(fluid[0], g, 0.0), np.where(s.any(0), r, 0.0), q, 30.0, dict(PROVENANCE))


def coarse(w):
    """Field on 10 m cells: mean over the air in 2 x 2 x 2 cells. Solid if more than half is solid."""
    nz, ny, nx = (n // 2 for n in w.u.shape)
    b = lambda q: q[: 2 * nz, : 2 * ny, : 2 * nx].reshape(nz, 2, ny, 2, nx, 2).transpose(0, 2, 4, 1, 3, 5).reshape(nz, ny, nx, 8)
    air = b(w.fluid).sum(-1)
    m = lambda q: np.where(air >= 4, b(np.nan_to_num(q)).sum(-1) / 8, np.nan)              # solid part carries no flow
    return WindField(m(w.u), m(w.v), m(w.w), 2 * w.cell, w.z[: 2 * nz].reshape(nz, 2).mean(1), w.direction, w.u_ref, "real, averaged to 10 m")


def below(T, w, z=20.0):
    return float(np.nanmean(T[w.z < z]))


def case_heat_checks(R, sut, case, d, w, full=True):
    t, res = f"{case}.{d}", {}
    note = "3D wind real, fluxes and K mocked"

    def base(K=2.0):
        if K not in res:
            res[K] = sut.solve(w, uniform(w.fluid), K)
        return res[K]

    def real(K=2.0):
        """With the fluxes of lane L3 where they exist, else uniform. For the statements about K and Richardson."""
        if ("L3", K) not in res:
            try:
                q, src = l3_inputs(case, w), "fluxes of lane L3"
            except NotRun:
                q, src = uniform(w.fluid), "uniform mocked fluxes"
            res["L3", K] = sut.solve(w, q, K), src
        return res["L3", K][0]

    def tell(d):
        return {**d, "inputs": res["L3", 2.0][1]}

    def power():
        q = uniform(w.fluid)
        return (q.q_ground.sum() + q.q_roof.sum() + sum(v.sum() for v in q.q_wall.values())) * w.cell ** 2

    def change():
        _, _, i = sut.faces(w)
        if "change_relative" not in i:
            raise NotRun("projection reports no change_relative")
        return i["change_relative"]
    R.check(f"C01.budget@{t}", "heat out against our power sum", "gate", lambda: abs(heat_out(sut, w, base().T) / power() - 1), "<", 1e-5,
            "steady state: what goes in must come out. WEAK evidence: see budget_alone in mutations.json", note=note)
    R.check(f"C02.positivity@{t}", "most negative T' over largest T'", "gate", lambda: max(0.0, -float(np.nanmin(base().T) / np.nanmax(base().T))), "<", 1e-6,
            "heating only", note=note)
    R.check(f"C03.divergence@{t}", "largest leftover divergence", "gate", lambda: divergence_left(sut, w), "<", 1e-6, "as H09", "real", "m/s")
    R.check(f"C04.projection@{t}", "change of the wind by the projection, rms", "watch", change, "<", 0.03,
            "a wrong mask, axis or sign breaks continuity and shows up here", "real")
    if not full:
        return
    R.check(f"C13.delivered@{t}", "delivered T' file: heat out against the power of lane L3's inputs", "gate", lambda: delivered_budget(sut, case, d), "<", 1e-4,
            "file is stored in single precision; both sums are ours", note="T' mocked: h, K, ground and roof flux are assumptions")
    R.check(f"C05.cells_5_10@{t}", "T' cell by cell below 20 m, 10 m against 5 m cells", "watch", lambda: coarse_heat(sut, w, base()), "<", 0.20,
            "for a first-order error the 5 m result is off by about this much; above 20 % quote only differences", note=note)
    R.check(f"C06.K_1_to_5@{t}", "T' below 20 m, K = 1 over K = 5, minus 1", "watch",
            lambda: (below(real(1.0).T, w) / below(real(5.0).T, w) - 1, tell({str(K): below(real(K).T, w) for K in (2.0, 1.0, 5.0)})), "<", 0.5,
            "K is assumed; a larger spread means K decides the answer", note=note)
    R.check(f"C07.richardson@{t}", "bulk Richardson number", "watch",
            lambda: (real().richardson, tell(real().meta.get("richardson_bulk") or {})), "<", 0.1,
            "passive heat is a fair assumption below 0.1; the lee pocket can be worse", note=note)
    R.check(f"C09.pocket_Ri@{t}", "Richardson number of the warmest sheltered pocket", "watch", lambda: (lambda v: (v[0], tell(v[1])))(pocket(real().T, w)), "<", 0.1,
            "same limit as C07: here the passive assumption fails first (contract 13)", note=note)
    R.check(f"C10.own_projection@{t}", "solver's face wind against our own projection", "gate", lambda: projection_twin(sut, w), "<", 1e-6 * w.u_ref,
            "the nearest divergence-free wind is unique, so only solver tolerance may remain", "real", "m/s")
    R.check(f"C11.projection_local@{t}", "largest change of one face by the projection, over U10", "watch",
            lambda: projection_change(w), "<", 0.10, "above this, air flow at that face comes from our correction, not from the 3D solver", "real")
    R.check(f"C12.input_keys@{t}", "share of wall heat of lane L3 under a wrong wall key", "gate", lambda: l3_keys(case, w), "<", 1e-9, "as H18", "model")
    if case == "twobox":
        R.check(f"C08.T_asymmetry@{t}", "T' north against south, symmetric layout, below 20 m", "watch", lambda: t_asym(base().T, w), "<", 0.15,
                "wind noise carried into T': the noise floor for heat statements", note=note)


def coarse_heat(sut, w, r5):
    c = coarse(w)
    q5, q10 = uniform(w.fluid), uniform(c.fluid)
    p = lambda q, h: (q.q_ground.sum() + q.q_roof.sum() + sum(v.sum() for v in q.q_wall.values())) * h * h
    T10 = sut.solve(c, q10, 2.0).T
    a, b = below(r5.T, w), below(T10, c)
    ratio = p(q10, c.cell) / p(q5, w.cell)
    T, f = np.nan_to_num(r5.T)[:4, :52, :52], w.fluid[:4, :52, :52]
    b8 = lambda q: q.reshape(2, 2, 26, 2, 26, 2).sum((1, 3, 5))
    with np.errstate(divide="ignore", invalid="ignore"):
        fine = np.where(b8(f) > 0, b8(T) / b8(f), np.nan)
    local = float(np.nanmean(np.abs(fine - T10[:2])) / a)
    return local, dict(T_5m=a, T_10m=b, mean_changes_by=b / a - 1, power_ratio=ratio, mean_change_at_equal_power=b / a / ratio - 1)


def pocket(T, w, n=4):
    """Boxes of 20 m (4 cells), at least half air, below 20 m: the one with the warmest air. H = 20 m, U = rms speed."""
    from scipy.ndimage import uniform_filter
    air = w.fluid[:n].sum(0).astype(float)
    sp2 = np.nan_to_num(w.u ** 2 + w.v ** 2 + w.w ** 2)[:n].sum(0)
    m = lambda q: uniform_filter(q, n, mode="constant")[2:-2, 2:-2]
    frac = m(air) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(frac >= 0.5, m(np.nan_to_num(T)[:n].sum(0)) / m(air), -1.0)
        U = np.sqrt(m(sp2) / m(air))
    j, i = np.unravel_index(np.argmax(t), t.shape)
    H = n * w.cell
    return float(9.81 / 300 * t[j, i] * H / U[j, i] ** 2), dict(dT_K=float(t[j, i]), U_ms=float(U[j, i]), H_m=H,
                                                               x_m=float((i + 2) * w.cell), y_m=float((j + 2) * w.cell))


_projection = {}


def own_projection(w):
    """Smallest change G - F0 (face means of the raw field) with div G = 0. Written as D G = 0 on a list of faces.
    The outer faces count half in the penalty (weight 2), which is what the solver under test does as well."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl
    if id(w) in _projection and _projection[id(w)][0] is w:
        return _projection[id(w)][1]
    from scipy.ndimage import label
    lab, _ = label(w.fluid)
    rim = np.unique(np.concatenate([lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    fl = np.isin(lab, rim[rim > 0])                                     # closed pockets have no through-flow
    N, idx = fl.size, np.arange(fl.size).reshape(fl.shape)
    out = []
    for a, q in enumerate((w.w, w.v, w.u)):
        A, Q, f = np.moveaxis(idx, a, 0), np.moveaxis(np.nan_to_num(q), a, 0), np.moveaxis(fl, a, 0)
        m = f[:-1] & f[1:]
        n = int(m.sum())
        out.append((A[:-1][m], A[1:][m], (Q[:-1][m] + Q[1:][m]) / 2, np.ones(n), np.full(n, a)))
        for e in ((-1,) if a == 0 else (0, -1)):
            m = f[e]
            o, none = A[e][m], np.full(int(m.sum()), -1)
            out.append((o if e else none, none if e else o, Q[e][m], none * -2.0, none * 0 + a))
    lo, hi, val, wt, axis = (np.concatenate(c) for c in zip(*out))
    j = np.arange(len(lo))
    D = sp.csr_matrix((np.r_[np.ones((lo >= 0).sum()), -np.ones((hi >= 0).sum())], (np.r_[lo[lo >= 0], hi[hi >= 0]], np.r_[j[lo >= 0], j[hi >= 0]])), (N, len(lo)))
    phi, bad = sl.cg(D @ sp.diags(wt) @ D.T + sp.diags((~fl).ravel().astype(float)), D @ val, rtol=1e-11, maxiter=5000)
    if bad:
        raise RuntimeError("our own projection did not converge")
    r = dict(fluid=fl, lo=lo, hi=hi, axis=axis, raw=val, new=val - wt * (D.T @ phi))
    _projection.clear()
    _projection[id(w)] = (w, r)
    return r


def projection_twin(sut, w):
    F, _, _ = sut.faces(w)
    p, e = own_projection(w), []
    for a in range(3):
        m = (p["axis"] == a) & (p["lo"] >= 0) & (p["hi"] >= 0)
        c = list(np.unravel_index(p["lo"][m], w.fluid.shape))
        c[a] = c[a] + 1
        e.append(float(np.abs(F[a][tuple(c)] - p["new"][m]).max()))
    return max(e), dict(zip("zyx", e))


def projection_change(w):
    """Where and how much the projection changes the wind. From our own projection only."""
    from scipy.ndimage import distance_transform_cdt
    p = own_projection(w)
    d = np.abs(p["new"] - p["raw"])
    near = (distance_transform_cdt(np.pad(w.fluid, 1, constant_values=True), "taxicab")[1:-1, 1:-1, 1:-1] == 1).ravel()
    cell = np.where(p["lo"] >= 0, p["lo"], p["hi"])
    wall = near[cell] | near[np.where(p["hi"] >= 0, p["hi"], cell)]
    t = int(np.argmax(d))
    k, j, i = np.unravel_index(cell[t], w.fluid.shape)
    big = d > 0.1 * w.u_ref
    return float(d[t] / w.u_ref), dict(max_m_s=float(d[t]), raw=float(p["raw"][t]), projected=float(p["new"][t]), axis="zyx"[p["axis"][t]],
                                       at_xyz_m=[float((i + .5) * w.cell), float((j + .5) * w.cell), float(w.z[k])], faces=int(d.size), faces_above_10pct=int(big.sum()),
                                       of_these_next_to_a_wall=float(wall[big].mean()) if big.any() else None, p99_m_s=float(np.percentile(d, 99)))


def delivered_budget(sut, case, d):
    """Heat out of the delivered T' file, by our own sum, over the net power in lane L3's inputs, by our own sum."""
    p = paths.RESULTS / case / "heat" / f"T_{d}.npz"
    if not p.exists():
        raise NotRun(f"no {p.name} for {case}")
    with np.load(p, allow_pickle=False) as f:
        m, T = json.loads(str(f["meta"])), f["T"].astype(float)
        w = WindField(*(f[q].astype(float) for q in "uvw"), float(f["cell"]), f["z"], d, m.get("u_ref", 5.0), "file")
    if not str(m.get("inputs_from")).startswith("walls.build") or m.get("exchange"):
        raise NotRun("file was not made from fixed fluxes of walls.build_inputs")
    q = l3_inputs(case, w)
    n = len(w.z)
    P = (np.nansum(q.q_ground) + np.nansum(q.q_roof) + sum(np.nansum(v[:n]) for v in q.q_wall.values())) * w.cell ** 2
    return abs(heat_out(sut, w, T) / P - 1), dict(net_power_MW=P / 1e6, solver_says_MW=m.get("power_net_W", float("nan")) / 1e6)


def l3_keys(case, w):
    return wrong_keys(l3_inputs(case, w), w.fluid)


def l3_inputs(case, w):
    try:
        build = importlib.import_module("heatvol.walls").build_inputs
    except (ModuleNotFoundError, AttributeError) as e:
        raise NotRun("heatvol.walls.build_inputs does not exist") from e
    import inspect
    par = inspect.signature(build).parameters
    f = paths.WEATHER / "choice.json"
    if not f.exists():
        raise NotRun("no hour chosen in data/weather/choice.json")
    try:
        q = build(case, json.loads(f.read_text())["main_hour"], **{k: v for k, v in dict(direction=w.direction, u_ref=w.u_ref).items() if k in par})
    except FileNotFoundError as e:
        raise NotRun(f"inputs of {case} incomplete: {e}") from e
    return q


def t_asym(T, w):
    k = w.z < 20
    e = np.abs(T - grid_flip(T, 1))[k]
    e = e[np.isfinite(e)]
    m = below(T, w)
    return float(e.mean() / m), dict(mean_K=float(e.mean()), p95_K=float(np.percentile(e, 95)), T_mean_K=m)


def extremes_wrong(case, f, T, d, m):
    """Shaded walls can be cooler than the air. Transport cannot create an extreme: the coldest air (if below the
    inflow) must touch a cooling surface and the warmest a heating one."""
    w = WindField(f["u"].astype(float), f["v"].astype(float), f["w"].astype(float), float(f["cell"]), f["z"], d, m.get("u_ref", 5.0), "file")
    q, n = l3_inputs(case, w), len(w.z)
    lo, hi = (np.unravel_index(g(T), T.shape) for g in (np.nanargmin, np.nanargmax))
    solid = ~w.fluid

    def flux(c):
        k, j, i = c
        v = [float(np.nan_to_num(a[:n][c])) for a in q.q_wall.values()]
        v += [float(q.q_ground[j, i])] if k == 0 else [float(q.q_roof[j, i])] if solid[k - 1, j, i] else []
        return v
    e = [] if min(flux(lo)) < 0 else [f"coldest air ({T[lo]:.3f} K) touches no cooling surface"]
    return e + ([] if max(flux(hi)) > 0 else ["warmest air touches no heating surface"])


def mesh_checks(R, case):
    R.check(f"G01.edges@{case}", "buildings with a collapsed triangle or an edge not shared by exactly two", "gate", lambda: open_edges(case), "<", 0.5,
            "inside and outside are only defined for such a mesh; the 3D solver dropped one building without a message", "real", "count")


def file_checks(R, case):
    """Audit of T_<dir>.npz as delivered by lane L4."""
    fs = sorted((paths.RESULTS / case / "heat").glob("T_*.npz"))
    main = [p for p in fs if "__" not in p.stem]

    def audit():
        if not main:
            raise NotRun(f"no results/{case}/heat/T_<dir>.npz")
        bad = {}
        for p in main:
            with np.load(p, allow_pickle=False) as f:
                miss = {"T", "z", "cell", "u", "v", "w", "meta"} - set(f.files)
                e = [f"missing {sorted(miss)}"] if miss else []
                if not miss:
                    m = json.loads(str(f["meta"]))
                    T, u = f["T"], f["u"]
                    e += [] if abs(m.get("budget", 9) - 1) < 1e-4 else [f"budget {m.get('budget')}"]
                    e += [] if "richardson" in m else ["no richardson"]
                    low = float(np.nanmin(T))
                    if min(m.get("power_W", {"": 0.0}).values()) >= 0:
                        e += [] if low > -1e-4 * np.nanmax(T) else ["negative T' without any cooling"]
                    elif low < 0:
                        e += extremes_wrong(case, f, T, int(p.stem[2:]), m)
                    e += [] if T.shape == u.shape and not (np.isfinite(T) & ~np.isfinite(u)).any() else ["T' inside a solid"]
                    e += [] if f["z"].max() <= 125 else ["levels above 125 m"]
                    pv = m.get("provenance", {})
                    pv = pv if isinstance(pv, dict) else {"T": pv}
                    e += [] if pv and set(pv.values()) <= set(PROV) else [f"provenance {pv}"]
            if e:
                bad[p.name] = e
        return len(bad), dict(files=[p.name for p in main], problems=bad)
    R.check(f"F01.heat_files@{case}", "delivered T' files with a problem", "gate", audit, "<", 0.5,
            "budget, sign, mask, height, provenance and Richardson number are part of the format", unit="count")


# ------------------------------------------------------------------------------------------------ noise floor
def noise_floor(rows):
    """Collected from the finished rows. Only sources that ran are listed; the rest stays visible as not-run."""
    src = {"W20.mirror_run": "mirrored run", "W21.rot90_run": "rotated run", "W22.empty_spread": "empty site (p95)", "W24.repeat": "same site, other solver grid: base-mast (p95)",
           "W25.asymmetry_3d": "3D ground map, inside one run", "W26.asymmetry_sdk": "SDK ground map, inside one run"}
    by = {r["id"]: r for r in rows}
    items = {i: dict(what=t, status="not-run" if by[i]["value"] is None else "measured", value_over_U10=by[i]["value"], detail=by[i]["detail"]) for i, t in src.items() if i in by}
    got = [v["value_over_U10"] for k, v in items.items() if v["value_over_U10"] is not None and "sdk" not in k and k not in ("W22.empty_spread", "W24.repeat")]
    got += [q["mean"] for q in (((items.get("W24.repeat") or {}).get("detail") or {}).get("by_direction") or {}).values()]       # W22 and W24 are p95
    p95 = [v["detail"]["p95"] for k, v in items.items() if v["value_over_U10"] is not None and "sdk" not in k and "p95" in (v["detail"] or {})]
    p95 += [items[k]["value_over_U10"] for k in ("W22.empty_spread", "W24.repeat") if k in items and items[k]["value_over_U10"] is not None]
    T = [r for r in rows if r["id"].startswith("C08") and r["value"] is not None]
    zones = {k: by[i]["detail"] for k, i in (("wind", "W27.zone_wind_repeat"), ("heat", "W28.zone_heat_repeat")) if i in by and by[i]["detail"]}
    return dict(zone_change_same_buildings=zones, wind_3d_mean_over_U10=max(got, default=None), wind_3d_p95_over_U10=max(p95, default=None), T_relative_below_20m=T[0]["value"] if T else None,
                between_runs=any(items.get(k, {}).get("status") == "measured" for k in ("W20.mirror_run", "W21.rot90_run", "W24.repeat")), sources=items,
                rot90_is_identical_within_0p002_U10=(lambda m: bool(m) and max(v["largest"] for v in m.values()) < 0.002)(((items.get("W21.rot90_run") or {}).get("detail") or {}).get("speed_maps_1m")),
                note="Largest value over the sources that ran. The 3D numbers are vector differences and contain interpolation. If rot90 is identical (a few cells differ by up to 0.0008), "
                     "it shows a deterministic solver in a wind-aligned frame, not low noise; the mirror pair is then the informative test. "
                     "Sensitivity to where walls fall on the solver mesh is what W24 measures (base-mast; includes the wake of the thin mast).")


def run(cases=("twobox",), sut=None, quiet=False):
    t = time.time()
    sut = sut or Solver()
    R = Report(sut, quiet)
    heat_checks(R, sut)
    run_checks(R, sut)
    for case in cases:
        ds = directions(case)
        if not ds:
            R.check(f"W00.field@{case}", "3D field on disk", "gate", lambda: load(case, 0), ">", 0, "nothing to check without it", "real")
        first = 140 if 140 in ds else (ds or [0])[0]                    # 140 deg is the wind of the main hour
        for d in ds:
            w = load(case, d)
            field_checks(R, case, d, w)
            case_heat_checks(R, sut, case, d, w, full=d == first)
        mesh_checks(R, case)
        file_checks(R, case)
    lost = {}
    for r in R.rows:                                                    # a field with a missing building is not this case
        if r["id"].startswith(("W12", "W13")) and r["status"] == "fail" and r["detail"]:
            lost.setdefault(r["id"].split("@")[1].split(".")[0], set()).update(r["detail"]["missing"])
    for r in R.rows:
        c = r["id"].split("@")[1].split(".")[0] if "@" in r["id"] else None
        r["superseded"] = c in lost
        if c in lost:
            r["note"] = (r["note"] + "; " if r["note"] else "") + f"SUPERSEDED: the 3D run lacks {', '.join(sorted(lost[c]))}"
    n = {s: sum(r["status"] == s for r in R.rows) for s in ("pass", "fail", "not-run")}
    gates = [r for r in R.rows if r["kind"] == "gate"]
    return dict(schema="heatvol-checks/2", generated=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                solver=sut.name, cases=list(cases), superseded_cases={k: sorted(v) for k, v in lost.items()}, python=platform.python_version(), numpy=np.__version__, seconds=round(time.time() - t, 1), counts=n,
                gates_failed=[r["id"] for r in gates if r["status"] == "fail"], gates_not_run=[r["id"] for r in gates if r["status"] == "not-run"],
                gates_passed=all(r["status"] == "pass" for r in gates), noise_floor=noise_floor(R.rows), rows=R.rows)


# ------------------------------------------------------------------------------------------------ planted bugs
@contextlib.contextmanager
def patched(obj, name, new):
    old = getattr(obj, name)
    setattr(obj, name, new)
    try:
        yield
    finally:
        setattr(obj, name, old)


def solver_bugs(sut):
    """name -> context manager that plants the bug in the live solver modules."""
    T, P = sut.mod["transport"], sut.mod["project"]
    src, init, lim, out, prj, solve = T.source, T.Transport.__init__, T.Transport.limiter, T.Transport.outflow, P.project, T.solve

    def source(change):
        def f(fluid, inputs, cell):
            S = {k: v.copy() for k, v in src(fluid, inputs, cell).items()}
            change(S)
            return S
        return patched(T, "source", f)

    def begin(change):
        def f(self, F, fluid, cell, K, *a, **k):
            init(self, *change(F, fluid, cell, K), *a, **k)
        return patched(T.Transport, "__init__", f)

    def result(change):
        def f(*a, **k):
            r = solve(*a, **k)
            change(r)
            return r
        return patched(T, "solve", f)

    def up(S, key):
        S[key] = np.roll(S[key], 1, 0)

    def swap(S):
        S["wall_xm"], S["wall_xp"] = np.roll(S["wall_xp"], -(BOX["x"][1] - BOX["x"][0] + 1), 2), np.roll(S["wall_xm"], BOX["x"][1] - BOX["x"][0] + 1, 2)

    scale = lambda q, *names: (lambda S: [S.update({n: S[n] * q}) for n in names])
    walls = ("wall_xm", "wall_xp", "wall_ym", "wall_yp")
    return {
        "sign of w flipped in the transport step": lambda: begin(lambda F, fl, c, K: ([-F[0], F[1], F[2]], fl, c, K)),
        "u and v swapped in the transport step": lambda: begin(lambda F, fl, c, K: ([F[0], np.pad(F[2][:, :, :-1], ((0, 0), (0, 1), (0, 0)), mode="edge"), np.pad(F[1][:, :-1], ((0, 0), (0, 0), (0, 1)), mode="edge")], fl, c, K)),
        "heat of all walls lost": lambda: source(scale(0.0, *walls)),
        "heat of the west walls lost": lambda: source(scale(0.0, "wall_xm")),
        "heat of the walls 1 % too small": lambda: source(scale(0.99, *walls)),
        "west and east wall heat exchanged": lambda: source(swap),
        "wall keys exchanged, west with east only": lambda: walls_swapped(T, ("xm", "xp")),
        "wall keys exchanged, all four": lambda: walls_swapped(T, ("xm", "xp"), ("ym", "yp")),
        "roof heat one level too high": lambda: source(lambda S: up(S, "roof")),
        "ground heat map transposed (x and y)": lambda: source(lambda S: S.update(ground=transposed(S["ground"]))),
        "ground heat doubled": lambda: source(scale(2.0, "ground")),
        "rho cp without the density (1005)": lambda: patched(T, "RHO_CP", 1005.0),
        "flux not multiplied by the cell area": lambda: source(lambda S: [S.update({k: v / 25.0}) for k, v in S.items()]),
        "K halved": lambda: begin(lambda F, fl, c, K: (F, fl, c, np.asarray(K) / 2)),
        "K 3 % too large": lambda: begin(lambda F, fl, c, K: (F, fl, c, np.asarray(K) * 1.03)),
        "projection skipped": lambda: patched(P, "project", lambda F, fl, *a, **k: (F, dict(prj(F, fl, *a, **k)[1]))),
        "limiter off (silent first order)": lambda: patched(T.Transport, "limiter", lambda s, t: np.zeros(len(s.p))),
        "3 % of the outflow missing in the budget": lambda: patched(T.Transport, "outflow", lambda s, t: 0.97 * out(s, t)),
        "T' shifted by one cell in x": lambda: result(lambda r: setattr(r, "T", np.roll(r.T, 1, 2))),
        "Richardson number without the height": lambda: result(lambda r: setattr(r, "richardson", r.richardson / r.meta.get("ri_height", 20.0))),
    }


@contextlib.contextmanager
def walls_swapped(T, *pairs):
    old = dict(T.WALLS)
    for a, b in pairs:
        T.WALLS[a], T.WALLS[b] = old[b], old[a]
    try:
        yield
    finally:
        T.WALLS.update(old)


def transposed(g):
    """Swap x and y of the ground heat on the common square, keep the total."""
    out, n = g.copy(), min(g.shape[1:])
    out[0, :n, :n] = g[0, :n, :n].T
    return out


def wind_bugs(w):
    """name -> wrong field, as a bug in a loader or in a frame conversion would give it."""
    f = lambda u, v, ww, z=w.z: WindField(u, v, ww, w.cell, z, w.direction, w.u_ref, w.source)
    r = lambda q, n, ax: np.concatenate([np.take(q, [0] * n, ax), np.take(q, range(q.shape[ax] - n), ax)], ax)
    t = lambda q: np.swapaxes(q, 1, 2)
    half = lambda q: 0.5 * (q + r(q, 1, 2))
    return {
        "sign of w flipped": f(w.u, w.v, -w.w), "u and v swapped": f(w.v, w.u, w.w), "sign of v flipped": f(w.u, -w.v, w.w),
        "wind blows to instead of from": f(-w.u, -w.v, w.w), "array read as [z, x, y]": f(t(w.u), t(w.v), t(w.w)),
        "rows read from the north": f(w.u[:, ::-1], w.v[:, ::-1], w.w[:, ::-1]),
        "rows from the north, v turned as well": f(w.u[:, ::-1], -w.v[:, ::-1], w.w[:, ::-1]),
        "ratio not multiplied by the 10 m speed": f(w.u / w.u_ref, w.v / w.u_ref, w.w / w.u_ref),
        "speed in km/h": f(3.6 * w.u, 3.6 * w.v, 3.6 * w.w), "field shifted by one cell in x": f(r(w.u, 1, 2), r(w.v, 1, 2), r(w.w, 1, 2)),
        "field shifted by half a cell in x": f(half(w.u), half(w.v), half(w.w)),
        "field one level too high": f(r(w.u, 1, 0), r(w.v, 1, 0), r(w.w, 1, 0)), "w one level too high": f(w.u, w.v, np.where(w.fluid, r(w.w, 1, 0), np.nan)),
        "wind 2 % too fast": f(1.02 * w.u, 1.02 * w.v, 1.02 * w.w)}


def remove_building(case, w, area=(150.0, 450.0)):
    """The field as if the solver had dropped one ordinary house: its cells become calm air. Returns (field, id).
    Calm air is the hardest version to see, because it leaves all the wind around the house as it was."""
    from scipy.ndimage import minimum_filter
    n, i = int(SITE) + 4, (np.arange(w.u.shape[2]) * w.cell + w.cell / 2).astype(int)
    found = []
    for k, m in buildings(case).items():
        top = roof_of(m, 0, n)
        a = float((top[:256, :256] > 0).sum())
        inside = top[np.ix_(i, i)][None] > w.z[:, None, None]
        core = minimum_filter(top, 3)[np.ix_(i, i)][None] > w.z[:, None, None] + 1
        if a >= MIN_AREA and core.sum() >= 2 and (~w.fluid)[core].mean() > 0.9:
            found.append((not area[0] <= a <= area[1], abs(a - 300.0), k, inside))
    if not found:
        raise NotRun("no building to remove")
    _, _, k, inside = min(found, key=lambda q: q[:3])
    f = lambda q: np.where(inside & ~w.fluid, 0.0, q)
    return WindField(f(w.u), f(w.v), f(w.w), w.cell, w.z, w.direction, w.u_ref, w.source), k


def mutate(cases=("twobox",), sut=None, quiet=False, solver_too=True):
    """Plant one bug at a time. `caught_by` lists checks that passed before and fail now.
    W01 compares two readers and would flag any change of the array, so it is left out of the verdict and named apart."""
    t0 = time.time()
    sut = sut or Solver()
    w, s = box_case()
    low = lambda q: q[:16]                                              # 80 m box: faster, same operators
    R = Report(sut, True)
    heat_checks(R, sut)
    control = R.status()
    probe = sut.solve(w, box_inputs(s), 2.0)
    rows = []

    def add(group, name, before, rep, effect):
        after = rep.status()
        hit = [i for i in before if before[i] == "pass" and after.get(i) == "fail"]
        crash = [r["id"] for r in rep.rows if "raised" in r["note"] and before.get(r["id"]) == "pass"]
        by = [i for i in hit if not i.startswith("W01")]
        state = "caught" if by else ("no-effect" if effect == 0 else "survived")
        rows.append(dict(group=group, mutation=name, status=state, caught_by=by, of_which_crashed=crash, caught_by_second_reader=any(i.startswith("W01") for i in hit),
                         effect_on_probe=effect))
        if not quiet:
            print(f"{state:10s}{group:8s}{name:44s} effect {effect:8.2g}  {', '.join(by) or '-'}", flush=True)

    for name, plant in (solver_bugs(sut) if solver_too else {}).items():
        rep = Report(sut, True)
        with plant():
            try:
                r = sut.solve(w, box_inputs(s), 2.0)
            except Exception:                                           # the solver's own guard stops the run
                r = None
            own = None if r is None else float(r.budget)
            effect = 1.0 if r is None else max(float(np.nanmax(np.abs(r.T - probe.T)) / np.nanmax(probe.T)), abs(r.budget - probe.budget), abs(r.richardson / probe.richardson - 1))
            heat_checks(rep, sut)
        add("solver", name, control, rep, 0.0 if effect < 1e-9 else effect)
        rows[-1]["budget_the_solver_reports"] = own

    def wind_suite(x, case, d):
        rep = Report(sut, True)
        field_checks(rep, case, d, x, extra=False)
        x = WindField(low(x.u), low(x.v), low(x.w), x.cell, x.z[:16], x.direction, x.u_ref, x.source)
        case_heat_checks(rep, sut, case, d, x, full=False)
        return rep
    before_all = {}
    for case in cases:
        if not directions(case):
            continue
        d = directions(case)[0]
        real = load(case, d)
        before = wind_suite(real, case, d).status()
        before_all.update(before)
        gone, which = remove_building(case, real)
        for name, x in {**wind_bugs(real), "one building missing": gone}.items():
            effect = max(float(np.nanmax(np.abs(np.nan_to_num(getattr(x, q)) - np.nan_to_num(getattr(real, q))))) for q in "uvw") / real.u_ref
            effect = max(effect, 1.0 if (x.fluid != real.fluid).any() else 0.0)
            add("wind", name, before, wind_suite(x, case, d), effect)
            rows[-1]["case"] = f"{case}.{d}"
            if x is gone:
                rows[-1]["note"] = f"removed {which}; its cells became calm air"
    # the names of the wall keys at the interface: the same heat in the same cells, handed over under exchanged keys
    good = box_inputs(s)
    q = good.q_wall
    for name, qw in (("input keys exchanged, all four", dict(xm=q["xp"], xp=q["xm"], ym=q["yp"], yp=q["ym"])), ("input keys exchanged, west with east only", dict(q, xm=q["xp"], xp=q["xm"]))):
        rep, bad = Report(sut, True), HeatInputs(good.q_ground, good.q_roof, qw, 30.0, PROVENANCE)
        rep.check("H18.input_labels", "", "gate", lambda: wrong_keys(bad, ~s), "<", 1e-9, "")
        try:
            effect = float(np.nanmax(np.abs(sut.solve(w, bad, 2.0).T - probe.T)) / np.nanmax(probe.T))
            says = "solver accepts it and gives the same T'"
        except Exception as e:
            effect, says = 1.0, f"solver refuses it: {type(e).__name__}"
        add("input", name, {"H18.input_labels": control["H18.input_labels"]}, rep, effect)
        rows[-1]["note"] = says
    n = {k: sum(r["status"] == k for r in rows) for k in ("caught", "survived", "no-effect")}
    idle = [i for i in {**control, **before_all} if not any(i in r["caught_by"] for r in rows)]
    ran = [r for r in rows if r.get("budget_the_solver_reports") is not None]
    alone = [r["mutation"] for r in ran if abs(r["budget_the_solver_reports"] - 1) > 1e-6]
    weak = dict(bugs=len(ran), seen_by_budget_equal_one=len(alone), which=alone, note="how many solver bugs move the solver's own budget away from 1.000")
    return dict(budget_alone=weak, schema="heatvol-mutations/1", generated=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), solver=sut.name,
                cases=list(cases), seconds=round(time.time() - t0, 1), counts=n, control={**control, **before_all},
                survived=[r["mutation"] + (f" ({r['case']})" if "case" in r else "") for r in rows if r["status"] == "survived"], checks_that_never_fired=idle, rows=rows)


def write(name, doc):
    p = paths.ensure(paths.RESULTS / "checks" / name)
    p.write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o), allow_nan=False))
    return p


def main(argv=None):
    a = argparse.ArgumentParser(prog="heatvol.checks", description=__doc__.split("\n")[0])
    a.add_argument("--case", nargs="+", default=["twobox"])
    a.add_argument("--mutate", action="store_true", help="planted bugs instead of the report")
    a.add_argument("--solver", choices=("auto", "heatvol", "ref"), default="auto")
    o = a.parse_args(argv)
    sut = Solver(o.solver)
    print("solver under test:", sut.name)
    if o.mutate:
        doc = mutate(o.case, sut=sut)
        p = write("mutations.json", doc)
        print(doc["counts"], "survived:", doc["survived"], "|", doc["seconds"], "s ->", p)
        return 0
    doc = run(o.case, sut)
    p = write("report.json", doc)
    print(doc["counts"], "gates failed:", doc["gates_failed"], "gates not run:", doc["gates_not_run"], "|", doc["seconds"], "s ->", p)
    return 1 if doc["gates_failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
