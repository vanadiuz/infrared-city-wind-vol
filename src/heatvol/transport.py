"""Steady transport of the air temperature excess T' on a fixed divergence-free wind.
div(U T) - div(K grad T) = q A / (rho cp V).  Finite volume, cell centres, order z, y, x.
Schemes: "upwind" (first order) and "vanleer" (second order in smooth regions, bounded).
All fluxes here are volume-flow based: face term = (velocity * area) * T, in m3/s * K."""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, sys, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy import ndimage
from .closure import diffusivity
from .grid import ax, light_wells, open_masks
from .project import from_wind
from .types import G, RHO_CP, T0, Z_TOP, HeatInputs, HeatResult, WindField
from . import paths

WALLS = {"xm": (2, 1), "xp": (2, -1), "ym": (1, 1), "yp": (1, -1)}     # key -> axis, step to the solid cell

def wall_mask(fluid, key):
    """Fluid cells whose neighbour behind the wall is solid. Key = outward normal of the wall."""
    a, s = WALLS[key]; m = np.zeros_like(fluid)
    lo, hi = ax(a, slice(None, -1)), ax(a, slice(1, None))
    if s > 0: m[lo] = fluid[lo] & ~fluid[hi]
    else:     m[hi] = fluid[hi] & ~fluid[lo]
    return m

def roof_cells(fluid):
    """Per column: index of the first fluid cell above the highest solid, -1 if the column has no roof."""
    solid = ~fluid; nz = fluid.shape[0]; top = nz - 1 - np.argmax(solid[::-1], axis=0)
    return np.where(solid.any(0) & (top + 1 < nz), top + 1, -1)

FLIP = {"xm": "xp", "xp": "xm", "ym": "yp", "yp": "ym"}
def wall_convention(fluid, q_wall):
    """Two readings of the wall keys exist: the outward normal of the wall (design B, used here) and the face of the air cell
    (L3 draft). They are exact opposites. The heat sits in the same air cells either way, so detect, record, never guess:
    if the flux fits neither reading, it is on the wrong cells and that is an error."""
    miss = lambda name: sum(np.abs(np.nan_to_num(q)[~wall_mask(fluid, name(k))]).sum() for k, q in q_wall.items())
    total = sum(np.abs(np.nan_to_num(q)).sum() for q in q_wall.values()); bad = {"outward_normal": miss(lambda k: k), "air_cell_face": miss(FLIP.get)}
    for n, b in bad.items():
        if b <= 1e-9 * max(total, 1.0): return n
    raise ValueError(f"q_wall puts heat on cells that do not touch such a wall (share {min(bad.values()) / total:.2%})")

def source(fluid, inputs, cell):
    """Split of the heating power into cells, W. Returns {group: array}. Heat that hits no fluid cell is an error."""
    A = cell * cell; S = {}; g = np.zeros(fluid.shape); g[0] = np.nan_to_num(inputs.q_ground) * A
    lost = np.abs(g[0][~fluid[0]]).sum()
    if lost > 0: raise ValueError(f"q_ground has {lost:.0f} W under buildings")
    S["ground"] = g; r = np.zeros(fluid.shape); k = roof_cells(fluid); y, x = np.where(k >= 0)
    q = np.nan_to_num(inputs.q_roof)
    if np.abs(q[k < 0]).sum() > 0: raise ValueError("q_roof is non-zero where there is no roof")
    r[k[y, x], y, x] = q[y, x] * A; S["roof"] = r
    flip = wall_convention(fluid, inputs.q_wall) == "air_cell_face"
    for key in WALLS: S["wall_" + key] = np.nan_to_num(inputs.q_wall[FLIP[key] if flip else key]) * A      # stored by outward normal
    return S

class Transport:
    """Matrix, factorisation and solves for one wind and one K. Many sources can reuse one object."""
    def __init__(self, F, fluid, cell, K, scheme="vanleer", t_in=0.0, dirichlet=None, sink=None, precond="jacobi"):
        self.F, self.fl, self.c, self.scheme, self.t_in, self.dirichlet = F, fluid, cell, scheme, t_in, dirichlet
        N = fluid.size; self.N = N; idx = np.arange(N).reshape(fluid.shape); K = np.broadcast_to(np.asarray(K, float), fluid.shape)
        M = open_masks(fluid); p, q, un, d, uu_p, uu_q = [], [], [], [], [], []; pad = np.full(fluid.shape, -1); pad[fluid] = idx[fluid]
        self.diag_b = np.zeros(N); self.rhs_b = np.zeros(N); B = []
        for a in range(3):
            lo, hi = ax(a, slice(None, -1)), ax(a, slice(1, None)); m = M[a][ax(a, slice(1, -1))]
            p.append(idx[lo][m]); q.append(idx[hi][m]); un.append(F[a][ax(a, slice(1, -1))][m] * cell**2)
            kl, kh = K[lo][m], K[hi][m]; d.append(2 * kl * kh / np.maximum(kl + kh, 1e-30) * cell)      # harmonic mean
            far = np.full(fluid.shape, -1); far[hi] = pad[lo]; uu_p.append(far[lo][m])      # cell behind p
            far = np.full(fluid.shape, -1); far[lo] = pad[hi]; uu_q.append(far[hi][m])      # cell behind q
            for e, s in ((0, -1.0), (-1, 1.0)):
                mb = M[a][ax(a, e)]; b = idx[ax(a, e)][mb]; B.append((b, s * F[a][ax(a, e)][mb] * cell**2))
            if dirichlet is not None:            # verification only: diffusive Dirichlet wall half a cell away, all six sides
                for e in (0, -1):
                    b = idx[ax(a, e)][fluid[ax(a, e)]]; kb = K[ax(a, e)][fluid[ax(a, e)]]
                    np.add.at(self.diag_b, b, 2 * kb * cell); np.add.at(self.rhs_b, b, 2 * kb * cell * dirichlet)
        self.p, self.q, self.un, self.d = map(np.concatenate, (p, q, un, d)); self.uup, self.uuq = map(np.concatenate, (uu_p, uu_q))
        self.b, self.ub = np.concatenate([t[0] for t in B]), np.concatenate([t[1] for t in B])
        self.diag_b += np.bincount(self.b, np.maximum(self.ub, 0), N); self.rhs_b += np.bincount(self.b, np.maximum(-self.ub, 0), N) * t_in
        if sink is not None: self.diag_b += np.asarray(sink, float).ravel()      # optional linear loss, m3/s per cell
        self.solid = (~fluid).ravel().astype(float); self.A0 = self.matrix(np.zeros(len(self.p)))
        d = 1.0 / self.A0.diagonal(); self.pre = sl.LinearOperator((N, N), lambda x: d * x); self.pre_T = self.pre     # Jacobi: 10x cheaper than ILU here
        if precond == "ilu":
            self.ilu = sl.spilu(self.A0.tocsc(), drop_tol=1e-3, fill_factor=10); self.pre = sl.LinearOperator((N, N), self.ilu.solve)
            self.pre_T = sl.LinearOperator((N, N), lambda x: self.ilu.solve(x, "T"))

    def matrix(self, psi):
        """Face value = T_up + psi/2 (T_down - T_up). psi = 0 upwind, 1 central, van Leer in between and up to 2."""
        P, M = np.maximum(self.un, 0), np.minimum(self.un, 0); h = 0.5 * psi
        cp, cq = P * (1 - h) + M * h + self.d, M * (1 - h) + P * h - self.d        # flux p->q = cp Tp + cq Tq
        p, q, N = self.p, self.q, self.N; i = np.arange(N)
        return sp.coo_matrix((np.r_[cp, cq, -cp, -cq, self.diag_b + self.solid], (np.r_[p, p, q, q, i], np.r_[p, q, p, q, i])), (N, N)).tocsr()

    def limiter(self, T):
        """van Leer. Falls back to upwind when the far upwind cell is missing (wall or domain edge)."""
        pos = self.un >= 0; U, D, UU = np.where(pos, self.p, self.q), np.where(pos, self.q, self.p), np.where(pos, self.uup, self.uuq)
        dn = T[D] - T[U]; up = np.where(UU >= 0, T[U] - T[UU], 0.0)
        with np.errstate(divide="ignore", invalid="ignore"): r = np.maximum(np.where(np.abs(dn) > 1e-14, up / dn, 0.0), 0.0)
        return 2 * r / (1 + r)

    def lin(self, A, rhs, x0=None, rtol=1e-10):
        """BiCGSTAB with restarts. A warm start can give a rho breakdown (info -10): restart from the current x, then GMRES."""
        self.its = 0; nb = max(np.linalg.norm(rhs), 1e-300); x = np.zeros_like(rhs) if x0 is None else x0
        def cb(_): self.its += 1
        for k in range(6):
            if np.linalg.norm(rhs - A @ x) <= 1.01 * rtol * nb: return x
            if k < 5: x, info = sl.bicgstab(A, rhs, x0=x, M=self.pre, rtol=rtol, maxiter=2000, callback=cb)
            else:     x, info = sl.gmres(A, rhs, x0=x, M=self.pre, rtol=rtol, restart=40, maxiter=20)
        res = np.linalg.norm(rhs - A @ x) / nb
        if res > 10 * rtol: raise RuntimeError(f"linear solver stopped at a relative residual of {res:.1e}")
        return x

    def solve(self, S, tol=1e-6, maxit=240, relax=0.8):
        """S in m3 K / s per cell. Deferred correction: only the positive upwind matrix A0 is inverted,
        the limited anti-diffusive part goes to the right side. Each iterate conserves heat to the linear tolerance."""
        b = S.ravel() + self.rhs_b; T = self.lin(self.A0, b); self.psi = np.zeros(len(self.p)); self.history = []; self.converged = True
        if self.scheme == "upwind": self.A = self.A0; return T.reshape(self.fl.shape)
        psi_of = (lambda T: np.ones(len(self.p))) if self.scheme == "central" else self.limiter
        for n in range(maxit):
            self.psi = psi_of(T); self.A = self.matrix(self.psi); Tn = self.lin(self.A0, b - (self.A @ T - self.A0 @ T), T)
            e = np.abs(Tn - T).max() / max(np.abs(Tn).max(), 1e-30); T = T + (relax if n < 120 else relax / 2) * (Tn - T); self.history.append(float(e))
            if e < tol: T = Tn; break
        self.converged = self.history[-1] < tol; return T.reshape(self.fl.shape)

    def solve_adjoint(self, W, tol=1e-8, maxit=200, relax=0.8):
        """A^T L = W on the frozen limiter of the last solve(). Then sum(W T) = sum(L S) for every source S."""
        At, A0t = self.A.T.tocsr(), self.A0.T.tocsr(); w = W.ravel(); keep, self.pre = self.pre, self.pre_T
        try:
            L = self.lin(A0t, w)
            for n in range(maxit):
                r = w - At @ L; e = np.linalg.norm(r) / np.linalg.norm(w)
                if e < tol: break
                L = L + relax * self.lin(A0t, r, rtol=1e-4)
            self.adjoint_residual = float(e)
        finally: self.pre = keep
        return L.reshape(self.fl.shape)

    def outflow(self, T):
        """Heat leaving through the open boundary minus heat entering, m3 K / s."""
        return float((np.maximum(self.ub, 0) * T.ravel()[self.b]).sum() + (np.minimum(self.ub, 0)).sum() * self.t_in)

    def numerical_K(self):
        """|u| dx / 2 per face (upwind) and the share left by the limiter, m2/s, with the physical K of the same face."""
        up = 0.5 * np.abs(self.un) / self.c; psi = getattr(self, "psi", 0.0); return up, up * (1 - psi), self.d / self.c

def richardson(T, wind_speed, height):
    """Bulk Ri = g T' H / (T0 U^2). State which T', H and U you used."""
    return G / T0 * T * height / max(wind_speed, 1e-6) ** 2

def mocked_uniform_inputs(fluid, q_ground=200.0, q_roof=200.0, q_wall=100.0, t_air=30.0):
    """MOCKED: the same flux on every ground, roof and wall face. For tests, and until walls.build_inputs has the case."""
    k = roof_cells(fluid)
    return HeatInputs(np.where(fluid[0], q_ground, 0.0), np.where(k >= 0, q_roof, 0.0),
                      {key: np.where(wall_mask(fluid, key), q_wall, 0.0) for key in WALLS}, t_air,
                      dict(q_ground="mocked", q_roof="mocked", q_wall="mocked", t_air="mocked"))

def without_sealed(inputs, sealed, cell):
    """Remove the heat that lands in dead pockets (closed by from_wind). Returns the inputs and the removed power, W."""
    if not sealed.any(): return inputs, 0.0
    A = cell * cell; g = np.nan_to_num(inputs.q_ground); lost = np.abs(g[sealed[0]]).sum() * A; walls = {}
    for key, q in inputs.q_wall.items():
        q = np.nan_to_num(q); lost += np.abs(q[sealed]).sum() * A; walls[key] = np.where(sealed, 0.0, q)
    return dataclasses.replace(inputs, q_ground=np.where(sealed[0], 0.0, g), q_wall=walls), float(lost)

RANK = {"mocked": 0, "model": 1, "real": 2}
def weakest(labels):
    """The weakest input decides the label of the result (contract, decision 3)."""
    bad = [v for v in labels if v not in RANK]
    if bad: raise ValueError(f"unknown provenance label {bad}")
    return min(labels, key=RANK.get)

def bulk_richardson(T, wind, fluid):
    """The one definition of the project. Canopy = fluid cells below H, H = mean building height.
    T' = mean over the canopy, U = rms 3D speed there. The slow quarter uses the same formula on the 25 % slowest cells."""
    hs = (~fluid).sum(0) * wind.cell; H = float(hs[hs > 0].mean()) if (hs > 0).any() else 10.0
    low = fluid.copy(); low[max(1, int(H / wind.cell)):] = False
    s = np.sqrt(sum(np.nan_to_num(q) ** 2 for q in (wind.u, wind.v, wind.w))); slow = low & (s <= np.percentile(s[low], 25))
    def one(m): U, dT = float(np.sqrt(np.mean(s[m] ** 2))), float(T[m].mean()); return dict(Ri=float(richardson(dT, U, H)), dT_K=dT, H_m=H, U_ms=U)
    return one(low), one(slow), low

def pocket_richardson(T, wind, fluid, U_canopy, side=20.0):
    """Contract, decision 13: the warmest sheltered pocket. Pockets are all side x side columns of air from the ground to H,
    H = mean height of the building columns inside the window or within 10 m of it. Sheltered = at least half of the footprint is
    open ground and rms 3D speed below that of the canopy. Same formula as the canopy. Also counts how many pockets exceed 0.1."""
    c = wind.cell; n = int(round(side / c)); g = int(round(10 / c)); hs = (~fluid).sum(0) * c; s2 = sum(np.nan_to_num(q) ** 2 for q in (wind.u, wind.v, wind.w)); P = []
    for j in range(hs.shape[0] - n + 1):
        for i in range(hs.shape[1] - n + 1):
            near = hs[max(0, j - g):j + n + g, max(0, i - g):i + n + g]; near = near[near > 0]
            if not near.size or fluid[0, j:j + n, i:i + n].mean() < 0.5: continue
            H = float(near.mean()); b = (slice(0, max(1, int(H / c))), slice(j, j + n), slice(i, i + n)); m = fluid[b]; U = float(np.sqrt(s2[b][m].mean()))
            if U < U_canopy: dT = float(T[b][m].mean()); P.append(dict(Ri=float(richardson(dT, U, H)), dT_K=dT, H_m=H, U_ms=U, x_m=(i + n / 2) * c, y_m=(j + n / 2) * c, side_m=side))
    if not P: return None
    return max(P, key=lambda q: q["dT_K"]) | dict(pockets=len(P), share_over_0p1=float(np.mean([q["Ri"] > 0.1 for q in P])), median_Ri=float(np.median([q["Ri"] for q in P])))

def well_report(T, fluid, canopy):
    """How much of the hot end of T' sits in unresolved light wells (<= 4 cells) and in single-cell shafts."""
    w4, w1 = light_wells(fluid, 4), light_wells(fluid, 1); Tf = np.where(fluid, T, -np.inf); c = canopy & fluid
    peak = c & (ndimage.maximum_filter(Tf, size=3, mode="constant", cval=-np.inf) == Tf) & (T > np.median(T[c])); hot = c & (T >= np.percentile(T[c], 99))
    s = lambda m: dict(cells=int(m.sum()), wells=float(w4[m].mean()) if m.any() else 0.0, single_cell=float(w1[m].mean()) if m.any() else 0.0)
    k = np.unravel_index(np.argmax(Tf), T.shape); open_ = c & ~w4
    return dict(definition="closed on all sides at that level, at most 4 cells (100 m2)", canopy_cells=s(c), local_maxima=s(peak), hottest_1_percent=s(hot), global_max_in_well=bool(w4[k]),
                T_max_outside_wells=float(T[fluid & ~w4].max()), T_mean_canopy_outside_wells=float(T[open_].mean()), T_mean_in_wells=float(T[c & w4].mean()) if (c & w4).any() else None)

WIND_BASIS = "treated as snapshot"        # owner decision, contract item 16: the API does not say what the field is
K_MEANING = ("K stands for the mixing that the frozen wind field does not show (motion below the 5 m cells and the changes of the wind in time); "
             "it is assumed, and it is not a turbulence value derived from an average.")

def flushing(tr, T, power, wind, region, H):
    """How long the air of a region takes to be replaced, next to the eddy time H/U. The steady T' of a frozen wind is only reached if the
    wind holds for several flushing times. heat_s = heat content / net heat released inside (too long if warm air is blown in from
    outside); air_s = volume / air blown in; air_with_K_s also counts the exchange by the assumed K through the open surface."""
    r = region.ravel(); c3 = tr.c**3; a, b = r[tr.p], r[tr.q]; s = np.zeros(T.shape)
    inflow = np.maximum(tr.un, 0)[~a & b].sum() + np.maximum(-tr.un, 0)[a & ~b].sum() + np.maximum(-tr.ub, 0)[r[tr.b]].sum(); mix = tr.d[a != b].sum()
    for q in (wind.u, wind.v, wind.w): s += np.nan_to_num(q) ** 2
    U, P, V, heat = float(np.sqrt(s[region].mean())), float(power[region].sum()), float(region.sum() * c3), float(T[region].sum() * c3 * RHO_CP); eddy = H / max(U, 1e-6)
    out = dict(dT_K=float(T[region].mean()), H_m=float(H), U_ms=U, volume_m3=V, net_heat_kW=P / 1e3, heat_s=heat / P if P > 0 else None, air_s=V / inflow if inflow > 0 else None,
               air_with_K_s=V / (inflow + mix) if inflow + mix > 0 else None, eddy_s=eddy, Ri=float(richardson(T[region].mean(), U, H)))
    return out | dict(air_over_eddy=out["air_s"] / eddy if out["air_s"] else None, heat_over_eddy=out["heat_s"] / eddy if out["heat_s"] else None)

def time_scales(tr, T, power, wind, fluid, pocket, canopy, H_canopy, zones=None):
    """Flushing of the canopy, the warmest pocket and the named zones (2D masks). Zones reach up to the mean height of the buildings within 10 m."""
    c = wind.cell; hs = (~fluid).sum(0) * c; out = dict(canopy=flushing(tr, T, power, wind, canopy, H_canopy))
    def column(mask, H): m = np.broadcast_to(mask, fluid.shape) & fluid; m = m.copy(); m[max(1, int(H / c)):] = False; return m
    if pocket:
        n = int(round(pocket["side_m"] / c)); j, i = int(round(pocket["y_m"] / c - n / 2)), int(round(pocket["x_m"] / c - n / 2)); m = np.zeros(hs.shape, bool); m[j:j + n, i:i + n] = True
        out["warmest_pocket"] = flushing(tr, T, power, wind, column(m, pocket["H_m"]), pocket["H_m"])
    for name, m in (zones or {}).items():
        near = hs[ndimage.binary_dilation(m, iterations=int(round(10 / c)))]; near = near[near > 0]; H = float(near.mean()) if near.size else H_canopy; reg = column(m, H)
        if reg.any(): out[name] = flushing(tr, T, power, wind, reg, H)
    return out

def solve(wind, inputs, K, scheme="vanleer", closure_meta=None, exchange=None, zones=None):
    """Contract entry point. K: number or array [z,y,x] in m2/s. Returns T' with its budget, Richardson number and error scales.
    exchange: {group: h A in W/K per cell}. Then Q = h A (T_surface - T_air - T'): the inputs give the part at T' = 0 and h A T' is an
    implicit sink. Budget = heat out / net heat in. Without it the flux is fixed, however warm the air gets."""
    t0 = time.time(); F, fl, info = from_wind(wind); inputs, lost = without_sealed(inputs, wind.fluid & ~fl, wind.cell)
    ex = {k: np.where(fl, g, 0.0) for k, g in (exchange or {}).items()}; hA = sum(ex.values()) if ex else None
    if ex and hA.min() < 0: raise ValueError("negative exchange coefficient")
    tr = Transport(F, fl, wind.cell, K, scheme, sink=None if hA is None else hA / RHO_CP); S = source(fl, inputs, wind.cell); tot = sum(S.values())
    T = tr.solve(tot / RHO_CP); gross = float(tot.sum()); back = {k: float((g * T).sum()) for k, g in ex.items()}; P = gross - sum(back.values()); budget = tr.outflow(T) * RHO_CP / P if P else float("nan")
    net = tot - (hA * T if ex else 0.0); ri, slow, low = bulk_richardson(T, wind, fl); pocket = pocket_richardson(T, wind, fl, ri["U_ms"]); up, left, kf = tr.numerical_K(); m = low.ravel()[tr.p] & low.ravel()[tr.q]
    stat = lambda q: dict(median=float(np.median(q[m])), mean=float(q[m].mean()), p90=float(np.percentile(q[m], 90)))
    prov = dict(inputs.provenance) | dict(K="mocked", wind=wind.source.split(":")[0] if wind.source.split(":")[0] in RANK else "mocked")
    meta = dict(scheme=scheme, closure=closure_meta or dict(kind="constant", K=float(np.max(K))), provenance=prov | dict(T=weakest(prov.values())),
                note="Steady answer to one frozen wind that we treat as a snapshot: not an average, not a forecast. T' is a 5 m cell mean of passive heat above the inflow air (T'=0). Buoyancy, upwind city heat and radiation between surfaces are absent.",
                power_W={k: float(v.sum()) for k, v in S.items()}, power_gross_W=gross, power_net_W=P, power_withheld_W=back, power_dropped_W=lost, wall_keys_of_input=wall_convention(fl, inputs.q_wall), budget=budget, richardson=ri["Ri"], richardson_bulk=ri, richardson_slow_quarter=slow, light_wells=well_report(T, fl, low), richardson_pocket=pocket, wind_basis=WIND_BASIS, K_meaning=K_MEANING, time_scales=time_scales(tr, T, net, wind, fl, pocket, low, ri["H_m"], zones),
                K_canopy=dict(physical=stat(kf), numerical_this_scheme=stat(left if scheme == "vanleer" else up), numerical_upwind=stat(up), unit="m2/s, faces inside the canopy"),
                T_min=float(T[fl].min()), T_max=float(T[fl].max()), T_mean_canopy=ri["dT_K"], T_mean_lowest_cell=float(T[0][fl[0]].mean()),
                projection=info, converged=bool(tr.converged), iterations=len(getattr(tr, "history", [])), last_change=(getattr(tr, "history", []) or [0.0])[-1], seconds=round(time.time() - t0, 2))
    return HeatResult(np.where(fl, T, np.nan), float(budget), ri["Ri"], meta)

# ---------------------------------------------------------------- command line
K_MAIN = 2.0                          # m2/s, the main result. MOCKED

def crop(wind, top=Z_TOP):
    """Levels with z <= 125 m only (contract, decision 4): the field drops above the solver lid."""
    k = wind.z <= top + 1e-6
    return wind if k.all() else dataclasses.replace(wind, u=wind.u[k], v=wind.v[k], w=wind.w[k], z=wind.z[k])

def get_hour(name=None):
    """(hour id, 10 m wind speed) from data/weather, or (None, 5.0) when there is no weather choice yet."""
    f = paths.WEATHER / "choice.json"
    if not f.exists(): return name, 5.0
    c = json.loads(f.read_text()); name = name or c["main_hour"]; return name, float(c["hours"][name]["wind"])

SURFACES_OF = {"base-mast": "base"}      # the mast only fixes the solver grid: base's surfaces and heat, placed on this wind's mask

WIND_OF = {"cool": "base"}                # contract item 14: same geometry and wind, less heat from the ground of two zones

class MockedFallback(RuntimeError): "An SDK file is missing and a mocked stand-in would have been used without anyone asking for it."

def get_inputs(case, wind, hour=None, mocked=False, level="mid", cut="mid", allow_fallback=False):
    """L3's fluxes on this wind, or the mocked uniform ones if asked for. A silent mocked stand-in is an error."""
    if not mocked:
        from . import walls
        i, _ = walls.build(SURFACES_OF.get(case, case), hour, wind.direction, wind.u_ref, level, wind=wind, cut=cut)
        gone = [k for k in ("t_wall", "sun_ground") if i.provenance.get(k) != "model"]
        if gone:
            text = f"{case}: no SDK file for {' and '.join(gone)}, walls.py would use MOCKED values"
            if not allow_fallback: raise MockedFallback(text + ". Restore results/<case>/sdk, or pass --allow-mocked-fallback")
            print("WARNING: " + text, file=sys.stderr)
        return i, "walls.build"
    return mocked_uniform_inputs(from_wind(wind)[1]), "mocked_uniform_inputs"

def get_exchange(case, wind, hour, level="mid", faces=("wall", "roof", "ground")):
    """h A per air cell, W/K, with h = a + b V of L3. Walls: L3's own placement, called with every surface 1 K above the air, so the
    flux it returns is the conductance. Ground and roof: the same h on the air cell above; their surface temperature is NOT known,
    it is the one implied by the mocked flux. Holding the surface temperature fixed is the opposite extreme to a fixed flux."""
    from . import walls
    from .site import load_case
    case = SURFACES_OF.get(case, WIND_OF.get(case, case)); fl = wind.fluid; A = wind.cell**2; out = {}
    if "wall" in faces:
        rec = json.loads((paths.WEATHER / f"{hour}.json").read_text()); b = load_case(case)[0]; real = (paths.RESULTS / case / "sdk" / f"walls_{hour}.npz").exists()
        g = dict(walls.read_walls(case, hour) if real else walls.mock_walls(b, rec)); g["t"] = np.where(np.isfinite(g["t"]), rec["t_air"] + 1.0, np.nan)
        out["wall"] = sum(walls.wall_flux(b, wind, g, rec["t_air"], level)[0].values()) * A
    a, b = walls.H_MODELS[level]; h = (a + b * walls.speed_of(wind)) * A
    if "roof" in faces: k = roof_cells(fl); y, x = np.where(k >= 0); m = np.zeros(fl.shape); m[k[y, x], y, x] = 1; out["roof"] = h * m
    if "ground" in faces: m = np.zeros(fl.shape); m[0] = fl[0]; out["ground"] = h * m
    return out

def get_zones(case, wind):
    """2D masks of courtyard C2 and the square on the 5 m grid; none for the test cases."""
    f = paths.SITE / "zones.json"
    if case not in ("base", "base-mast", "gap", "tower", "cool") or not f.exists(): return {}
    import shapely
    z = json.loads(f.read_text()); x = (np.arange(wind.u.shape[1]) + 0.5) * wind.cell; X, Y = np.meshgrid(x, x)
    return {k: shapely.contains_xy(shapely.Polygon(z[k]["ring"]), X, Y) for k in ("courtyard_C2", "square")}

def save(path, wind, r, extra=None):
    meta = r.meta | (extra or {}); paths.ensure(path)
    np.savez_compressed(path, T=r.T.astype("f4"), z=wind.z, cell=wind.cell, u=wind.u.astype("f4"), v=wind.v.astype("f4"), w=wind.w.astype("f4"), meta=json.dumps(meta, default=float))

def wind_digest(case, direction):
    """First 16 hex digits of the SHA-256 of the wind file, so that heat solved on a replaced wind can be recognised."""
    f = paths.RESULTS / case / "wind" / f"field3d_{int(direction):03d}.bin.gz"
    return hashlib.sha256(f.read_bytes()).hexdigest()[:16] if f.exists() else None

def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m heatvol.transport", description="Steady heat transport on the 3D wind of one case and direction.")
    ap.add_argument("case"); ap.add_argument("direction", type=int); ap.add_argument("--K", nargs="+", default=[str(K_MAIN)], help="numbers in m2/s, or a closure: mixing, height")
    ap.add_argument("--suffix", nargs="+", help="one per K. Default: none for the main K, else K5, mixing, ..."); ap.add_argument("--scheme", choices=("vanleer", "upwind"), default="vanleer")
    ap.add_argument("--exchange", choices=("all", "wall"), help="Q = h (T_surface - T_air - T') on all heated faces or on walls only; suffix robin or robinwall"); ap.add_argument("--allow-mocked-fallback", action="store_true", help="accept mocked wall temperatures or sun when the SDK files are missing"); ap.add_argument("--cut", choices=("low", "mid", "high"), default="mid", help="case cool: share of the ground flux removed (L3)"); ap.add_argument("--level", choices=("low", "mid", "high"), default="mid", help="flux set of L3: wall h, ground and roof share move together"); ap.add_argument("--u-ref", type=float, help="10 m speed, default: that of the hour"); ap.add_argument("--hour", help="id in data/weather, default: the main hour"); ap.add_argument("--mocked", action="store_true", help="force the mocked uniform fluxes")
    a = ap.parse_args(argv)
    if a.suffix and len(a.suffix) != len(a.K): ap.error("give one --suffix per --K")
    from .field3d import load_wind
    main_hour = get_hour()[0]; hour, u10 = get_hour(a.hour); src = WIND_OF.get(a.case, a.case); w = crop(load_wind(src, a.direction, a.u_ref or u10))
    if a.cut != "mid" and a.case != "cool": ap.error("--cut only applies to the case cool")
    try: inp, origin = get_inputs(a.case, w, hour, a.mocked, a.level, a.cut, a.allow_mocked_fallback)
    except MockedFallback as e: sys.exit(f"ERROR: {e}")
    if a.exchange and origin != "walls.build": ap.error("--exchange needs walls.py")
    ex = get_exchange(a.case, w, hour, a.level, ("wall",) if a.exchange == "wall" else ("wall", "roof", "ground")) if a.exchange else None
    for i, k in enumerate(a.K):
        num = k.replace(".", "", 1).isdigit(); K, cm = diffusivity(w, "constant", K=float(k)) if num else diffusivity(w, k)
        auto = [] if num and float(k) == K_MAIN else [f"K{float(k):g}" if num else k]; auto += (["upwind"] if a.scheme == "upwind" else []) + ([hour] if hour != main_hour else []) + ([f"q{a.level}"] if a.level != "mid" else []) + ([f"cut{a.cut}"] if a.cut != "mid" else []) + ({"all": ["robin"], "wall": ["robinwall"]}.get(a.exchange, [])) + ([f"u{a.u_ref:g}"] if a.u_ref and a.u_ref != u10 else [])
        tag = a.suffix[i] if a.suffix else "_".join(auto); r = solve(w, inp, K, a.scheme, cm, ex, get_zones(a.case, w))
        out = paths.RESULTS / a.case / "heat" / (f"T_{a.direction}" + (f"__{tag}" if tag else "") + ".npz")
        save(out, w, r, dict(case=a.case, direction=a.direction, u_ref=w.u_ref, hour=hour, exchange=a.exchange, cut=a.cut if a.case == "cool" else None, flux_level=a.level if origin == "walls.build" else None, K=float(k) if num else k, inputs_from=origin, t_air=inp.t_air, wind_source=w.source, wind_sha256_16=wind_digest(src, a.direction), wind_saved="solver wind before the projection"))
        m = r.meta; b, s, q = m["richardson_bulk"], m["richardson_pocket"], m["K_canopy"]
        print(f"{out.name}: T' canopy {m['T_mean_canopy']:.3f} max {m['T_max']:.2f} min {m['T_min']:.1e} K | budget-1 {r.budget-1:+.1e} | Ri {b['Ri']:.3f} (T' {b['dT_K']:.2f} K, H {b['H_m']:.0f} m, U {b['U_ms']:.2f} m/s)" + (f", warmest pocket {s['Ri']:.2f} (T' {s['dT_K']:.2f} K, H {s['H_m']:.0f} m, U {s['U_ms']:.2f} m/s, x {s['x_m']:.0f} y {s['y_m']:.0f})" if s else "") +
              f" | K {q['physical']['median']:.2f}, numerical {q['numerical_this_scheme']['mean']:.2f} m2/s | {m['provenance']['T']} | converged {m['converged']} | {m['seconds']} s")
        if not m["converged"]: print("WARNING: limiter iteration did not converge", file=sys.stderr)

if __name__ == "__main__": main()
