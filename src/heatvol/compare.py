"""L6: designs against each other, judged against a noise floor. Writes results/summary.json.

usage: python -m heatvol.compare [case ...]        without cases: base, gap, tower if their heat is on disk, else twobox

What counts as a difference: |b - a| above the noise floor AND the same sign for every K on disk. Both designs are averaged
over the SAME air cells and the same facade faces; cells that are solid in either design drop out and are counted.
Primary measure, fixed before any real field existed (24 Dec 2026): dT_facade_pocket, wind of the main hour.
"""
from __future__ import annotations
import datetime, hashlib, json, re, sys, warnings
import numpy as np
from scipy import ndimage
from . import floors as fl
from . import paths
from .project import from_wind
from .transport import Transport
from .types import WindField

PRIMARY = "dT_facade_pocket"
REFERENCE = {"tower": "base-mast"}         # run that stands for `as built`: same solver grid as the design. All other designs: the first case
SAME_WIND = ("cool",)                      # uses the wind of base (contract item 14)
SNAPSHOT = "snapshot pair"                 # contract item 16
FLUX_RANGE = (0.5, 1.3)            # MOCKED spread of the wall heat transfer coefficient at 1 m/s around 7.4 + 3.8 V: 5.8 to 14.7 W/m2K
WIND_SIGMA = 0.19                  # m/s per component. Two-box maps differ from their mirror image by 0.21 m/s (MAE): 0.21/(0.798*sqrt 2)
CORR = 20.0                        # m, correlation length of the wind errors, ASSUMED
T_QUANTILE = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78}       # two-sided 95 % Student t for n directions
RI_OK, RI_FAIL = 0.1, 1.0          # design/B/01: below 0.1 passive heat is acceptable, above 1 designs may not be ranked there
NOT_COMPARED = ("richardson", "richardson_pocket", "richardson_warmest_pocket", "budget")
SAME = ("K", "u_ref", "scheme", "t_air", "inputs_from", "hour")


def check_pair(a, b):
    """Refuse to compare what does not belong together."""
    if a.direction != b.direction or a.T.shape != b.T.shape or a.cell != b.cell or not np.allclose(a.z, b.z):
        raise ValueError(f"{a.case} and {b.case}: different direction or grid")
    for k in SAME:
        if a.meta.get(k) != b.meta.get(k):
            raise ValueError(f"{a.case} and {b.case} differ in {k}: {a.meta.get(k)} / {b.meta.get(k)}")


def common(hs):
    """Cells that are air in all designs, and the wall-face count per cell that all designs share."""
    air = np.logical_and.reduce([h.use for h in hs])
    return air, np.minimum.reduce([fl.facade_faces_of(h) for h in hs])


def roof_plane(case):
    """Mean height of the buildings of the base geometry, rounded to a cell face, m."""
    d = available_main(fl.geometry_case(case))
    h = fl.load_heat(fl.geometry_case(case), d[0])
    H = ((~h.air).cumprod(0).sum(0) * h.cell)[:-1, :-1]
    H = H[H >= fl.MIN_WALL]
    return float(round(H.mean() / h.cell) * h.cell) if H.size else 20.0


def available_main(case):
    return [d for d, tag in fl.available(case) if not tag]


def k_tags(case, direction):
    """Sensitivity files that vary only the closure K."""
    return [t for d, t in fl.available(case) if d == direction and re.fullmatch(r"K[\d.]+", t)]


# Shown beside each difference, not part of the K range. mixing: K falls to its floor in still air while the flux stays fixed, so T' peaks
# there are an artefact (runs/logs/L4.md). robin: the flux shrinks when the air warms.
BESIDE = ("mixing", "robin")


_FLUX = {}


def flux_runs(case, direction):
    """{"low": h, "high": h}: T' solved again with L3's low and high heat fluxes (ground, roof and wall coefficient together), main K.
    Empty when the main result does not come from walls.build_inputs. Files __qlow and __qhigh of lane L4; solved here in memory when they are missing."""
    if (case, direction) not in _FLUX:
        h, out = fl.load_heat(case, direction), {}
        have = [t for d, t in fl.available(case) if d == direction]
        if {"qlow", "qhigh"} <= set(have):
            out = {v: fl.load_heat(case, direction, "q" + v) for v in ("low", "high")}
        elif h.meta.get("inputs_from") == "walls.build_inputs":
            from . import transport, walls
            wind = WindField(h.u, h.v, h.w, h.cell, h.z, direction, h.meta["u_ref"], h.meta.get("wind_source", "real"))
            for level in ("low", "high"):
                inp = walls.build_inputs(case, h.meta["hour"], direction=direction, u_ref=h.meta["u_ref"], level=level)
                inp.q_wall = {k: q[:len(h.z)] for k, q in inp.q_wall.items()}
                r = transport.solve(wind, inp, h.meta["K"], h.meta.get("scheme", "vanleer"))
                q = fl.SimpleNamespace(**{**vars(h), "T": r.T, "tag": f"flux_{level}", "meta": {**h.meta, **r.meta}})
                out[level] = q
        _FLUX[case, direction] = out
    return _FLUX[case, direction]


# ---------- noise ----------
def wind_noise(case, direction, plane, members=8, seed=1):
    """{metric: standard deviation} when smooth random wind errors are added to one field and T' is solved again with the
    same heating. An ESTIMATE of how much two runs of the same city could differ; the size comes from the mirror asymmetry."""
    rng = np.random.default_rng(seed)
    h = fl.load_heat(case, direction)
    pl = fl.places(case, h.T.shape, h.cell)
    bal = fl.Balance(h)
    S = bal.source()
    rows = []
    for _ in range(members):
        n = [ndimage.gaussian_filter(rng.standard_normal(h.u.shape), CORR / h.cell / 2) for _ in range(3)]
        q = [a + WIND_SIGMA * e / e.std() for a, e in zip((h.u, h.v, h.w), n)]
        p = fl.SimpleNamespace(**{**vars(h), "u": q[0], "v": q[1], "w": q[2]})
        F, air, _ = from_wind(WindField(*q, h.cell, h.z, h.direction, h.meta.get("u_ref", 5.0), "perturbed"))
        T = Transport(F, air, h.cell, bal.K, h.meta.get("scheme", "vanleer")).solve(np.where(air, S, 0.0))
        p.T = np.where(air, T, np.nan)
        rows.append({k: v[0] for k, v in fl.measures(p, pl, plane, bal=fl.Balance(p)).items()})
    return {k: float(np.std([r[k] for r in rows], ddof=1)) for k in rows[0]}


def shift_noise(base, shifted, plane):
    """{metric: rms difference over directions} between two runs of the same city, one moved by 1 m."""
    dirs = sorted(set(available_main(base)) & set(available_main(shifted)))
    diffs = {}
    for d in dirs:
        a, b = fl.load_heat(base, d), fl.load_heat(shifted, d)
        check_pair(a, b)
        pl = fl.places(base, a.T.shape, a.cell)
        air, walls = common([a, b])
        ma, mb = (fl.measures(h, pl, plane, common=air, common_walls=walls) for h in (a, b))
        for k in ma:
            diffs.setdefault(k, []).append(mb[k][0] - ma[k][0])
    return {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in diffs.items()}, len(dirs), diffs


def ground(case, direction):
    p = fl.on_disk(paths.RESULTS / case / "sdk", "g_1p75_speed_{}.json", direction)
    return np.array(json.loads(p.read_text())["output"], float) if p.exists() else None


def zone_spread(d, n=24):
    """Size of a difference map [m/s]: mean over single 1 m cells, and 95th percentile over zones of n x n m (about the area of C2)."""
    q = [np.nanmean(b) for j in range(0, d.shape[0] - n + 1, n) for i in range(0, d.shape[1] - n + 1, n) if np.isfinite(b := d[j:j + n, i:i + n]).mean() > .5]
    return dict(cell_mean_abs=float(np.nanmean(np.abs(d))), zone_p95=float(np.percentile(np.abs(q), 95)), zones=len(q))


def symmetry():
    """How much one model disagrees with itself where it should not, two-box case, wind at 1.75 m, m/s at 5 m/s.
    self: map against its own mirror image. mirror, rot90: separate runs of the mirrored and the turned boxes."""
    out, L = {}, ground("twobox", 270)
    if L is None:
        return out
    out["3D self"] = zone_spread((L - L[::-1])[:128])
    p = paths.RESULTS / "twobox_sdk.npy"
    if p.exists():
        S = np.load(p)
        out["SDK self"] = zone_spread((S - S[::-1])[:128])
    m, r = ground("mirror", 90), ground("rot90", 180)
    if m is not None:
        out["3D mirror run"] = zone_spread(L - m[:, ::-1])
    if r is not None:
        out["3D turned run"] = zone_spread(L - r.T[::-1])            # p' = (256 - y, x)
    for d in (50, 140, 230, 320):
        a, b = ground("base", d), ground("base-mast", d)
        if a is not None and b is not None:
            out[f"3D base-mast run {d}"] = zone_spread(b - a)
    return out


def cached_noise(case, direction, plane):
    """wind_noise, kept in results/_shared because it takes about a minute per direction."""
    f = paths.RESULTS / "_shared" / "l6_wind_noise.json"
    key = hashlib.sha256(fl.heat_path(case, direction).read_bytes() + repr((plane, WIND_SIGMA, CORR, fl.MIN_YARD, 3)).encode()).hexdigest()[:16]
    d = json.loads(f.read_text()) if f.exists() else {}
    if key not in d:
        d[key] = clean(wind_noise(case, direction, plane))
        paths.ensure(f).write_text(json.dumps(d))
    return d[key]


NOISE95 = {}               # second, wider limit: the larger of the estimate and Student t times rms of the four samples
HEIGHTS = (15, 20, 30)
ALT_OF = {"wind_pocket": ("wind", "pocket"), "wind_square_2m5": ("wind", "square"), "dT_facade_pocket": ("dT", "pocket"), "dT_air_pocket": ("dT", "pocket"), "dT_square_2m5": ("dT", "square")}
ALT_FLOOR = {}             # {(quantity, zone, top): largest |base-mast minus base| of all directions}


def alternatives(ha, hb, pl):
    """{(quantity, zone, top): b minus a} for zone means from the ground to 15, 20 and 30 m, common air cells."""
    out, (air, _) = {}, common([ha, hb])
    sp = [np.sqrt(h.u ** 2 + h.v ** 2 + h.w ** 2) for h in (ha, hb)]
    for zone in ("pocket", "square"):
        if pl.get(zone) is None:
            continue
        for top in HEIGHTS:
            m = air & pl[zone] & (ha.z < top)[:, None, None]
            if m.any():
                out["wind", zone, top], out["dT", zone, top] = float((sp[1] - sp[0])[m].mean()), float((hb.T - ha.T)[m].mean())
    return out


SAMPLES = {}               # {metric: {direction: base-mast minus base}}, filled by noise_floor


def noise_floor(case, plane):
    """({metric: {direction: limit}}, text, measured?). About 95 % for the difference of one pair of runs. Runs BEFORE any design is read.
    measured = the city was run a second time, moved by 1 m. Without that run nothing may be called resolved."""
    geo, limits, notes = fl.geometry_case(case), {}, []
    dirs = available_main(geo)
    u = fl.load_heat(geo, dirs[0]).meta.get("u_ref", 5.0)
    sym = symmetry()
    zone = max([v["zone_p95"] for k, v in sym.items() if k.startswith("3D")], default=0.0) * u / 5.0
    for d in dirs:
        for k, s in cached_noise(geo, d, plane).items():
            if s is not None:
                limits.setdefault(k, {})[d] = max(2 * np.sqrt(2) * s, zone if k.startswith("wind_") else 0.0)
    notes.append(f"estimate: wind errors of {WIND_SIGMA} m/s per component, {CORR:.0f} m long, 8 members, 2 sqrt(2) sigma; for wind at least {zone:.2f} m/s, the 95th percentile of zone means over all two-box symmetry tests")
    shifted = "base-mast" if geo == "base" else f"{geo}-shift"
    measured = bool(set(available_main(shifted)) & set(dirs))
    if measured:
        rms, n, diffs = shift_noise(geo, shifted, plane)
        q = T_QUANTILE.get(n, 2.0)
        ALT_FLOOR.clear()
        for d in set(available_main(geo)) & set(available_main(shifted)):
            a, b = fl.load_heat(geo, d), fl.load_heat(shifted, d)
            for k, v in alternatives(a, b, fl.places(geo, a.T.shape, a.cell)).items():
                ALT_FLOOR[k] = max(ALT_FLOOR.get(k, 0.0), abs(v))
        SAMPLES.clear()
        SAMPLES.update({k: dict(zip(sorted(set(available_main(geo)) & set(available_main(shifted))), v)) for k, v in diffs.items()})
        for k, r in rms.items():
            for d in dirs:
                limits.setdefault(k, {}).setdefault(d, 0.0)
                NOISE95.setdefault(k, {})[d] = max(limits[k][d], q * r)
                limits[k][d] = float(np.max(np.abs(diffs[k])))              # the rule of the coordinator, set before any design was read
        notes.append(f"measured: {shifted} minus {geo}, the same city on another solver grid, ONE sample per direction. Floor = the largest of the {n} directions, for each measure; noise_same_wind is the value of the same direction. Zone measures must also pass for means up to 15, 20 and 30 m. This is thin. noise_95 = {q} rms of the {n} samples, or the estimate if larger, is the wider limit shown beside it")
    else:
        notes.append("NOT MEASURED YET: the second run of the same city is missing, so no difference is called resolved")
    return limits, "; ".join(notes), measured


# ---------- summary ----------
def eddy_time(h):
    """Turnover time of a street-size eddy, s: mean building height over rms canopy wind. A yardstick, not a result."""
    r = h.meta.get("richardson_bulk")
    return r["H_m"] / r["U_ms"] if r else None


def ranged(case, direction, pl, plane):
    """Main measures. low and high: all K on disk, times the change that the low and high fluxes make at the main K."""
    main = fl.measures(fl.load_heat(case, direction), pl, plane)
    ks = [main] + [fl.measures(fl.load_heat(case, direction, t), pl, plane) for t in k_tags(case, direction)]
    fx = {lv: fl.measures(h, pl, plane, purge=False) for lv, h in flux_runs(case, direction).items()}
    out = {}
    for name, (v, unit, prov, heat) in main.items():
        if not np.isfinite(v):
            continue
        vs = [r[name][0] for r in ks]
        e = dict(value=v, unit=unit, low=min(vs), high=max(vs), low_K=min(vs), high_K=max(vs), provenance=prov)
        if heat:
            f = [q[name][0] / v for q in fx.values()] if fx and v else list(FLUX_RANGE)
            c = [x * g for x in (min(vs), max(vs)) for g in (min(f + [1.0]), max(f + [1.0]))]
            e.update(low=min(c), high=max(c))
            if fx:
                e.update(low_flux=fx["low"][name][0], high_flux=fx["high"][name][0])
        out[name] = e
    h = fl.load_heat(case, direction)
    for name, r in (("richardson", h.meta.get("richardson_bulk")), ("richardson_pocket", fl.region_richardson(h, pl["pocket"]) if pl["pocket"] is not None else None),
                    ("richardson_warmest_pocket", fl.warmest_pocket(h, pl, flush=True))):
        if r and name in out:
            out[name].update(T=r["dT_K"], H=r["H_m"], U=r["U_ms"], small=bool(r["Ri"] < RI_OK), where=r.get("where", pl["pocket_name"] if "pocket" in name else "all air below the mean roof height"))
            if r.get("flush_time_s"):
                out[name]["flush_time_s"] = r["flush_time_s"]
    return out


def verdict(r):
    """above_noise and one sign -> `indication`. `resolved` additionally needs a pair that is not a snapshot pair and passive heat that holds."""
    why = [t for bad, t in ((r.get("same_at_all_heights") is False and r["above_noise"], "the verdict depends on the averaging height"), (not r["above_noise"], "inside the noise"), (not r["noise_measured"], "noise not measured yet"),
                            (not r["sign_kept_for_all_K"], "sign depends on K or heat flux"), (not r.get("geometry_ok", True), "a building is missing in the wind run")) if bad]
    limits = [t for bad, t in ((r.get("basis") == SNAPSHOT, "an indication from one pair of snapshots"),
                               (not r["ranking_allowed"], "no ranking of T' in sheltered air, passive heat fails there")) if bad]
    ok = "above the noise, one sign for every K and flux tested" if r.get("basis") == SNAPSHOT else "one frozen wind, no wind noise, one sign for every K and flux tested; valid for that moment"
    return dict(indication=not why, resolved=not why and not limits, reason="; ".join(why + limits) or ok)


def pair(a, b, direction, pl, plane, limits, measured=True, basis=SNAPSHOT):
    """Rows for one pair of designs and one direction."""
    tags = [""] + sorted(set(k_tags(a, direction)) & set(k_tags(b, direction)))
    fa, fb = flux_runs(a, direction), flux_runs(b, direction)
    sets = [(t, fl.load_heat(a, direction, t), fl.load_heat(b, direction, t)) for t in tags] + [("flux " + v, fa[v], fb[v]) for v in fa if v in fb]
    sets += [(t, fl.load_heat(a, direction, t), fl.load_heat(b, direction, t)) for t in BESIDE if (direction, t) in fl.available(a) and (direction, t) in fl.available(b)]
    cuts = [(f"cut {v}", f"cut{v}") for v in ("low", "high") if (direction, f"cut{v}") in fl.available(b)]       # `cool` only: L3's range of the removed ground flux
    sets += [(name, fl.load_heat(a, direction), fl.load_heat(b, direction, t)) for name, t in cuts]
    res = {}
    for t, ha, hb in sets:
        if not t.startswith("flux"):
            check_pair(ha, hb)
        air, walls = common([ha, hb])
        res[t] = [fl.measures(h, pl, plane, common=air, common_walls=walls, purge=not t.startswith("flux")) for h in (ha, hb)]
        if not t:
            alt = alternatives(ha, hb, pl)
            dropped = int(((ha.use ^ hb.use) & pl["inside"][None]).sum())
            ri = max([fl.region_richardson(h, pl["pocket"])["Ri"] for h in (ha, hb)] + [h.meta["time_scales"]["courtyard_C2"]["Ri"] for h in (ha, hb) if "courtyard_C2" in h.meta.get("time_scales", {})]) if pl["pocket"] is not None else float("nan")
            ri_sq = max(fl.region_richardson(h, pl["square"])["Ri"] for h in (ha, hb)) if pl.get("square") is not None else None
    rows = []
    for name, (va, unit, prov, _) in res[""][0].items():
        vb = res[""][1][name][0]
        if name in NOT_COMPARED or not (np.isfinite(va) and np.isfinite(vb)):
            continue
        ds = {t: r[1][name][0] - r[0][name][0] for t, r in res.items() if name in r[0]}
        d, lim = ds[""], float(limits.get(name, {}).get(direction, float("inf")))
        beside = {t: ds.pop(t) for t in BESIDE if t in ds}
        kd = [v for t, v in ds.items() if not t.startswith(("flux", "cut"))]
        if basis != SNAPSHOT:
            if abs(d) < 1e-9 or prov == "real":                       # the wind is the same file: nothing to compare
                continue
            lim = 0.0
        local = (ri if "pocket" in name else ri_sq if "square" in name else None) if prov == "mocked" else None               # only claims about heat need the passive assumption
        row = dict(metric=name, a="base" if a in REFERENCE.values() else a, a_run=a, b=b, basis=basis, direction=direction, value_a=va, value_b=vb, unit=unit, delta=d, delta_low=float(min(kd)), delta_high=float(max(kd)),
                   delta_flux_low=ds.get("flux low"), delta_flux_high=ds.get("flux high"), delta_cut_low=ds.get("cut low"), delta_cut_high=ds.get("cut high"), delta_mixing=beside.get("mixing"), delta_robin=beside.get("robin"), noise_floor=lim, noise_95=NOISE95.get(name, {}).get(direction) if basis == SNAPSHOT else None, noise_same_wind=abs(SAMPLES[name][direction]) if basis == SNAPSHOT and direction in SAMPLES.get(name, {}) else None, noise_measured=measured, above_noise=bool(abs(d) > lim), above_noise_95=bool(abs(d) > NOISE95.get(name, {}).get(direction, float("inf"))) if basis == SNAPSHOT else None,
                   sign_kept_for_all_K=len(set(np.sign(list(ds.values())).tolist())) == 1, closures_tested=len(tags), local_Ri=local,
                   ranking_allowed=not ("pocket" in name and prov == "mocked" and "courtyard_C2" in ha.meta.get("time_scales", {})) and not (local is not None and local > RI_FAIL), cells_dropped=dropped, provenance=prov)
        if name in ALT_OF:
            q, zone = ALT_OF[name]
            row["heights"] = {str(t): dict(delta=alt[q, zone, t], noise_floor=0.0 if basis != SNAPSHOT else ALT_FLOOR.get((q, zone, t))) for t in HEIGHTS if (q, zone, t) in alt}
            row["same_at_all_heights"] = heights_agree(d, row["heights"])
        rows.append(row | verdict(row))
    return exchange_needs_wind(rows)


def exchange_needs_wind(rows):
    """Air exchange and flushing time of C2 are computed from its wind: no verdict for them when the wind change itself has none."""
    wind = next((r for r in rows if r["metric"] == "wind_pocket"), None)
    for r in rows:
        if wind and not wind["indication"] and r["metric"] in ("ach_pocket", "ach_fresh_pocket", "flush_time_pocket") and r["indication"]:
            r.update(indication=False, resolved=False, reason="the wind change in C2 is itself unresolved; " + r["reason"])
    return rows


def heights_agree(d, alts):
    return all(np.sign(v["delta"]) == np.sign(d) and (v["noise_floor"] is None or abs(v["delta"]) > v["noise_floor"]) for v in alts.values())


def mean_rows(rows):
    """Plain mean over the directions. The floor is not divided by sqrt(n): errors of the same geometry can repeat in each direction."""
    out = []
    for key in dict.fromkeys((r["metric"], r["a"], r["b"]) for r in rows):
        g = [r for r in rows if (r["metric"], r["a"], r["b"]) == key]
        if len(g) < 2:
            continue
        d, lim = float(np.mean([r["delta"] for r in g])), float(np.sqrt(np.mean([r["noise_floor"] ** 2 for r in g])))
        same = len({np.sign(r["delta"]) for r in g})
        kept = all(r["sign_kept_for_all_K"] for r in g)
        row = {**g[0], "direction": "mean", "value_a": float(np.mean([r["value_a"] for r in g])), "value_b": float(np.mean([r["value_b"] for r in g])),
                    "delta": d, "delta_low": float(np.mean([r["delta_low"] for r in g])), "delta_high": float(np.mean([r["delta_high"] for r in g])), "noise_floor": lim, "above_noise": bool(abs(d) > lim), "sign_kept_for_all_K": kept, "ranking_allowed": all(r["ranking_allowed"] for r in g),
                    "delta_flux_low": None, "delta_flux_high": None, "delta_cut_low": None, "delta_cut_high": None, "delta_mixing": None, "delta_robin": None, "noise_same_wind": None, "noise_95": None, "above_noise_95": None, "local_Ri": max([r["local_Ri"] for r in g if r["local_Ri"] is not None], default=None),
                    "directions_with_same_sign": max(sum(np.sign(r["delta"]) == s for r in g) for s in (-1, 1)), "directions": len(g),
                    "one_sign_in_all_directions": same == 1}
        if "heights" in g[0]:
            row["heights"] = {t: dict(delta=float(np.mean([r["heights"][t]["delta"] for r in g])), noise_floor=g[0]["heights"][t]["noise_floor"]) for t in g[0]["heights"]}
            row["same_at_all_heights"] = heights_agree(d, row["heights"])
        out.append(row | verdict(row))
    return exchange_needs_wind(out)


def wind_pair(case, direction):
    """(SDK map, 3D map at 1.75 m), m/s at the same 10 m speed, 1 m grid, or None."""
    p3 = fl.on_disk(paths.RESULTS / case / "sdk", "g_1p75_speed_{}.json", direction)
    old = paths.RESULTS / "twobox_sdk.npy"
    ps = fl.on_disk(paths.RESULTS / case / "sdk", "wind_{}.npz", direction)
    if not p3.exists() or not (ps.exists() or case == "twobox" and old.exists()):
        return None
    L = np.array(json.loads(p3.read_text())["output"], float)
    if ps.exists():
        with np.load(ps) as d:
            S = d["grid"].astype(float)
    else:
        S = np.load(old)
    return (S, L) if S.shape == L.shape else None


def pair_stats(a, b, mask=True):
    """a minus b on common valid cells."""
    m = np.isfinite(a) & np.isfinite(b) & mask
    e = a[m] - b[m]
    return dict(n=int(m.sum()), bias=float(e.mean()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())), r=float(np.corrcoef(a[m], b[m])[0, 1]))


def zones_1m(case):
    """Masks on the 1 m grid from the case's own footprints: open air, C2, square, every closed courtyard."""
    import shapely
    from shapely.ops import unary_union
    from .site import courtyards, footprint, load_case
    b, _ = load_case(case)
    X, Y = np.meshgrid(np.arange(256) + .5, np.arange(256) + .5)
    at = lambda g: shapely.contains_xy(g, X, Y)
    air = ~at(unary_union([footprint(m) for m in b.values()]))
    yards = [at(c) for c in courtyards(b)]
    z = {"all open air": air}
    f = paths.SITE / "zones.json"
    if fl.geometry_case(case) == "base" and f.exists():
        from shapely.geometry import Polygon
        q = json.loads(f.read_text())
        z.update({"courtyard C2": at(Polygon(q["courtyard_C2"]["ring"])) & air, "square": at(Polygon(q["square"]["ring"])) & air})
    if yards:
        z.update({"closed courtyards": np.any(yards, 0) & air, "outside courtyards": ~np.any(yards, 0) & air})
    return z, [y & air for y in yards]


def missing_buildings(case):
    """[(id, height, m2)] of buildings on the site that are air in the 3D wind run although they were sent. A mask overlap of 87 % hides
    one lost building, so each is checked alone: less than half of its footprint is solid in the 1.75 m map of every direction."""
    import shapely
    from .site import footprint, load_case
    if case in SAME_WIND or not (paths.SITE / f"{case}.json").exists():
        case = fl.geometry_case(case)
    maps = [m for m in (ground(case, d) for d in available_main(case)) if m is not None]
    if not maps:
        return []
    X, Y = np.meshgrid(np.arange(256) + .5, np.arange(256) + .5)
    out = []
    for k, m in load_case(case)[0].items():
        g = footprint(m)
        q = shapely.contains_xy(g, X, Y)
        if q.sum() >= 30 and max(np.isnan(a)[q].mean() for a in maps) < .5:
            out.append(dict(id=k, height_m=float(max(m["coordinates"][2::3])), area_m2=float(g.area)))
    return out


def undisturbed():
    """(SDK, 3D) speed at 1.75 m in the upwind strip x = 2 to 12 m of the two-box case, m/s at 5 m/s: the only run with open ground upwind."""
    q = wind_pair("twobox", 270)
    return None if q is None else tuple(float(np.nanmean(g[:, 2:12])) for g in q)


def wind_models(case, direction, sym):
    """SDK against 3D wind near the ground: whole site and per zone, common air cells, judged against the self-disagreement of both models."""
    q = wind_pair(case, direction)
    if q is None:
        return None
    S, L = q
    ok = np.isfinite(S) & np.isfinite(L)
    z, yards = zones_1m(case)
    lost = missing_buildings(case)
    if lost:                                   # courtyards beside a lost building are not closed in the 3D run
        from scipy import ndimage
        import shapely
        from .site import footprint, load_case
        X, Y = np.meshgrid(np.arange(256) + .5, np.arange(256) + .5)
        b = load_case(case)[0]
        near = np.any([shapely.contains_xy(footprint(b[k["id"]]).buffer(3), X, Y) for k in lost], 0)
        yards = [y for y in yards if not (y & near).any()]
        z["closed courtyards"] = np.any(yards, 0)
    floor = float(np.hypot(max(v["zone_p95"] for k, v in sym.items() if k.startswith("3D")), sym["SDK self"]["zone_p95"])) if "SDK self" in sym else None
    out = dict(pair_stats(S, L), unit="m/s", what="SDK minus 3D at 1.75 m, same 10 m speed, common air cells", provenance="model", zones={})
    for k, m in z.items():
        m = m & ok
        a, b = float(S[m].mean()), float(L[m].mean())
        out["zones"][k] = dict(n=int(m.sum()), sdk=a, solver3d=b, delta=a - b, ratio_3d_to_sdk=b / a, r=pair_stats(S, L, m)["r"], noise_floor=floor, above_noise=bool(floor and abs(a - b) > floor))
    u0 = undisturbed()
    if u0:
        nf = float(np.hypot(sym["SDK self"]["zone_p95"] / u0[0], max(v["zone_p95"] for k, v in sym.items() if k.startswith("3D")) / u0[1])) if "SDK self" in sym else None
        out["undisturbed"] = dict(sdk=u0[0], solver3d=u0[1], source="two-box case, x = 2 to 12 m")
        for v in out["zones"].values():
            a, b = v["sdk"] / u0[0], v["solver3d"] / u0[1]
            v.update(sdk_norm=a, solver3d_norm=b, ratio_norm=b / a, noise_floor_norm=nf, above_noise_norm=bool(nf and abs(a - b) > nf))
        e = [float(S[y & ok].mean() / u0[0] - L[y & ok].mean() / u0[1]) for y in yards]
    d = [float((S - L)[y & ok].mean()) for y in yards]
    again = ground("base-mast", direction) if case == "base" else None
    if d and again is not None:
        q3 = [abs(float(np.nanmean((again - L)[y & ok]))) for y in yards]
        out["noise_3d_courtyards"] = dict(median=float(np.median(q3)), max=float(max(q3)), what="3D map of base-mast minus base, mean of each closed courtyard, context only")
    if d:
        out["courtyards"] = dict(count=len(d), sdk_faster=int(np.sum(np.array(d) > 0)), above_noise=int(np.sum(np.array(d) > floor)) if floor else None, delta_each=d)
        if u0:
            out["courtyards"].update(sdk_faster_norm=int(np.sum(np.array(e) > 0)), above_noise_norm=int(np.sum(np.array(e) > nf)) if nf else None, delta_each_norm=e)
    return out


def main_direction(dirs):
    p = paths.WEATHER / "choice.json"
    if p.exists():
        c = json.loads(p.read_text())
        d = c["hours"][c["main_hour"]]["run_direction"]
        if d in dirs:
            return d
    return dirs[0]


def utci_split(a, b):
    """UTCI of design b minus design a at the main hour, per zone, split into shade and wind. SDK maps only, no T'.
    shade = change of the map made with the station wind; wind = the rest of the change of the map made with the SDK's local wind.
    Cells where the local map silently equals the station map kept the station wind: they are masked in both designs."""
    hour = fl.main_hour()
    f = {(c, n): paths.RESULTS / c / "sdk" / f"{n}_{hour}.npz" for c in (a, b) for n in ("utci", "utci_wind")}
    if not hour or not all(p.exists() for p in f.values()):
        return None
    m = {}
    for k, p in f.items():
        with np.load(p) as d:
            m[k] = d["grid"].astype(float)
    z = zones_1m(a)[0]
    ok = z["all open air"] & zones_1m(b)[0]["all open air"] & np.logical_and.reduce([np.isfinite(q) for q in m.values()])
    kept = np.logical_or.reduce([np.abs(m[c, "utci_wind"] - m[c, "utci"]) < 1e-3 for c in (a, b)])
    out = dict(a=a, b=b, unit="K UTCI", provenance="model", wind="SDK local wind, not the 3D solver", masked_share=float((kept & ok).sum() / ok.sum()), zones={})
    shade, total = m[b, "utci"] - m[a, "utci"], m[b, "utci_wind"] - m[a, "utci_wind"]
    for k, q in z.items():
        q = q & ok & ~kept
        s, t = float(shade[q].mean()), float(total[q].mean())
        out["zones"][k] = dict(n=int(q.sum()), total=t, shade=s, wind=t - s, mean_abs_shade=float(np.abs(shade[q]).mean()), mean_abs_wind=float(np.abs((total - shade)[q]).mean()))
    return out


CAVEATS = [
    "SNAPSHOT: the API does not say whether the 3D wind is a time average, so it is treated as one frozen moment. Every effect of gap or tower on wind or T' is at most an indication from one pair of snapshots, also above the noise floor; `resolved` is false for them and `indication` says what is left.",
    "Replacing the air of C2 takes 57 to 102 s in base, about 2 to 3 eddy times (time_scales.courtyard_C2). The changing wind would interrupt that, so the steady T' there is a limit case.",
    "The solid mask differs between wind directions, because the solver turns the city into the wind frame. Directions are compared by zone means only, never cell by cell.",
    "cool and base share one frozen wind and one geometry. Their difference has no wind noise, but it holds for that moment and for mocked ground fluxes only.",
    "Noise floor: base-mast minus base (same city, other solver grid, thin mocked mast), one sample per direction. This is thin. gap is compared with base, tower with base-mast (`a_run`), because these pairs share a grid; a = base means as built.",
    "base-mast is a calibration run, not a design.",
    "value_a and value_b of a comparison use only the air cells and wall faces that both cases share, so value_a can differ from the value under cases/base. In gap the walls of the removed building are left out on both sides.",
    "C2 is averaged from the ground to 20 m. Averages up to 30 m, as in runs/GATES.md, include the air above the roofs and can have the other sign (tower, wind from 50).",
    "No design is ranked by T' in C2: the Richardson number of C2 is 1 to 3 as built, that of the warmest 20 m patches is far above 1 (results/checks/report.json, C09).",
    "Counts of courtyards (SDK against 3D) are not independent samples: the same two models and the same city.",
    "Heat is passive: it does not drive the air. T' is excess over the inflow air, not a forecast of air temperature.",
    "Eddy diffusivity K and at least one heat flux are mocked, so every T' is mocked, although the 3D wind is real solver output of screening grade.",
    f"low and high span all K on disk, times the change made by the low and high heat fluxes of walls.py (ground 25 to 55 %, roof 35 to 65 % of the absorbed sun, wall h low to high); {FLUX_RANGE[0]} to {FLUX_RANGE[1]} where that is not available. They are not a confidence interval.",
    "Roofs are the largest heat source and their flux is mocked, so the difference with the low and the high flux stands next to each design difference (delta_flux_low, delta_flux_high).",
    "indication = above the measured noise floor and one sign for every K (1, 2, 5) and flux tested. resolved also needs a basis that is not a snapshot pair and a local Ri not above 1; `reason` says what is missing. The mixing-length and Robin runs stand beside each difference (delta_mixing, delta_robin). Many measures are tested at a 95 % limit, so a few percent of them can pass by chance; the primary measure was fixed in advance.",
    "utci_shift is T' (0 to 5 m mean) times the slope in `utci_slope`, with radiation, wind and vapour unchanged. It is not an SDK result. Below about 0.5 K it says nothing about people.",
    "UTCI maps `utci` use the station wind everywhere, so designs differ in them by shade only. `utci_wind` uses the SDK's local wind, not the 3D wind. utci_split separates the two parts; cells that silently kept the station wind (both maps equal) are masked. T' is in neither map.",
    f"Light wells: air closed in on the 5 m grid by fewer than {fl.MIN_YARD} cells (150 m2) on a level is left out of every mean, because the grid cannot hold a flow there.",
    "About 13 % of the SDK wall groups share one value, probably a floor inside the model. Their heat flux follows that value.",
    f"Local Richardson number above {RI_FAIL:g} in the region of a heat claim: designs are not ranked there (`ranking_allowed` false), whatever the noise says.",
    "SDK against 3D wind compares two models of one company, and probably a mean (SDK training data, not confirmed) with a snapshot. The argument is the same sign in many courtyards and four directions, not one value. Neither is ground truth, so a difference does not say which one is wrong.",
    "The Richardson number is quoted twice, each with its T', H and U in `richardson`: the canopy mean, and the warmest sheltered pocket below 20 m. Where it is not small, passive heat fails and T' there is only a scale.",
    "0_5m in a name means the average of the lowest 5 m cell (0 to 5 m), not a value at 1.5 m. The air at head height is not resolved.",
    "K changes T' at sheltered facades by almost a factor of two (two-box case), so each difference is given with its range over K (delta_low, delta_high).",
    "The heat fluxes of all directions belong to one hour; only the direction of that hour is a real situation, the others are what-if cases.",
]

# Limits on reading the designs, from lane L1 (runs/logs/L1.md, site files final)
CASE_CAVEATS = {
    "cool": ["cool: the ground flux of courtyard C2 and of the sealed part of the square is cut by 50 %, range 35 to 65 % (delta_cut_low, delta_cut_high). Mocked, sources in runs/logs/L3.md. It removes only about 1.6 % of all heat at wind 140, so its effect is small and local.",
             "cool: without watering the 35 % cut may already be too optimistic.",
             "base treats all ground as sealed, although public data shows plants or soil on about 35 % of the square. base is therefore too warm there, and cool leaves that part unchanged.",
             "The wall heat may be about 8 % low (runs/logs/L3.md)."],
    "gap": ["gap removes a 16.72 m building. Courtyard C2 then opens to the square (about 19 m wide) AND joins a second yard through a passage of about "
            "4.8 m, roughly one output cell. A change in C2 is the effect of both openings and must not be credited to the opening on the square alone."],
    "volume": ["gap removes 5,254 m3 of building and tower adds 14,588 m3. The designs do not hold the same built volume, so this is not a like-for-like "
               "test of which design is better, only of what each change does to the air."],
}


def build(cases):
    """Everything in summary.json, from the files on disk."""
    plane = roof_plane(cases[0])
    sym = symmetry()
    limits, note, measured = noise_floor(cases[0], plane)               # before any design is read
    out = dict(generated=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), source="synthetic" if paths.ROOT != paths.REPO else "files on disk",
               cases={}, comparisons=[], caveats=list(CAVEATS), wind_models={}, richardson={}, inputs={})
    for c in cases:
        out["cases"][c] = {}
        for d in available_main(c):
            p = fl.heat_path(c, d)
            out["inputs"][str(p.relative_to(paths.ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
            h = fl.load_heat(c, d)
            pl = fl.places(c, h.T.shape, h.cell)
            out["cases"][c][str(d)] = ranged(c, d, pl, plane)
            out["richardson"].setdefault(c, {})[str(d)] = dict(canopy=h.meta.get("richardson_bulk"), warmest_pocket=fl.warmest_pocket(h, pl, flush=True), pocket=fl.region_richardson(h, pl["pocket"]) if pl["pocket"] is not None else None, eddy_time_s=h.meta.get("time_scales", {}).get("courtyard_C2", {}).get("eddy_s") or eddy_time(h), time_scales=h.meta.get("time_scales"), provenance=fl.provenance_T(h))
            fl.write_floors(c, d)
            out.setdefault("heat_input", {}).setdefault(c, {})[str(d)] = dict(unit="MW", provenance="mocked", **{k: v / 1e6 for k, v in h.meta.get("power_W", {}).items()})
    out["noise"] = dict(method=note, measured=measured, symmetry=sym, limits={k: {str(d): v for d, v in q.items() if np.isfinite(v)} for k, q in limits.items()})
    for c, ds in [(c, available_main(c)) for c in cases if c not in SAME_WIND] + ([("twobox", [270])] if "twobox" not in cases else []):
        for d in ds:
            q = wind_models(c, d, sym)
            if q:
                out["wind_models"].setdefault(c, {})[str(d)] = q
    out["utci_split"] = [q for q in (utci_split(cases[0], b) for b in cases[1:] if b not in SAME_WIND) if q]
    out["site"], out["weather"] = site_facts(), weather_facts()
    out["geometry_mismatch"] = {c: missing_buildings(c) for c in cases}
    bad = {c: q for c, q in out["geometry_mismatch"].items() if q}
    for c, q in bad.items():
        out["caveats"].insert(0, f"GEOMETRY: the 3D wind of {c} was computed WITHOUT " + ", ".join(f"building {k['id']} ({k['height_m']:.1f} m, {k['area_m2']:.0f} m2)" for k in q)
                              + ". It was in the request, the solver mask has air there. This building closes courtyard C2 to the north-west, so C2 is open in this run and its values do not describe the block as built. The SDK runs contain the building.")
    dirs = available_main(cases[0])
    for b in cases[1:]:
        rows = []
        ref = REFERENCE.get(b, cases[0])
        ref = ref if available_main(ref) else cases[0]
        for d in dirs:
            if d not in available_main(b) or d not in available_main(ref):
                out["caveats"].append(f"{b} has no result for {d} deg")
                continue
            h = fl.load_heat(cases[0], d)
            rows += pair(ref, b, d, fl.places(cases[0], h.T.shape, h.cell), plane, limits, measured, "same frozen wind" if b in SAME_WIND else SNAPSHOT)
        if cases[0] in bad or b in bad or missing_buildings(ref):
            for r in rows:
                r.update(geometry_ok=False)
                r.update(verdict(r))
        out["comparisons"] += rows + mean_rows(rows)
    out["caveats"] += CASE_CAVEATS["gap"] if "gap" in cases else []
    out["caveats"] += CASE_CAVEATS["cool"] if "cool" in cases else []
    out["caveats"] += CASE_CAVEATS["volume"] if {"gap", "tower"} & set(cases) else []
    if len(cases) == 1:
        out["caveats"].append("Only one design has a heat field: there is nothing to compare yet.")
    out.update(primary_metric=PRIMARY, main_direction=main_direction(dirs), roof_plane_m=plane, utci_slope=(fl.utci_slope() or [None])[-1], places={k: pl[k] for k in ("pocket_name", "square_name")})
    return out


def site_facts():
    """Numbers of the designs, read from data/site. Empty when the files are not there."""
    try:
        doc = {c: json.loads((paths.SITE / f"{c}.json").read_text()) for c in ("base", "gap", "tower")}
        g, t = doc["gap"]["meta"]["change"], doc["tower"]["meta"]["change"]
        rows = dict(buildings=(doc["base"]["meta"]["buildings"], "-", "real", "base.json meta"), gap_height=(doc["base"]["buildings"][g["removed"][0]]["height_m"], "m", "real", "base.json, removed parcel"),
                    gap_volume=(g["removed_volume_m3"], "m3", "real", "gap.json meta.change"), tower_old_height=(t["old_height_m"], "m", "real", "tower.json meta.change"),
                    tower_height=(t["height_m"], "m", "mocked", "tower.json meta.change"), tower_volume=(t["added_volume_m3"], "m3", "mocked", "tower.json meta.change"))
    except (FileNotFoundError, KeyError):
        return {}
    return {k: dict(value=v, unit=u, provenance=p, source="data/site/" + s) for k, (v, u, p, s) in rows.items()}


def weather_facts():
    f = paths.WEATHER / "choice.json"
    if not f.exists():
        return {}
    c = json.loads(f.read_text())
    h = c["hours"][c["main_hour"]]
    if "t_air" not in h:
        return {}
    e = lambda v, u: dict(value=v, unit=u, provenance="real", source="data/weather/choice.json, typical year")
    return dict(t_air=e(h["t_air"], "degC"), u_ref=e(h["wind"], "m/s"), hour=e(h["hour"], "h, UTC+1"))


def clean(o):
    """JSON has no NaN."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, np.integer, np.floating)):
        o = o.item()
    return None if isinstance(o, float) and not np.isfinite(o) else o


def write(cases):
    doc = clean(build(cases))
    p = paths.ensure(paths.RESULTS / "summary.json")
    p.write_text(json.dumps(doc, indent=1, allow_nan=False))
    return p, doc


def cases_on_disk():
    real = [c for c in fl.VARIANTS if available_main(c)]
    return real if "base" in real else ["twobox"]


def main(argv=None):
    cases = (sys.argv[1:] if argv is None else argv) or cases_on_disk()
    p, doc = write(cases)
    print(p, "| cases", cases, "| roof plane", doc["roof_plane_m"], "m")
    print("noise:", doc["noise"]["method"])
    for c, ds in doc["cases"].items():
        for d, m in ds.items():
            print(f"{c} {d}: " + ", ".join(f"{k} {v['value']:.3g} [{v['low']:.3g}, {v['high']:.3g}] {v['unit']}" for k, v in m.items()))
    print("missing in the 3D wind:", doc["geometry_mismatch"])
    for c, ds in doc["richardson"].items():
        for d, r in ds.items():
            print(f"Ri {c} {d}: canopy {r['canopy']} | warmest pocket {r['warmest_pocket']}")
    for q in doc.get("utci_split", []):
        print(f"UTCI {q['b']} - {q['a']} (masked {q['masked_share']:.1%}): " + " | ".join(f"{k} total {v['total']:+.2f} shade {v['shade']:+.2f} wind {v['wind']:+.2f}" for k, v in q["zones"].items()))
    for c, ds in doc["wind_models"].items():
        for d, q in ds.items():
            print(f"SDK/3D {c} {d}: r {q['r']:.2f} bias {q['bias']:+.2f} | " + " | ".join(f"{k} SDK {v['sdk']:.2f} 3D {v['solver3d']:.2f} r {v['r']:.2f} floor {v['noise_floor'] or 0:.2f} {'ABOVE' if v['above_noise'] else 'inside'} norm {v.get('ratio_norm', 0):.2f} {'ABOVE' if v.get('above_noise_norm') else 'inside'}" for k, v in q["zones"].items()), {k: v for k, v in q.get("courtyards", {}).items() if not k.startswith("delta_each")})
    for r in doc["comparisons"]:
        print(f"{r['b']:>6s} - {r['a']} {r['direction']!s:>5s} {r['metric']:26s} {r['delta']:+9.3g} K range [{r['delta_low']:+.3g}, {r['delta_high']:+.3g}] floor {r['noise_floor']:8.3g} {r['unit']:7s} flux [{r['delta_flux_low'] or 0:+.2g}, {r['delta_flux_high'] or 0:+.2g}] heights {"" if r.get("same_at_all_heights") is None else r["same_at_all_heights"]} own-wind {r['noise_same_wind'] or 0:.2g} n95 {r['noise_95'] or 0:.2g} mix {r['delta_mixing'] or 0:+.2g} robin {r['delta_robin'] or 0:+.2g} Ri {r['local_Ri'] or 0:.2g} {'RESOLVED' if r['resolved'] else 'INDICATION' if r['indication'] else 'unresolved'}: {r['reason']}")


if __name__ == "__main__":
    warnings.simplefilter("ignore", RuntimeWarning)
    main()
