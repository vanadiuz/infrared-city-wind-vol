"""L7a: lane files -> results/web/, in the format of design/BUILD_BRIEF.md.

usage: PYTHONPATH=src python -m heatvol.webexport [case ...]     (no case: every site that has a 3D wind field)

Values are copied, never resampled or smoothed: float32 [z,y,x], row 0 south, column 0 west, NaN = solid.
Only streamlines are smoothed (5-point mean, see tile_lines); no number is computed from a line.
results/web/<case>/sources.json holds the SHA-256 of every input. It is removed first and written last, so a case
without it is an unfinished export. floors.json belongs to L6 and is never touched here."""
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time

import numpy as np

from . import field3d, paths

RANK = {"mocked": 0, "model": 1, "real": 2}                          # the weakest input wins
LABELS = {"base": "As built", "gap": "Gap in the block", "tower": "One taller building", "cool": "Greener ground", "empty": "Empty site (test)",
          "twobox": "Two boxes (synthetic test)", "mirror": "Mirrored (test)", "rot90": "Rotated 90 deg (test)"}
ORDER = list(LABELS)
BORROW = {"cool": "base"}                                           # contract item 14: own heat, buildings and wind of base
HEAT_KEYS = ("K", "budget", "richardson", "richardson_bulk", "richardson_pocket", "richardson_slow_quarter", "provenance", "note")
CASE = re.compile(r"[a-z0-9_-]{1,40}")
web = lambda: paths.RESULTS / "web"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
rel = lambda p: str(p.relative_to(paths.ROOT))


def weakest(labels):
    """Anything that is not one of the three contract labels counts as mocked."""
    return min((x if x in RANK else "mocked" for x in labels), key=RANK.get, default="mocked")


def clean(x):
    """JSON has no NaN or infinity: they become null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x.item() if isinstance(x, np.generic) else x


def write(path, blob):
    """Replace in one step: a reader sees the old file or the new one, never a part."""
    if not isinstance(blob, bytes):
        blob = json.dumps(clean(blob), separators=(",", ":"), allow_nan=False).encode()
    part = paths.ensure(path).with_name(f".{path.name}.{os.getpid()}.part")
    part.write_bytes(blob)
    os.replace(part, path)


def main_files(folder, pattern):
    """{direction: path}. The pattern keeps out the coarse tier (.lo) and sensitivity runs (T_270__K5.npz)."""
    hits = ((re.fullmatch(pattern, p.name), p) for p in folder.glob("*"))
    return {int(m[1]): p for m, p in hits if m}


def inputs_of(case):
    """Every file that decides what the export of a case looks like. The server uses the same list to spot stale data."""
    base = BORROW.get(case, case)
    src = paths.RESULTS / base
    wind = main_files(src / "wind", r"field3d_(\d{1,3})\.bin\.gz")
    heat = {d: p for d, p in main_files(paths.RESULTS / case / "heat", r"T_(\d{1,3})\.npz").items() if d in wind}
    lines = {d: p for d, p in main_files(src / "wind", r"lines_(\d{1,3})\.json").items() if d in wind}
    return {"site": paths.SITE / f"{base}.json", "run": src / "wind/wind.json", "wind": wind, "heat": heat, "lines": lines}


def sites():
    """Case names. data/site/ also holds helper files such as zones.json, which are not cases."""
    own = {p.stem for p in paths.SITE.glob("*.json") if "buildings" in json.loads(p.read_text())}
    return sorted(own | {c for c, base in BORROW.items() if base in own and (paths.RESULTS / c / "heat").is_dir()})


def flat(inp):
    single = [p for p in (inp["site"], inp["run"]) if p.is_file()]
    return single + [p for k in ("wind", "heat", "lines") for p in inp[k].values()]


def run_speed(path, direction):
    """10 m speed of the 3D run, from wind.json."""
    if path.is_file():
        for h in json.loads(path.read_text()).get("hours", []):
            if h["bearing"] == direction:
                return float(h["u_ref_ms"])
    return None


def read_heat(path, case, direction, run_u):
    """T on the wind grid, its meta and the wind speed it was solved for. Any mismatch is an error, not a repair."""
    with np.load(path, allow_pickle=False) as f:
        T, z, cell, meta = f["T"], f["z"], float(f["cell"]), json.loads(str(f["meta"]))
        uvw = [f[k].astype(float) for k in "uvw"]
    one = field3d.load_wind(case, direction, 1.0)
    if T.shape != one.u.shape or cell != one.cell or not np.allclose(z, one.z):
        raise ValueError(f"{path}: T {T.shape} is not on the wind grid {one.u.shape} up to {one.z[-1]} m")
    extra = np.isfinite(T) & ~one.fluid
    if extra.any():
        raise ValueError(f"{path}: {extra.sum()} solid cells hold a temperature, the contract wants NaN")
    # the solver stores its own (projected) wind: its size tells which 10 m speed was really used
    a = np.stack([one.u, one.v, one.w])
    b = np.stack(uvw)
    ok = np.isfinite(a) & np.isfinite(b)
    used = float((a[ok] * b[ok]).sum() / (a[ok] ** 2).sum())
    u_ref = meta.get("u_ref") or run_u
    if not u_ref or abs(used / u_ref - 1) > 0.1:
        raise ValueError(f"{path}: solved with about {used:.2f} m/s at 10 m, but u_ref says {u_ref}")
    return T, meta, float(u_ref)


def tile_lines(raw, bounds, size, u_ref):
    """lon/lat -> tile metres, speed ratio -> m/s. Order is kept: the first k lines are a fair sample.
    The API rounds to 5 decimals (about 1 m), so positions get a 5-point running mean, then every second point is kept."""
    if raw.get("units") != "ratio":
        raise ValueError(f"streamline speed in {raw.get('units')}, expected ratio")
    W, S, E, N = bounds
    out = []
    for line in raw["lines"]:
        p, s = np.array(line["p"], float), np.array(line["s"], float) * u_ref
        if len(p) < 6 or not (np.isfinite(p).all() and np.isfinite(s).all()):
            continue
        xyz = np.c_[(p[:, 0] - W) / (E - W) * size, (p[:, 1] - S) / (N - S) * size, p[:, 2]]
        pad = np.pad(xyz, ((2, 2), (0, 0)), "edge")
        xyz = np.stack([np.convolve(pad[:, k], np.ones(5) / 5, "valid") for k in range(3)], 1)
        out.append({"p": np.round(xyz[::2], 1).tolist(), "s": np.round(s[::2], 2).tolist()})
    return {"lines": out}


def check_bounds(bounds, meta, name):
    """Streamlines use the bounds of the field file. They must describe the same square as the site file."""
    W, S, E, N = bounds
    k = math.pi / 180 * 6371008.8
    c = math.cos(math.radians((S + N) / 2))
    size, sw = float(meta["size_m"]), meta["sw_lonlat"]
    if max(abs((E - W) * k * c - size), abs((N - S) * k - size)) > 0.01 * size:
        raise ValueError(f"{name}: bounds do not span {size} m")
    if max(abs(sw[0] - W) * k * c, abs(sw[1] - S) * k) > 2:
        raise ValueError(f"{name}: south-west corner differs from the site file by more than 2 m")


def export(case):
    if not CASE.fullmatch(case):
        raise ValueError(f"bad case name {case!r}")
    inp, wind_case = inputs_of(case), BORROW.get(case, case)
    if not inp["site"].is_file():
        raise FileNotFoundError(f"{case}: no {rel(inp['site'])}")
    if not inp["wind"]:
        raise FileNotFoundError(f"{case}: no 3D wind field yet")
    if wind_case != case and not inp["heat"]:
        raise FileNotFoundError(f"{case}: no heat field of its own yet")
    hashes = {rel(p): sha(p) for p in flat(inp)}                     # before reading: a later change shows as stale
    site = json.loads(inp["site"].read_text())
    out = web() / case
    (out / "sources.json").unlink(missing_ok=True)
    write(out / "buildings.json", inp["site"].read_bytes())
    heat_info, notes = {}, [f"buildings and wind of {wind_case}"] if wind_case != case else []
    for d, wind_file in sorted(inp["wind"].items()):
        h = field3d.load(wind_file)[0]
        check_bounds(h["bounds"], site["meta"], wind_file.name)
        u_ref, T = run_speed(inp["run"], d), None
        if d in inp["heat"]:
            T, hm, u_ref = read_heat(inp["heat"][d], wind_case, d, u_ref)
        if not u_ref:
            raise ValueError(f"{case} {d}: no 10 m speed in wind.json")
        w = field3d.load_wind(wind_case, d, u_ref)
        kind = "mocked" if h.get("source") == "synthetic" else "real"
        todo = {"speed": (field3d.speed(w), "m/s", kind), "w": (w.w, "m/s", kind)}
        if T is not None:
            prov = hm.get("provenance") or {}
            todo["T"] = (T, "K", weakest([*prov.values(), kind]) if prov else "mocked")
            heat_info[d] = {k: hm.get(k) for k in HEAT_KEYS}
            lost = int((w.fluid & ~np.isfinite(T)).sum())
            if lost:
                notes.append(f"{d}: {lost} air cells have no temperature")
        fields = {}
        for name, (a, unit, label) in todo.items():
            a = np.asarray(a, "<f4")
            write(out / str(d) / f"{name}.f32", a.tobytes())
            fields[name] = {"file": f"{name}.f32", "min": float(np.nanmin(a)), "max": float(np.nanmax(a)),
                            "unit": unit, "provenance": label}
        if T is None:
            (out / str(d) / "T.f32").unlink(missing_ok=True)
        lines = {"lines": []}
        if d in inp["lines"]:
            lines = tile_lines(json.loads(inp["lines"][d].read_text()), h["bounds"], float(site["meta"]["size_m"]), u_ref)
        else:
            notes.append(f"{d}: no streamlines")
        write(out / str(d) / "lines.json", lines)
        nz, ny, nx = w.u.shape
        write(out / str(d) / "meta.json", {"nx": nx, "ny": ny, "nz": nz, "cell": w.cell, "z": w.z.tolist(),
                                           "u_ref": u_ref, "fields": fields})
    for old in out.glob("*/"):                                       # a direction that no longer exists
        if old.name.isdigit() and int(old.name) not in inp["wind"]:
            shutil.rmtree(old)
    entry = {"id": case, "label": LABELS.get(case, case), "directions": sorted(inp["wind"]), "has_heat": bool(heat_info)}
    write(out / "sources.json", {"built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "entry": entry,
                                 "inputs": hashes, "heat": heat_info, "notes": notes})
    write_index()
    return entry, notes


def exported():
    """{case: sources.json} of all finished exports, contract order first."""
    found = {p.parent.name: json.loads(p.read_text()) for p in web().glob("*/sources.json")}
    return dict(sorted(found.items(), key=lambda c: (ORDER.index(c[0]) if c[0] in ORDER else len(ORDER), c[0])))


def write_index():
    write(web() / "index.json", {"cases": [s["entry"] for s in exported().values()]})


def stale(case, sources):
    """What changed since the export: changed, vanished and new inputs, and L6 floors older than the heat field."""
    now = {rel(p): p for p in flat(inputs_of(case))}
    then = sources["inputs"]
    if not any(n.startswith("results/") for n in now):               # a checkout without the raw wind and heat files: nothing to compare with
        then = {n: h for n, h in then.items() if not n.startswith("results/")}
    out = [f"changed: {n}" for n, p in now.items() if n in then and sha(p) != then[n]]
    out += [f"gone: {n}" for n in then if n not in now] + [f"new: {n}" for n in now if n not in then]
    for d, p in inputs_of(case)["heat"].items():
        f = web() / case / str(d) / "floors.json"
        if f.is_file() and f.stat().st_mtime < p.stat().st_mtime:
            out.append(f"older than the heat field: {rel(f)}")
    return out


def missing(case, entry):
    """Files named by the format that are not there."""
    out = [] if (web() / case / "buildings.json").is_file() else ["buildings.json"]
    for d in entry["directions"]:
        folder = web() / case / str(d)
        try:
            names = [f["file"] for f in json.loads((folder / "meta.json").read_text())["fields"].values()] + ["lines.json"]
        except (OSError, ValueError):
            names = ["meta.json"]
        out += [f"{d}/{n}" for n in names if not (folder / n).is_file()]
    return out


def main(names):
    asked = bool(names)
    bad = 0
    for case in names or sites():
        try:
            entry, notes = export(case)
        except FileNotFoundError as e:
            print(f"skipped  {e}")
            bad += asked
        except ValueError as e:
            print(f"FAILED   {case}: {e}")
            bad += 1
        else:
            kb = sum(p.stat().st_size for p in (web() / case).rglob("*") if p.is_file()) / 1024
            print(f"exported {case}: directions {entry['directions']}, heat {entry['has_heat']}, {kb:.0f} kB", *notes, sep="  ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
