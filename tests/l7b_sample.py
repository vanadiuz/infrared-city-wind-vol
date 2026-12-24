"""Stand-in web data for the viewer tests (lane L7b), in the format of design/BUILD_BRIEF.md.
usage: python tests/l7b_sample.py <web folder> [--broken]

twobox  : the real two-box wind from disk, no temperature           (tests a case without heat)
base, gap, tower : an INVENTED block with an INVENTED wind and heat field, labelled mocked (tests the comparison)
--broken: also `broken`, whose T.f32 is missing and whose w.f32 is cut short."""
import gzip, json, pathlib, struct, sys
import numpy as np
REPO = pathlib.Path(__file__).resolve().parents[1]
C, NX, NZ, SIZE, U = 5.0, 52, 25, 256.0, 5.0
box = lambda x0, y0, x1, y1, h: {"coordinates": [v for z in (0, h) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)) for v in (*p, z)],
    "indices": [0,2,1,0,3,2,4,5,6,4,6,7,0,1,5,0,5,4,1,2,6,1,6,5,2,3,7,2,7,6,3,0,4,3,4,7], "height_m": h}

def decode(path):
    b = gzip.open(path).read(); n = struct.unpack("<I", b[8:12])[0]; h = json.loads(b[12:12 + n])
    raw = np.frombuffer(b, {"uint8": "u1", "uint16-le": "<u2"}[h["dtype"]], offset=12 + n).reshape(h["nz"], len(h["quantities"]), h["ny"], h["nx"])
    f = np.where(raw == h["invalid"], np.nan, (raw.astype(float) - h["offset"]) * h["scale"]); return h, [f[:, h["quantities"].index(q)] for q in "uvw"]

def write(web, case, d, fields, z, cell, u_ref, prov, lines=None, floors=None, extra=None):
    out = web / case / str(d); out.mkdir(parents=True, exist_ok=True); nz, ny, nx = next(iter(fields.values())).shape; info = {}
    for q, a in fields.items():
        a.astype("<f4").tofile(out / f"{q}.f32"); info[q] = {"file": f"{q}.f32", "min": float(np.nanmin(a)), "max": float(np.nanmax(a)), "unit": "K" if q == "T" else "m/s", "provenance": prov[q]}
    (out / "meta.json").write_text(json.dumps({"nx": nx, "ny": ny, "nz": nz, "cell": cell, "z": list(map(float, z)), "u_ref": u_ref, "fields": info, **(extra or {})}))
    if lines is not None: (out / "lines.json").write_text(json.dumps({"lines": lines}))
    if floors is not None: (out / "floors.json").write_text(json.dumps(floors))

def invented(case):
    """A closed courtyard block, west-east row in the north, one tower. Not physics: smooth shapes with the right signs."""
    b = {"west": box(80, 70, 95, 160, 24), "north": box(95, 145, 175, 160, 24), "east": box(160, 70, 175, 145, 24), "south_a": box(95, 70, 120, 85, 24), "south_b": box(140, 70, 160, 85, 24), "row": box(60, 200, 210, 215, 18), "context": box(-90, 100, -40, 130, 20)}
    if case != "gap": b["south_gap"] = box(120, 70, 140, 85, 24)
    if case == "tower": b["tower"] = box(80, 70, 95, 100, 60)
    return b

def block(web, case):
    b = invented(case); (web / case).mkdir(parents=True, exist_ok=True)
    (web / case / "buildings.json").write_text(json.dumps({"meta": {"size_m": 256, "source": "invented block for viewer tests", "provenance": "mocked"}, "buildings": b}))
    c = (np.arange(NX) + .5) * C; z = (np.arange(NZ) + .5) * C; Z, Y, X = np.meshgrid(z, c, c, indexing="ij"); solid = np.zeros(Z.shape, bool)
    for m in b.values():
        p = np.array(m["coordinates"]).reshape(-1, 3); lo, hi = p.min(0), p.max(0); solid |= (X > lo[0]) & (X < hi[0]) & (Y > lo[1]) & (Y < hi[1]) & (Z < hi[2])
    for d in (90, 270):
        s = 1 if d == 270 else -1; h = 60 if case == "tower" else 24; mid = 87.5 if case == "tower" else 127.5
        w = 1.8 * np.exp(-((X - 76 if s > 0 else X - 180) / 14) ** 2 - ((Z - h) / 16) ** 2 - ((Y - 110) / 45) ** 2) - 1.1 * np.exp(-((X - (150 if s > 0 else 105)) / 22) ** 2 - ((Z - h * .6) / 14) ** 2 - ((Y - 110) / 35) ** 2)
        sp = U * (Z / 10) ** .2 * (1 - .75 * np.exp(-((Z / 26) ** 4)) * np.exp(-((Y - 115) / 60) ** 4) * (np.abs(X - 127) < 60)); lee = np.clip(s * (X - mid), 0, None)
        T = (3.2 if case != "gap" else 2.5) * np.exp(-Z / 14) * (.25 + np.exp(-((X - 127) / 34) ** 2 - ((Y - 115) / 32) ** 2)) + 1.1 * np.exp(-((Z - h) / 12) ** 2 - ((Y - 110) / 40) ** 2) * (lee > 0) * np.exp(-lee / 60)
        f = {k: np.where(solid, np.nan, a) for k, a in {"speed": np.hypot(sp, w), "w": w, "T": T}.items()}
        n = np.zeros_like(solid); n[:, 1:] |= solid[:, :-1]; n[:, :-1] |= solid[:, 1:]; n[:, :, 1:] |= solid[:, :, :-1]; n[:, :, :-1] |= solid[:, :, 1:]; n &= ~solid; fl = []
        for i in range(1, 40):
            k = int((i - .5) * 3 // C)
            if not n[k].any(): break
            q = f["T"][k][n[k]]; fl.append({"floor": i, "z_m": (i - .5) * 3, "level": k, "cells": int(q.size), "T_mean": round(float(q.mean()), 3), "T_p90": round(float(np.percentile(q, 90)), 3)})
        lines = [{"p": [[round(float(x if s > 0 else 260 - x), 1), float(y + 6 * np.sin(x / 40)), float(zz + 14 * np.exp(-((x - 85) / 40) ** 2))] for x in range(2, 258, 6)], "s": [round(float(U * (zz / 10) ** .2), 2)] * 43} for y in range(20, 250, 22) for zz in (28, 45, 70)]
        write(web, case, d, f, z, C, U, {"speed": "mocked", "w": "mocked", "T": "mocked"}, lines, {"floors": fl})

def twobox(web, case="twobox", src=REPO):
    h, uvw = decode(src / "results/twobox/wind/field3d_270.bin.gz"); u, v, w = (a * U for a in uvw); raw = json.loads((src / "results/twobox/wind/lines_270.json").read_text()); W, S, E, N = h["bounds"]
    lines = [{"p": [[round((x - W) / (E - W) * SIZE, 1), round((y - S) / (N - S) * SIZE, 1), zz] for x, y, zz in L["p"][::2]], "s": [round(q * U, 2) for q in L["s"][::2]]} for L in raw["lines"][:140] if len(L["p"]) > 6]
    k = sum(np.array(h["levels_m"]) <= 125); (web / case).mkdir(parents=True, exist_ok=True); (web / case / "buildings.json").write_bytes((src / "data/site/twobox.json").read_bytes())
    write(web, case, 270, {"speed": np.sqrt(u**2 + v**2 + w**2)[:k], "w": w[:k]}, h["levels_m"][:k], h["cell_m"], U, {"speed": "real", "w": "real"}, lines)

def make(web, broken=False):
    web = pathlib.Path(web); cases = []
    for c, label in (("base", "As built"), ("gap", "Gap"), ("tower", "Tower")): block(web, c); cases.append({"id": c, "label": label, "directions": [90, 270], "has_heat": True})
    twobox(web); cases.append({"id": "twobox", "label": "Two-box test", "directions": [270], "has_heat": False})
    if broken:
        block(web, "broken"); (web / "broken/270/T.f32").unlink(); p = web / "broken/270/w.f32"; p.write_bytes(p.read_bytes()[:-400]); cases.append({"id": "broken", "label": "Broken test", "directions": [270], "has_heat": True})
    (web / "index.json").write_text(json.dumps({"cases": cases})); return web

if __name__ == "__main__": make(sys.argv[1], "--broken" in sys.argv); print("sample written to", sys.argv[1])
