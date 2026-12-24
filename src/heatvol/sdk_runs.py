"""L3: every SDK call of the project. `plan` is free. `run` spends tokens under a cap. Nothing on disk is run twice.

    python -m heatvol.sdk_runs plan base gap tower
    python -m heatvol.sdk_runs run  base gap tower
"""
import datetime
import gzip
import json
import os
import sys

import numpy as np

from .paths import RESULTS, RUNS, WEATHER, ensure
from .site import CENTRE, SIZE, load_case
from .weather import DIRECTIONS

LANE_CAP = 10_000        # tokens for the whole project, contract
TOKENS = RUNS / "TOKENS.jsonl"
MAIN, CALM = "hot-windy", "hot-calm"
UNITS = {"wind": "m/s", "utci": "degC", "walls": "degC", "solar": "as delivered"}


def client():
    from infrared_sdk import InfraredClient
    if "api-test" not in os.environ.get("INFRARED_BASE_URL", ""):
        raise RuntimeError("INFRARED_BASE_URL must be the staging address")
    return InfraredClient()


def hour_record(name):
    return json.loads((WEATHER / f"{name}.json").read_text())


def meshes(case):
    b, meta = load_case(case)
    return {k: {"coordinates": m["coordinates"], "indices": m["indices"]} for k, m in b.items()}, meta


def weather_args(c, rec, h0, h1):
    from infrared_sdk.models import Location
    from .weather import period
    m, d = rec["date"]
    p = period(m, d, h0, h1)
    rows = c.weather.filter_weather_data(identifier=rec["station_uuid"], time_period=p)
    if len(rows) != h1 - h0 + 1:
        raise ValueError(f"{len(rows)} weather rows for hours {h0} to {h1}")
    return dict(location=Location(latitude=CENTRE[0], longitude=CENTRE[1]), time_period=p, weather_data=rows)


def vapour_pressure_sat(t):
    return 6.1094 * np.exp(17.625 * t / (t + 243.04))        # hPa, Magnus


def warmer(req, dt):
    """Same request, air temperature + dt, vapour pressure unchanged: heat from a wall adds no moisture."""
    t = np.array(req.dry_bulb_temperature, float)
    rh = np.array(req.relative_humidity, float) * vapour_pressure_sat(t) / vapour_pressure_sat(t + dt)
    return req.model_copy(update={"dry_bulb_temperature": (t + dt).tolist(), "relative_humidity": rh.tolist()})


FIELDS = {"dry_bulb_temperature": "t_air", "relative_humidity": "rh", "wind_speed": "wind", "precipitation": "rain",
          "horizontal_infrared_radiation_intensity": "ir_sky", "diffuse_horizontal_radiation": "dhi",
          "direct_normal_radiation": "dni", "global_horizontal_radiation": "ghi"}


def align(req, rec):
    """Weather of hour h with the sun of hour h. See weather.read_year for the one-hour offset of the service."""
    new = {}
    for f, key in FIELDS.items():
        old = getattr(req, f, None)
        if old is None:
            continue
        if len(old) not in (1, 24):
            raise ValueError(f"{f}: {len(old)} values, expected 1 or 24")
        new[f] = [rec["day"][key][rec["hour"]]] if len(old) == 1 else list(rec["day"][key])
    if getattr(req, "weather_history", None):
        h = req.weather_history
        new["weather_history"] = {k: rec["before"][FIELDS[k.replace("-", "_")]] for k in h}
    out = req.model_copy(update=new)
    if getattr(req, "_wind_direction", None):        # private in the SDK, read by physics="advanced-wind" only
        out._wind_direction = list(rec["day"]["wind_dir"])
    return out


def requests(c, case, directions=DIRECTIONS):
    """name -> (request, needs trees and ground, hour id). One hour for maps, the whole day for walls.
    The calm hour (counter-example) is run for `base` only."""
    from infrared_sdk import (SolarRadiationModelBaseRequest, SolarRadiationModelRequest,
                              WallSurfaceTemperatureBaseRequest, WallSurfaceTemperatureRequest, WindModelRequest)
    from infrared_sdk.analyses.types import UtciModelBaseRequest, UtciModelRequest
    out = {}
    for hid in (MAIN, CALM) if case == "base" else (MAIN,):
        rec = hour_record(hid)
        h = rec["hour"]
        now, day = weather_args(c, rec, h, h), weather_args(c, rec, 0, 23)
        if hid == MAIN:
            for d in directions:
                out[f"wind_{d}"] = (WindModelRequest(analysis_type="wind-speed", wind_speed=rec["wind"],
                                                     wind_direction=d), False, hid)
        utci = UtciModelRequest.from_weatherfile_payload(
            payload=UtciModelBaseRequest(analysis_type="thermal-comfort-index", physics="advanced"), **now)
        utci = align(utci, rec)
        out[f"utci_{hid}"] = (utci, True, hid)
        local = UtciModelRequest.from_weatherfile_payload(
            payload=UtciModelBaseRequest(analysis_type="thermal-comfort-index", physics="advanced-wind"), **now)
        out[f"utci_wind_{hid}"] = (align(local, rec), True, hid)
        if hid == MAIN:
            out[f"utci_{hid}__Tp1"] = (warmer(utci, 1.0), True, hid)
        out[f"walls_{hid}"] = (align(WallSurfaceTemperatureRequest.from_weatherfile_payload(
            payload=WallSurfaceTemperatureBaseRequest(analysis_type="wall-surface-temperature"), **day), rec), True, hid)
        out[f"solar_ground_{hid}"] = (align(SolarRadiationModelRequest.from_weatherfile_payload(
            payload=SolarRadiationModelBaseRequest(analysis_type="solar-radiation"), **now), rec), True, hid)
    return out


def layers(c, polygon):
    """Public trees and ground. Fetched once and reused, so every case sees the same surroundings."""
    path = RESULTS / "_shared" / "layers.json"
    if not path.exists():
        d = {"vegetation": c.vegetation.get_area(polygon).features,
             "ground_materials": c.ground_materials.get_area(polygon).layers}
        ensure(path).write_text(json.dumps(d, default=str))
    return json.loads(path.read_text())


def spent():
    """Every submitted run counts with its estimate, also a failed one: the real charge is not reported to us."""
    return sum(json.loads(x)["tokens"] for x in TOKENS.read_text().splitlines()) if TOKENS.exists() else 0.0


def log(rec):
    with open(ensure(TOKENS), "a") as f:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"), **rec}) + "\n")


def plan(case, c=None, reqs=None):
    """Free. {name: tokens} for everything not on disk yet."""
    c = c or client()
    buildings, meta = meshes(case)
    shared = layers(c, meta["polygon"])
    out = {}
    for name, (req, full, _) in (reqs or requests(c, case)).items():
        if (RESULTS / case / "sdk" / f"{name}.npz").exists():
            continue
        p = c.preview_area(meta["polygon"], payload=req, exact=True, buildings=buildings, **(shared if full else {}))
        out[name] = p.estimated_cost_tokens
    return out


def to_npz(name, result, path, meta):
    """grid [y, x] (row 0 south) plus meta as JSON. Wall runs add one row per wall group and `profile` [24, group]."""
    meta = {**meta, "warnings": [str(w) for w in (result.warnings or [])], "row0": "south", "col0": "west"}
    grid, n = np.asarray(result.physical_grid(), float), int(SIZE)
    if np.isfinite(grid[n:]).any() or np.isfinite(grid[:, n:]).any():
        raise ValueError(f"{name}: values outside the {n} m site")
    data = {"grid": grid[:n, :n]}                           # thermal runs come back as 512 x 512, three quarters empty
    if name.startswith("walls"):
        w = result.wall_surface_temperature
        if w is None or w.daily_profile is None or w.daily_profile.shape != (24, len(w)):
            raise ValueError(f"{name}: no daily profile per wall group, keep the raw result and look at it")
        data.update({k.replace("-", "_"): np.asarray(v) for k, v in w.summary_columns().items()})
        data["profile"] = np.asarray(w.daily_profile)
        meta["grid_note"] = "UTCI, mean of 24 h"
        meta["legend"] = "profile = outside surface temperature per hour and wall group"
    if getattr(result, "bounds", None) is not None:
        meta["bounds_delivered"] = [float(b) for b in np.ravel(result.bounds)]
    data = {k: (v.astype(str) if v.dtype == object else v) for k, v in data.items()}
    np.savez_compressed(ensure(path), meta=np.array(json.dumps(meta, default=str)), **data)


def save_raw(result, path):
    """The delivered result, written before anything can refuse it: a failed check must not cost a second run."""
    with gzip.open(ensure(path), "wt") as f:
        json.dump(result.to_dict(), f, default=str)


def load_raw(path):
    from infrared_sdk.tiling._area_result_type import AreaResult
    with gzip.open(path, "rt") as f:
        return AreaResult.from_dict(json.load(f))


def load(case, name):
    """(grid, meta) of a finished run."""
    with np.load(RESULTS / case / "sdk" / f"{name}.npz") as d:
        return d["grid"], json.loads(str(d["meta"]))


def run(case, only=None):
    """Spends tokens. Only lane L3, only after `plan` was read."""
    c = client()
    reqs = {k: v for k, v in requests(c, case).items() if only is None or k in only}
    todo = plan(case, c, reqs)
    if any(v is None for v in todo.values()):
        raise RuntimeError(f"no estimate for {[k for k, v in todo.items() if v is None]}: a missing estimate is not zero")
    if spent() + sum(todo.values()) > LANE_CAP:
        raise RuntimeError(f"{spent()} spent + {sum(todo.values())} planned is above {LANE_CAP}")
    buildings, site = meshes(case)
    shared = layers(c, site["polygon"])
    for name, tokens in todo.items():
        req, full, hid = reqs[name]
        rec = hour_record(hid)
        entry = {"case": case, "run": name, "tokens": tokens, "basis": "estimate"}
        raw = RESULTS / case / "sdk" / "raw" / f"{name}.json.gz"
        if raw.exists():
            raise RuntimeError(f"{raw} is already paid for: convert it with to_npz(load_raw(...)) or move it away")
        try:
            r = c.run_area_and_wait(req, site["polygon"], buildings=buildings, max_tokens=int(tokens * 1.5 + 1),
                                    retries=0, on_progress=lambda s: None, **(shared if full else {}))
        except BaseException as e:
            log({**entry, "status": f"failed: {type(e).__name__}"})
            raise
        save_raw(r, raw)
        log({**entry, "status": "ok", "warnings": len(r.warnings or [])})
        weather = {k: rec[k] for k in ("date", "hour", "t_air", "rh", "wind", "wind_dir", "ghi", "dni", "dhi")}
        if name.endswith("__Tp1"):
            weather["t_air"] += 1.0
            weather["rh"] = float(req.relative_humidity[rec["hour"]])
        if name.startswith("wind_"):
            weather["wind_dir"] = int(name[5:])
        to_npz(name, r, RESULTS / case / "sdk" / f"{name}.npz",
               {"case": case, "run": name, "hour": rec["hour"], "hour_id": hid, "unit": UNITS[name.split("_")[0]],
                "weather": weather, "physics": getattr(req, "physics", None), "tokens": tokens, "provenance": "model", "note": "Infrared SDK 1.3 preview, staging",
                "trees_and_ground": full})
        print(case, name, tokens, "warnings:", r.warnings)
    return sum(todo.values())


if __name__ == "__main__":
    action, names = sys.argv[1], sys.argv[2:]
    if action not in ("plan", "run"):
        sys.exit("plan or run")
    for name in names:
        if action == "plan":
            p = plan(name)
            print(name, json.dumps(p), "total", sum(v or 0 for v in p.values()))
        else:
            print(name, "tokens", run(name), "spent in total", spent())
