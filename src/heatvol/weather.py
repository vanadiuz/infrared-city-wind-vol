"""L3: pick the hot day from the station file and write data/weather/<hour>.json and choice.json. Hours are local STANDARD time."""
import datetime
import json
import math

import numpy as np

from .paths import WEATHER, ensure
CENTRE = (48.22322, 16.38653)                          # lat, lon, contract

STATION = "d7ea920c-46cc-4f17-ba93-1c59196e65a4"     # AUT_WI_Wien-Innere.Stadt.110340_TMYx.2009-2023
SITE_ELEVATION = 162.0                               # m above the Adriatic, city contour lines
KEYS = {"t_air": "dryBulbTemperature", "rh": "relativeHumidity", "wind": "windSpeed", "wind_dir": "windDirection",
        "ghi": "globalHorizontalRadiation", "dni": "directNormalRadiation", "dhi": "diffuseHorizontalRadiation",
        "ir_sky": "horizontalInfraredRadiationIntensity", "rain": "liquidPrecipitationDepth"}


def period(month, day, h0, h1):
    from infrared_sdk.models import TimePeriod
    return TimePeriod(start_month=month, start_day=day, start_hour=h0, end_month=month, end_day=day, end_hour=h1)


def read_year(client=None, station=STATION):
    """Whole-year request: row h of a day holds the radiation of the sun at h:00 and the temperature of EPW hour h.
    TRAP (runs/logs/L3-offset.md): a request for one day returns every column one row later than this one does.
    The SDK model puts the sun at h:00, so the standard builder joins the sun of h with the radiation of h+1.
    sdk_runs.align sends the rows of the whole-year request instead."""
    from infrared_sdk import InfraredClient
    from infrared_sdk.models import TimePeriod
    client = client or InfraredClient()
    whole = TimePeriod(start_month=1, start_day=1, start_hour=0, end_month=12, end_day=31, end_hour=23)
    rows = client.weather.filter_weather_data(identifier=station, time_period=whole)
    if len(rows) != 8760:
        raise ValueError(f"{len(rows)} hours, expected 8760")
    year = {k: np.array([np.nan if getattr(r, f) is None else getattr(r, f) for r in rows], float)
            for k, f in KEYS.items()}
    gaps = {k: int(np.isnan(v).sum()) for k, v in year.items() if np.isnan(v).any()}
    if gaps:
        raise ValueError(f"gaps in the station file: {gaps}")
    return year


def day_slice(month, day):
    i = (datetime.date(2023, month, day) - datetime.date(2023, 1, 1)).days * 24
    return slice(i, i + 24)


def hottest_day(year):
    """Highest daily mean, the rule of the SDK guide."""
    i = int(year["t_air"].reshape(-1, 24).mean(1).argmax())
    d = datetime.date(2023, 1, 1) + datetime.timedelta(days=i)
    return d.month, d.day


def calm_hot_day(year, t_max=32.0, hours=range(12, 17)):
    """Among days that reach t_max: the one with the lowest mean wind around noon and no calm hour."""
    t = year["t_air"].reshape(-1, 24)
    w = year["wind"].reshape(-1, 24)[:, list(hours)]
    ok = np.where((t.max(1) >= t_max) & (w.min(1) > 0))[0]
    i = int(ok[np.argmin(w[ok].mean(1))])
    d = datetime.date(2023, 1, 1) + datetime.timedelta(days=i)
    return d.month, d.day


def angle(a, b):
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def rose(year, t_max=30.0, hours=range(9, 21)):
    """Directions and speeds of the daytime hours of days that reach t_max."""
    hot = np.repeat(year["t_air"].reshape(-1, 24).max(1) >= t_max, 24)
    use = hot & np.isin(np.arange(8760) % 24, list(hours)) & (year["wind"] > 0)
    return year["wind_dir"][use], year["wind"][use]


def coverage(directions, year):
    d, _ = rose(year)
    err = np.min([angle(d, x) for x in directions], axis=0)
    return {"hours": int(d.size), "mean_error_deg": float(err.mean()), "share_within_22p5": float((err <= 22.5).mean())}


def nearest_run(direction, runs):
    """Which 3D direction stands for an hour, and how far off it is."""
    best = min(runs, key=lambda r: float(angle(direction, r)))
    return int(best), float(angle(direction, best))


def sun(month, day, hour, lat=CENTRE[0], lon=CENTRE[1], zone=1.0):
    """(elevation, azimuth) in degrees at clock time `hour`:00. Row h of the station file is the state at h:00:
    DNI sin(el) + DHI matches GHI to 4 W/m2 rms there, and only to 28 W/m2 half an hour away. Spencer series."""
    n = datetime.date(2023, month, day).timetuple().tm_yday
    g = 2 * math.pi / 365 * (n - 1 + (hour - 12) / 24)
    eot = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    dec = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
           + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    solar = hour + (4 * (lon - 15 * zone) + eot) / 60
    h, p = math.radians(15 * (solar - 12)), math.radians(lat)
    el = math.asin(math.sin(p) * math.sin(dec) + math.cos(p) * math.cos(dec) * math.cos(h))
    az = math.atan2(math.sin(h), math.cos(h) * math.sin(p) - math.tan(dec) * math.cos(p))
    return math.degrees(el), (math.degrees(az) + 180) % 360


def save_hours(runs):
    """hot-windy (hottest day, 15 h) and hot-calm (calm hot day, 14 h), with the 3D direction that stands for each."""
    year = read_year()
    out = {}
    for name, (m, d), h in (("hot-windy", hottest_day(year), 15), ("hot-calm", calm_hot_day(year), 14)):
        s = day_slice(m, d)
        row = {k: float(v[s][h]) for k, v in year.items()}
        run, off = nearest_run(row["wind_dir"], runs)
        el, az = sun(m, d, h)
        rec = {"id": name, "hour": h, "clock": "local standard time (UTC+1), summer clock is +1 h",
               **row, "run_direction": run, "direction_error_deg": off, "sun_elevation": el, "sun_azimuth": az,
               "station": "AUT_WI_Wien-Innere.Stadt.110340_TMYx.2009-2023", "station_uuid": STATION,
               "provenance": "real", "note": "typical-year station data",
               "day": {k: v[s].tolist() for k, v in year.items()}, "date": [m, d],
               "before": {k: v[s.start - 36:s.start].tolist() for k, v in year.items()}}      # 36 h of history
        ensure(WEATHER / f"{name}.json").write_text(json.dumps(rec))
        out[name] = rec
    return out, coverage(runs, year)


DIRECTIONS = (140, 320, 230, 50)      # where the wind comes FROM; for the 3D runs and the SDK wind maps
CANOPY = (0.3, 0.4)                   # street-level speed / 10 m speed, ASSUMED for the estimate below


def richardson_estimate(wind10, t_excess_at_5=1.0, height=20.0):
    """Estimate BEFORE any run: Ri = g T' H / (T0 U^2), U = CANOPY * 10 m wind, T' = 1 K at 5 m/s and ~ 1/U.
    All three inputs are assumptions (mocked). The value that counts comes from transport.solve."""
    from .types import G, T0
    t = t_excess_at_5 * 5.0 / wind10
    lo, hi = (G * t * height / (T0 * (c * wind10) ** 2) for c in reversed(CANOPY))
    return {"low": round(lo, 2), "high": round(hi, 2), "t_excess_K": round(t, 2), "height_m": height,
            "canopy_speed_ratio": list(CANOPY), "provenance": "mocked", "note": "estimate before the runs"}


def write_choice(runs=DIRECTIONS):
    recs, cov = save_hours(runs)
    keep = ("id", "date", "hour", "clock", *KEYS, "run_direction", "direction_error_deg", "sun_elevation", "sun_azimuth")
    hours = {k: {**{f: r[f] for f in keep}, "richardson_estimate": richardson_estimate(r["wind"])} for k, r in recs.items()}
    hours["hot-windy"].update(role="main", reason="Hottest daily mean of the typical year. At 15 h it is 33.7 degC with "
                              "5 m/s and a high sun: hot and windy enough for passive heat to be defensible, not certain.")
    hours["hot-calm"].update(role="counter-example", reason="Hot day (32.3 degC) with the weakest wind around noon, 2 m/s. "
                             "Heat matters most here, but buoyancy drives the air, so the passive assumption fails.")
    main = hours["hot-windy"]
    doc = {"main_hour": "hot-windy", "t_air_C": main["t_air"], "wind_speed_10m": main["wind"], "directions": list(runs),
           "hours": hours, "direction_coverage": cov,
           "direction_reason": "140 is the wind of the main hour; 320 the second peak of the hot-hour rose; 230 and 50 are "
                               "across them. Hot hours: day reaches 30 degC, 9 to 20 h, wind above zero.",
           "source": "AUT_WI_Wien-Innere.Stadt.110340_TMYx.2009-2023 via client.weather, uuid " + STATION,
           "provenance": "real", "note": "Typical-year file: measured months from different years joined together, not a "
           "forecast or one real summer. Station wind is used as the 10 m wind; its mast height is not in the data."}
    ensure(WEATHER / "choice.json").write_text(json.dumps(doc, indent=1))
    return doc


if __name__ == "__main__":
    print(json.dumps(write_choice(), indent=1))
