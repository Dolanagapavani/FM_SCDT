"""
FM-SCDT -- LIVE Real-Time Data Connector (NEW)
================================================
This is deliberately a SEPARATE module from fetch_openaq.py /
fetch_weather.py, because it hits a DIFFERENT class of endpoint:

  fetch_openaq.py   -> air-quality-api.open-meteo.com  (HISTORICAL, ~1 day lag)
  fetch_weather.py  -> archive-api.open-meteo.com       (HISTORICAL, ~6 day lag)
  fetch_live.py      -> air-quality-api.open-meteo.com  with `current=`
                      -> api.open-meteo.com/v1/forecast with `current=`
                     (LIVE -- refreshed roughly every 15-60 minutes)

The `current=` parameter is a genuinely different product on
Open-Meteo's side: a single live snapshot for "right now" at each
location, not a date-ranged historical pull. That is the real
distinction between "a dataset we already downloaded" and
"real data provided live, the way a weather report would".

Nothing here is used for TRAINING -- it exists purely to feed the
live validation loop in app.py (`/api/live_validate`), which
compares a prediction your models made earlier against what
actually happened when that moment arrives.

Honesty note: "live" here means "as fresh as Open-Meteo's own
current-conditions feed", typically updated hourly. It is not a
sub-minute streaming feed, and that is worth saying plainly in a
viva rather than overselling it.
"""
import requests, os
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))

AQ_CURRENT_API  = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_CURRENT_API  = "https://api.open-meteo.com/v1/forecast"   # NOTE: not archive-api

# Same 6 grid points used everywhere else in the project, so live
# readings line up with the same cells the digital twin already models.
LOCATIONS = [
    {"name": "HYD_Centre",     "lat": 17.385, "lon": 78.487},
    {"name": "HYD_North",      "lat": 17.490, "lon": 78.430},
    {"name": "HYD_South",      "lat": 17.280, "lon": 78.450},
    {"name": "HYD_East",       "lat": 17.390, "lon": 78.560},
    {"name": "HYD_West",       "lat": 17.400, "lon": 78.380},
    {"name": "HYD_Industrial", "lat": 17.355, "lon": 78.530},
]

AQ_VARS = "pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide"
WX_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m,surface_pressure"


def _get_live_aq(lat, lon, timeout=20):
    params = {"latitude": lat, "longitude": lon, "current": AQ_VARS,
              "timezone": "Asia/Kolkata"}
    r = requests.get(AQ_CURRENT_API, params=params, timeout=timeout)
    r.raise_for_status()
    c = r.json()["current"]
    return {
        "time": c["time"],
        "pm25": c.get("pm2_5"),
        "pm10": c.get("pm10"),
        "no2":  c.get("nitrogen_dioxide"),
        "so2":  c.get("sulphur_dioxide"),
        "co":   (c["carbon_monoxide"] / 1000) if c.get("carbon_monoxide") is not None else None,
    }


def _get_live_weather(lat, lon, timeout=20):
    params = {"latitude": lat, "longitude": lon, "current": WX_VARS,
              "timezone": "Asia/Kolkata"}
    r = requests.get(WX_CURRENT_API, params=params, timeout=timeout)
    r.raise_for_status()
    c = r.json()["current"]
    return {
        "time":        c["time"],
        "temperature": c.get("temperature_2m"),
        "humidity":    c.get("relative_humidity_2m"),
        "wind_speed":  c.get("wind_speed_10m"),
        "pressure":    c.get("surface_pressure"),
    }


def get_live_snapshot(location_name=None):
    """
    Fetch one genuinely live reading per location (default: all 6).
    Returns a list of dicts: one combined AQ+weather snapshot per cell.
    Raises the underlying requests exception on network failure --
    callers (app.py) decide how to degrade gracefully.
    """
    locs = LOCATIONS if location_name is None else [
        l for l in LOCATIONS if l["name"] == location_name
    ]
    out = []
    for loc in locs:
        aq = _get_live_aq(loc["lat"], loc["lon"])
        wx = _get_live_weather(loc["lat"], loc["lon"])
        out.append({
            "station_name": loc["name"],
            "latitude": loc["lat"], "longitude": loc["lon"],
            "fetched_at": datetime.now().isoformat(timespec="seconds"),
            "aq_time": aq["time"], "wx_time": wx["time"],
            "pm25": aq["pm25"], "pm10": aq["pm10"],
            "no2": aq["no2"], "so2": aq["so2"], "co": aq["co"],
            "temperature": wx["temperature"], "humidity": wx["humidity"],
            "wind_speed": wx["wind_speed"], "pressure": wx["pressure"],
        })
    return out


def city_average_snapshot():
    """Average the 6-point live snapshot into one city-wide reading,
    matching the shape app.py's forecaster expects for comparison."""
    rows = get_live_snapshot()
    keys = ["pm25", "pm10", "no2", "so2", "co", "temperature", "humidity",
            "wind_speed", "pressure"]
    avg = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        avg[k] = round(sum(vals) / len(vals), 3) if vals else None
    avg["fetched_at"] = datetime.now().isoformat(timespec="seconds")
    avg["n_stations"] = len(rows)
    return avg


if __name__ == "__main__":
    print("\nFetching LIVE snapshot (current=, not historical archive)...\n")
    try:
        snap = get_live_snapshot()
        for row in snap:
            print(f"  {row['station_name']:16s} PM2.5={row['pm25']}  "
                  f"NO2={row['no2']}  Temp={row['temperature']}C  "
                  f"(AQ as of {row['aq_time']}, WX as of {row['wx_time']})")
        avg = city_average_snapshot()
        print(f"\n[OK] City-wide live average: {avg}")
    except Exception as e:
        print(f"[WARN] Live fetch failed: {e}")
        print("Check your internet connection -- this hits Open-Meteo's")
        print("live `current=` endpoints, which are not reachable from")
        print("every sandboxed environment.")
