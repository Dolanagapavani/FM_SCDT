"""
FM-SCDT -- Dataset 3: WeatherBench / ERA5 Real Data Connector (HISTORICAL)
===========================================================================
Fetches actual ERA5 reanalysis data via Open-Meteo's Historical Weather
API (`archive-api.open-meteo.com`). Completely FREE, no API key needed.
Matches WeatherBench benchmark variables.

This endpoint has a ~5-6 day processing lag by design (ERA5 is a
reanalysis product, not a live feed) -- it is only used for TRAINING
data. For a live "right now" reading, see fetch_live.py, which hits
a different endpoint (`api.open-meteo.com/v1/forecast` with
`current=`) that is refreshed roughly every 15-60 minutes.
API: https://open-meteo.com/en/docs/historical-weather-api
"""
import requests, pandas as pd, os
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
ERA5_API = "https://archive-api.open-meteo.com/v1/era5"

LOCATIONS = [
    {"name":"HYD_Centre",     "lat":17.385,"lon":78.487},
    {"name":"HYD_North",      "lat":17.490,"lon":78.430},
    {"name":"HYD_South",      "lat":17.280,"lon":78.450},
    {"name":"HYD_East",       "lat":17.390,"lon":78.560},
    {"name":"HYD_West",       "lat":17.400,"lon":78.380},
    {"name":"HYD_Industrial", "lat":17.355,"lon":78.530},
]
VARIABLES = ["temperature_2m","relativehumidity_2m",
             "windspeed_10m","winddirection_10m",
             "surface_pressure","precipitation","cloudcover"]

def fetch_one(lat, lon, name, date_from, date_to):
    end = min(date_to, datetime.now() - timedelta(days=6))
    if end <= date_from:
        end = date_from + timedelta(days=1)
    params = {
        "latitude":   lat,
        "longitude":  lon,
        "start_date": date_from.strftime("%Y-%m-%d"),
        "end_date":   end.strftime("%Y-%m-%d"),
        "hourly":     ",".join(VARIABLES),
        "timezone":   "Asia/Kolkata",
    }
    print(f"  {name} ({lat},{lon})...", end=" ")
    r = requests.get(ERA5_API, params=params, timeout=60)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame({
        "timestamp":   pd.to_datetime(h["time"]),
        "temperature": h["temperature_2m"],
        "humidity":    h["relativehumidity_2m"],
        "wind_speed":  h["windspeed_10m"],
        "wind_dir":    h["winddirection_10m"],
        "pressure":    h["surface_pressure"],
        "precip":      h["precipitation"],
        "cloudcover":  h["cloudcover"],
        "location":    name,
        "latitude":    lat,
        "longitude":   lon,
    })
    print(f"{len(df)} rows")
    return df

def fetch_all_weatherbench(days_back=30):
    out = os.path.join(HERE, "weatherbench_real.csv")
    date_to   = datetime.now()
    date_from = date_to - timedelta(days=days_back)
    print(f"\nWeatherBench/ERA5: {date_from.date()} -> {date_to.date()}")
    dfs = []
    for loc in LOCATIONS:
        try:
            dfs.append(fetch_one(loc["lat"],loc["lon"],loc["name"],date_from,date_to))
        except Exception as e:
            print(f"  FAILED {loc['name']}: {e}")
    if not dfs:
        print("[WARN] No ERA5 data fetched. Check internet connection. "
              "build_city_grid.py will fall back to synthetic weather.")
        return None
    df = pd.concat(dfs,ignore_index=True).sort_values(["location","timestamp"])
    df.to_csv(out, index=False)
    print(f"[OK] WeatherBench/ERA5 saved: {len(df):,} rows -> {out}")
    return df

if __name__ == "__main__":
    fetch_all_weatherbench(30)
