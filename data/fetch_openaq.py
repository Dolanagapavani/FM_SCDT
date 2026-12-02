"""
FM-SCDT -- Dataset 1: Real Air Quality Data (HISTORICAL)
==========================================================
Uses Open-Meteo Air Quality API -- completely FREE, no API key,
no signup. Provides real PM2.5, PM10, NO2, SO2, CO for any city.
Source: https://open-meteo.com/en/docs/air-quality-api

This pulls the last `days_back` days of HOURLY HISTORY for model
training. For a single LIVE "right now" reading, see fetch_live.py
instead -- that uses Open-Meteo's `current=` parameter, which is a
different, much lower-latency endpoint.
"""
import requests, pandas as pd, os
from datetime import datetime, timedelta

HERE    = os.path.dirname(os.path.abspath(__file__))
AQ_API  = "https://air-quality-api.open-meteo.com/v1/air-quality"

LOCATIONS = [
    {"name": "HYD_Centre",     "lat": 17.385, "lon": 78.487},
    {"name": "HYD_North",      "lat": 17.490, "lon": 78.430},
    {"name": "HYD_South",      "lat": 17.280, "lon": 78.450},
    {"name": "HYD_East",       "lat": 17.390, "lon": 78.560},
    {"name": "HYD_West",       "lat": 17.400, "lon": 78.380},
    {"name": "HYD_Industrial", "lat": 17.355, "lon": 78.530},
]

VARIABLES = [
    "pm10", "pm2_5",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "uv_index",
]


def fetch_one(lat, lon, name, date_from, date_to):
    params = {
        "latitude":   lat,
        "longitude":  lon,
        "hourly":     ",".join(VARIABLES),
        "timezone":   "Asia/Kolkata",
        "start_date": date_from.strftime("%Y-%m-%d"),
        "end_date":   date_to.strftime("%Y-%m-%d"),
    }
    print(f"  {name} ({lat},{lon})...", end=" ", flush=True)
    r = requests.get(AQ_API, params=params, timeout=60)
    r.raise_for_status()
    h = r.json()["hourly"]

    df = pd.DataFrame({
        "timestamp":  pd.to_datetime(h["time"]),
        "pm25":       h["pm2_5"],
        "pm10":       h["pm10"],
        "no2":        h["nitrogen_dioxide"],
        "so2":        h["sulphur_dioxide"],
        "co":         [v/1000 if v else v for v in h["carbon_monoxide"]],  # ug->mg
        "station_name": name,
        "latitude":   lat,
        "longitude":  lon,
    })
    print(f"{len(df)} rows")
    return df


def fetch_all(days_back=30):
    out      = os.path.join(HERE, "openaq_real.csv")
    date_to  = datetime.now()
    date_from= date_to - timedelta(days=days_back)
    date_to  = date_to - timedelta(days=1)  # ~1 day lag on this endpoint

    print(f"\nOpen-Meteo Air Quality (CAMS): {date_from.date()} -> {date_to.date()}")
    print(f"Fetching {len(LOCATIONS)} city grid points...\n")

    dfs = []
    for loc in LOCATIONS:
        try:
            dfs.append(fetch_one(loc["lat"], loc["lon"], loc["name"], date_from, date_to))
        except Exception as e:
            print(f"FAILED: {e}")

    if not dfs:
        print("[WARN] No data fetched. Check internet connection. "
              "build_city_grid.py will fall back to synthetic data for this source.")
        return None

    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=["pm25"]).sort_values(["station_name","timestamp"]).reset_index(drop=True)
    df.to_csv(out, index=False)
    print(f"\n[OK] Air quality saved: {len(df):,} rows -> {out}")
    print(df[["timestamp","station_name","pm25","no2","co"]].head(6).to_string())
    return df


if __name__ == "__main__":
    fetch_all(days_back=30)
