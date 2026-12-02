"""
FM-SCDT -- Unified Real Data City Grid Builder
==============================================
Merges OpenAQ + WeatherBench/ERA5 + UCI Air Quality (all HISTORICAL)
into one city_environment.csv used to TRAIN the encoder and
forecasters. This file is the training set, not the live feed --
see fetch_live.py for live validation data.

If a real dataset CSV is missing, that source falls back to
synthetic generation automatically -- pipeline always completes.
"""
import pandas as pd, numpy as np, os
from datetime import datetime, timedelta

HERE    = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(HERE, "city_environment.csv")

GRID_SIZE = 6
RNG = np.random.default_rng(42)

ZONE_MAP = {
    (0,0):"industrial",(0,1):"industrial",(0,2):"commercial",
    (0,3):"commercial",(0,4):"residential",(0,5):"green_space",
    (1,0):"industrial",(1,1):"commercial",(1,2):"residential",
    (1,3):"residential",(1,4):"residential",(1,5):"green_space",
    (2,0):"commercial",(2,1):"commercial",(2,2):"residential",
    (2,3):"green_space",(2,4):"green_space",(2,5):"residential",
    (3,0):"residential",(3,1):"residential",(3,2):"commercial",
    (3,3):"industrial",(3,4):"residential",(3,5):"residential",
    (4,0):"residential",(4,1):"green_space",(4,2):"green_space",
    (4,3):"residential",(4,4):"commercial",(4,5):"industrial",
    (5,0):"green_space",(5,1):"residential",(5,2):"residential",
    (5,3):"residential",(5,4):"industrial",(5,5):"industrial",
}
ZONE_BIAS = {
    "industrial": (1.6,1.8, 0.5,1.7),
    "commercial": (1.2,1.3, 0.8,1.4),
    "residential":(1.0,1.0, 0.0,1.0),
    "green_space":(0.55,0.5,-0.7,0.4),
}

def load_csv(path, label):
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["timestamp"])
        print(f"  [OK] {label}: {len(df):,} rows")
        return df
    print(f"  [WARN] {label}: not found, using synthetic fallback")
    return None

def uci_diurnal(uci_df):
    if uci_df is None: return None
    uci_df = uci_df.copy()
    uci_df["hour"] = uci_df["timestamp"].dt.hour
    result = {}
    for h in range(24):
        sub = uci_df[uci_df["hour"]==h]
        co_m  = sub["co"].mean()  if "co"  in sub.columns and not sub["co"].isna().all()  else np.nan
        no2_m = sub["no2"].mean() if "no2" in sub.columns and not sub["no2"].isna().all() else np.nan
        global_co  = uci_df["co"].mean()  if "co"  in uci_df.columns else 1
        global_no2 = uci_df["no2"].mean() if "no2" in uci_df.columns else 1
        result[h] = {
            "co":  co_m  / global_co  if global_co  > 0 and not np.isnan(co_m)  else 1.0,
            "no2": no2_m / global_no2 if global_no2 > 0 and not np.isnan(no2_m) else 1.0,
        }
    print("  UCI diurnal calibration: 24-hour scaling computed")
    return result

def build():
    print("\n" + "="*52)
    print("  FM-SCDT Real Data City Grid Builder")
    print("="*52)

    print("\nLoading datasets:")
    aq  = load_csv(os.path.join(HERE,"openaq_real.csv"),      "OpenAQ")
    uci = load_csv(os.path.join(HERE,"uci_airquality_real.csv"),"UCI AQ")
    wb  = load_csv(os.path.join(HERE,"weatherbench_real.csv"), "WeatherBench/ERA5")
    calib = uci_diurnal(uci)

    if wb is not None:
        ts_min, ts_max = wb["timestamp"].min(), wb["timestamp"].max()
    elif aq is not None:
        ts_min, ts_max = aq["timestamp"].min(), aq["timestamp"].max()
    else:
        ts_max = datetime.now().replace(minute=0,second=0,microsecond=0)
        ts_min = ts_max - timedelta(days=30)

    timestamps = pd.date_range(ts_min, ts_max, freq="1h")
    if len(timestamps) > 720:
        timestamps = timestamps[-720:]

    print(f"\nBuilding grid: {len(timestamps)} hours x {GRID_SIZE*GRID_SIZE} cells = {len(timestamps)*GRID_SIZE*GRID_SIZE:,} rows")

    if aq is not None:
        aq["hour_key"] = aq["timestamp"].dt.floor("h")
        aq_idx = aq.groupby("hour_key")[["pm25","pm10","no2","so2","co"]].mean()
    else:
        aq_idx = None

    if wb is not None:
        wb_mean = wb.groupby("timestamp")[["temperature","humidity","wind_speed","pressure"]].mean()
    else:
        wb_mean = None

    rows = []
    for ts in timestamps:
        h   = ts.hour
        doy = ts.dayofyear

        if wb_mean is not None and ts in wb_mean.index:
            w = wb_mean.loc[ts]
            base_temp = float(w["temperature"])
            base_hum  = float(w["humidity"])
            base_wind = float(w["wind_speed"])
            base_pres = float(w["pressure"])
        else:
            base_temp = 22 + 8*np.sin((doy-80)/365*2*np.pi) + RNG.normal(0,1)
            base_hum  = 55 + 15*np.sin((doy-200)/365*2*np.pi)
            base_wind = max(0.5, RNG.normal(3.5,1.2))
            base_pres = RNG.normal(1013,4)

        if aq_idx is not None and ts in aq_idx.index:
            aqr   = aq_idx.loc[ts]
            b_pm25 = float(aqr["pm25"]) if not np.isnan(aqr["pm25"]) else None
            b_pm10 = float(aqr.get("pm10",np.nan)) if not np.isnan(aqr.get("pm10",np.nan)) else None
            b_no2  = float(aqr["no2"])  if not np.isnan(aqr["no2"])  else None
            b_so2  = float(aqr.get("so2",np.nan)) if not np.isnan(aqr.get("so2",np.nan)) else None
            b_co   = float(aqr["co"])   if not np.isnan(aqr["co"])   else None
        else:
            b_pm25 = b_pm10 = b_no2 = b_so2 = b_co = None

        cs  = calib[h]["co"]  if calib else (1+0.4*np.sin((h-8)/24*2*np.pi))*(1.3 if h in (8,9,18,19) else 1)
        n2s = calib[h]["no2"] if calib else cs

        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                zone = ZONE_MAP[(r,c)]
                pm_m, no2_m, t_add, e_m = ZONE_BIAS[zone]

                pm25 = max(1, (b_pm25*pm_m + RNG.normal(0,2)) if b_pm25 else RNG.normal(28,8)*pm_m*cs)
                pm10 = max(pm25, (b_pm10*pm_m + RNG.normal(0,3)) if b_pm10 else pm25*RNG.uniform(1.3,1.8))
                no2  = max(1, (b_no2*no2_m*n2s + RNG.normal(0,3)) if b_no2 else RNG.normal(35,10)*no2_m*n2s)
                so2  = max(0.5, (b_so2*pm_m + RNG.normal(0,1)) if b_so2 else RNG.normal(8,3)*pm_m)
                co   = max(0.05,(b_co*no2_m*cs + RNG.normal(0,0.05)) if b_co else RNG.normal(0.8,0.3)*no2_m*cs)
                temp = base_temp + t_add + RNG.normal(0,0.8)
                hum  = np.clip(base_hum - t_add*1.5 + RNG.normal(0,3), 10, 95)
                wind = max(0.2, base_wind + RNG.normal(0,0.4))
                pres = base_pres + RNG.normal(0,0.8)
                peak = 1.25 if h in range(17,22) else 1.0
                energy = max(5, RNG.normal(40,8)*e_m*peak + max(0,(temp-24)*0.8))

                rows.append({
                    "timestamp": ts, "cell_id":f"{r}_{c}", "row":r, "col":c,
                    "zone_type":zone,
                    "pm25":round(pm25,2),"pm10":round(pm10,2),
                    "no2":round(no2,2),"so2":round(so2,2),"co":round(co,3),
                    "temperature":round(temp,2),"humidity":round(hum,1),
                    "wind_speed":round(wind,2),"pressure":round(pres,1),
                    "energy_demand_kwh":round(energy,1),
                    "aq_src": "openaq" if b_pm25 else "synthetic",
                    "wx_src": "era5"   if (wb_mean is not None and ts in wb_mean.index) else "synthetic",
                    "co_src": "uci"    if calib   else "synthetic",
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    aq_pct = (df["aq_src"]=="openaq").mean()*100
    wx_pct = (df["wx_src"]=="era5").mean()*100
    co_pct = (df["co_src"]=="uci").mean()*100
    print(f"\n[OK] city_environment.csv: {len(df):,} rows saved")
    print(f"   OpenAQ real readings used:    {aq_pct:.1f}% of rows")
    print(f"   ERA5/WeatherBench real:       {wx_pct:.1f}% of rows")
    print(f"   UCI diurnal calibration:      {co_pct:.1f}% of rows")
    print(f"\nNext steps:")
    print(f"   python models/foundation_encoder.py")
    print(f"   python models/forecaster.py")
    print(f"   python app.py")
    return df

if __name__ == "__main__":
    build()
