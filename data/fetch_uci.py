"""
FM-SCDT -- Dataset 2: UCI Air Quality Real Data Connector
=========================================================
Downloads UCI Air Quality dataset (De Vito et al., 2008).
9,357 hourly rows, recorded March 2004 - February 2005.
Free download, no login needed.
Source: https://archive.ics.uci.edu/dataset/360/air+quality

NOTE: This dataset is fixed/historical by nature (it ends in 2005) --
it can never be "live". It is used only for its diurnal (hour-of-day)
CO/NO2 traffic pattern, not as a source of current readings.
"""
import requests, zipfile, io, os
import pandas as pd, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URL  = "https://archive.ics.uci.edu/ml/machine-learning-databases/00360/AirQualityUCI.zip"
URL2 = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"

def download_uci():
    out = os.path.join(HERE, "uci_airquality_real.csv")
    print("\nUCI Air Quality: downloading...")
    content = None
    for url in [URL, URL2]:
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent":"Mozilla/5.0"})
            r.raise_for_status()
            content = r.content
            print(f"  Downloaded {len(content)//1024} KB")
            break
        except Exception as e:
            print(f"  {url}: {e}")

    if content is None:
        print("\n[WARN] Download failed. Manual steps:")
        print("  1. Go to: https://archive.ics.uci.edu/dataset/360/air+quality")
        print("  2. Download the ZIP")
        print("  3. Extract AirQualityUCI.xlsx into data/ folder")
        print("  4. Re-run: python data/fetch_uci.py")
        print("  (build_city_grid.py will fall back to synthetic diurnal calibration if this is skipped)")
        return None

    z   = zipfile.ZipFile(io.BytesIO(content))
    xlsx = next((n for n in z.namelist() if n.endswith(".xlsx")),None)
    csv  = next((n for n in z.namelist() if n.endswith(".csv")), None)

    if xlsx:
        df = pd.read_excel(z.open(xlsx), engine="openpyxl")
    elif csv:
        df = pd.read_csv(z.open(csv), sep=";", decimal=",")
    else:
        print("[WARN] No usable file in ZIP.")
        return None

    print(f"  Raw shape: {df.shape}")
    df = df.replace(-200, np.nan)

    try:
        df["timestamp"] = pd.to_datetime(
            df["Date"].astype(str)+" "+df["Time"].astype(str),
            dayfirst=True, errors="coerce")
    except Exception:
        df["timestamp"] = pd.to_datetime(df.iloc[:,0], dayfirst=True, errors="coerce")

    col_map = {
        "CO(GT)":"co","NO2(GT)":"no2","NOx(GT)":"nox",
        "C6H6(GT)":"benzene","T":"temperature","RH":"humidity",
    }
    df = df.rename(columns={c:col_map.get(c,c) for c in df.columns})
    keep = [c for c in ["timestamp","co","no2","nox","benzene","temperature","humidity"] if c in df.columns]
    df = df[keep].dropna(subset=["co","no2"],how="all").sort_values("timestamp")
    df["source"] = "UCI_AirQuality"
    df.to_csv(out, index=False)
    print(f"[OK] UCI saved: {len(df):,} rows -> {out}")
    return df

if __name__ == "__main__":
    download_uci()
