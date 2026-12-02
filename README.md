# FM-SCDT: Foundation Model-Based Smart City Digital Twin

A digital twin of a 6x6 city grid (Hyderabad, India) that learns compact
representations of environmental data with an encoder, forecasts air quality
and energy demand at multiple horizons, simulates policy interventions, and
checks its own forecasts against live readings. It is served as a Flask web
dashboard.

---

## Features

- **City digital twin**: 36 zones (industrial, commercial, residential, green space), each with a live risk score.
- **Foundation encoder**: a bottleneck autoencoder (MLP, 32-dim embedding) that compresses 10 environmental features per zone.
- **Multi-horizon forecasting**: Gradient Boosting models predict **PM2.5, NO2, CO and energy demand** at **1h, 6h and 24h**.
- **Threshold alerts**: flags zones exceeding PM2.5, NO2, CO or energy limits.
- **Policy simulation**: sliders for traffic/emission cuts and energy-demand reduction, re-running the forecast under the scenario.
- **Live validation loop**: compares earlier forecasts with real current readings from Open-Meteo and tracks a running live MAE.
- **Data provenance**: every row records whether it came from real or synthetic data.

---

## Architecture

```
 Open-Meteo Air Quality  --\
 Open-Meteo ERA5 Weather  ---> build_city_grid.py --> city_environment.csv
 UCI Air Quality (2004-05) -/                                |
                                                             v
                                         foundation_encoder.py  (autoencoder, 32-dim)
                                                             |
                                                             v
                                         forecaster.py  (GBR per horizon x target)
                                                             |
                                                             v
        fetch_live.py  <--- live check --- app.py (Flask API) ---> Dashboard (Chart.js)
```

| Stage | File | Role |
|---|---|---|
| Data | `data/fetch_openaq.py` | Historical hourly air quality (PM2.5, PM10, NO2, SO2, CO) |
| Data | `data/fetch_weather.py` | Historical ERA5 weather (temperature, humidity, wind, pressure) |
| Data | `data/fetch_uci.py` | UCI gas-sensor dataset, used only for hour-of-day CO/NO2 patterns |
| Data | `data/build_city_grid.py` | Merges sources into a 6x6 grid, up to 720 hours, with zone-specific biases |
| Model | `models/foundation_encoder.py` | Trains and loads the encoder |
| Model | `models/forecaster.py` | Trains 12 forecasters (3 horizons x 4 targets), 80/20 split |
| Live | `data/fetch_live.py` | Current readings via Open-Meteo `current=` (not used for training) |
| App | `app.py` | Flask server and REST API |
| UI | `templates/index.html`, `static/` | Dashboard |

---

## Project Structure

```
FM_SCDT/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── fetch_openaq.py
│   ├── fetch_uci.py
│   ├── fetch_weather.py
│   ├── build_city_grid.py
│   ├── fetch_live.py
│   └── city_environment.csv
├── models/
│   ├── foundation_encoder.py
│   ├── forecaster.py
│   ├── foundation_encoder.joblib
│   └── forecasters.joblib
├── static/
│   ├── css/style.css
│   └── js/dashboard.js
└── templates/
    └── index.html
```

---

## Installation

```bash
git clone https://github.com/Dolanagapavani/FM_SCDT.git
cd FM_SCDT

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Run

Run these in order to rebuild everything from fresh data:

```bash
python data/fetch_openaq.py        # historical air quality
python data/fetch_uci.py           # UCI gas-sensor dataset
python data/fetch_weather.py       # historical ERA5 weather
python data/build_city_grid.py     # builds data/city_environment.csv
python models/foundation_encoder.py
python models/forecaster.py        # prints MAE vs baseline per horizon/target
python app.py                      # http://localhost:5000
```

Pre-trained models are included, so to just see the dashboard you can run only `python app.py`.

> If any `fetch_*.py` step is skipped or fails (for example, no internet), `build_city_grid.py`
> falls back to **synthetic** data for that source and still completes. Check the printed
> real-vs-synthetic percentages, or open `/api/data_sources`, before presenting results.
> The `city_environment.csv` committed in this repository was generated with the synthetic
> fallback (all rows tagged `synthetic`). Re-run the full pipeline with internet access to
> train on real data.

---

## Dashboard Panels

1. **Digital Twin City Grid**: risk score per zone (green / amber / red).
2. **Threshold Alerts**: zones above limits (PM2.5 > 55, NO2 > 80, CO > 1.5, energy > 90).
3. **Spatio-Temporal Forecast**: 1h, 6h and 24h predictions, city average and maximum.
4. **72-Hour City Trend**: recent history chart.
5. **Policy Simulation**: emission and energy-reduction sliders, then **Re-run Forecast**.
6. **Live Model Validation**: **Check Live Data Now** compares past forecasts with real readings.

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /` | Dashboard |
| `GET /api/twin_state` | Current zone states, risk scores, alerts, city averages |
| `GET /api/forecast?pm25_cut=0&energy_cut=0` | Forecasts for all horizons; cuts are percentages (baseline calls are logged) |
| `GET /api/history` | Last 72 hours of city-average values |
| `GET /api/data_sources` | Real vs synthetic share of the training data |
| `GET /api/live_validate` | Fetches a live reading and scores matured forecasts |

---

## Live Validation: How It Works

1. Each baseline (no-policy) forecast is logged to `data/predictions_log.csv` with its target time.
2. When you click **Check Live Data Now**, the app fetches a live reading via `fetch_live.py`.
3. Any logged prediction whose target time has arrived (within a 45-minute window) is scored by absolute error and written to `data/validation_log.csv`.
4. The dashboard shows the live reading, new matches and a rolling live MAE per target.

**Notes and limitations**

- "Live" means as fresh as Open-Meteo's current-conditions feed (roughly hourly), not sub-minute streaming.
- Energy demand has no public live source for Hyderabad, so only PM2.5, NO2 and CO are validated live.
- A comparison appears only after real time has passed since a forecast was issued. An empty table right after installation is expected.
- The policy simulation applies fixed scaling rules (NO2 drops by 0.8x the emission cut) and is illustrative, not a causal model.

---

## Model Results

Run `python models/forecaster.py` and paste the table it prints here:

| Horizon | Target | MAE | Baseline MAE | Improvement % |
|---|---|---|---|---|
| 1h | pm25 | | | |
| ... | ... | | | |

## Tech Stack

Python, Flask, pandas, NumPy, scikit-learn (MLPRegressor, GradientBoostingRegressor), joblib, requests, Chart.js.

## Data Sources

- [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- [Open-Meteo Historical Weather API (ERA5)](https://open-meteo.com/en/docs/historical-weather-api)
- [UCI Air Quality Dataset](https://archive.ics.uci.edu/dataset/360/air+quality) (De Vito et al., 2008)

## Future Work

- Replace the MLP autoencoder with a pretrained or transformer-based time-series foundation model.
- Use a time-based train/test split instead of a random split.
- Add a scheduled auto-refresh for live validation.
- Use real per-zone sensor data in place of zone-bias scaling.

## Author

**DolaNagapavani Kamarthapu**, B.E. (AI & ML), Osmania University College of Engineering
GitHub: [@Dolanagapavani](https://github.com/Dolanagapavani)
