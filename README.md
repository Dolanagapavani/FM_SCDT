<<<<<<< HEAD
# FM-SCDT -- Foundation Model-Based Smart City Digital Twin

## Setup

```bash
pip install -r requirements.txt --break-system-packages
```

## Run order

```bash
python data/fetch_openaq.py        # real historical air quality (CAMS), ~1 day lag
python data/fetch_uci.py           # real UCI gas-sensor dataset (static, 2004-05)
python data/fetch_weather.py       # real historical ERA5 weather, ~6 day lag
python data/build_city_grid.py     # merges all 3 into data/city_environment.csv
python models/foundation_encoder.py
python models/forecaster.py
python app.py                      # -> http://localhost:5000
```

If any `fetch_*.py` step is skipped or fails (no internet), `build_city_grid.py`
automatically falls back to synthetic data for that source and still completes --
check its printed real-vs-synthetic percentages before you present results.

## NEW: Live data vs. training data (this is the important distinction)

The project pulls real data in **two genuinely different ways**, and it is worth
being precise about this in a viva:

| Module | Endpoint | What it gives you | Latency |
|---|---|---|---|
| `fetch_openaq.py` | `air-quality-api.open-meteo.com` (historical) | a date-ranged CSV of past hourly readings | ~1 day old |
| `fetch_weather.py` | `archive-api.open-meteo.com` | a date-ranged CSV of past ERA5 readings | ~5-6 days old |
| `fetch_uci.py` | UCI repository | a fixed, static dataset from 2004-2005 | not live, never will be |
| **`fetch_live.py`** (new) | same providers, but with the **`current=`** parameter | a single live snapshot for right now | refreshed roughly every 15-60 min |

The first three are what the models are *trained* on. `fetch_live.py` is a
separate module that was added specifically so the project can also show its
forecasts holding up against data it never saw during training -- the live
validation loop described below.

### Live validation loop

1. Every time the dashboard requests a baseline (no-policy) forecast, `app.py`
   logs each `(horizon, target)` city-average prediction to
   `data/predictions_log.csv`, tagged with the real-world timestamp it is
   a prediction *for* (e.g. "PM2.5 at 14:00, predicted at 13:00 as the 1h horizon").
2. Click **"Check Live Data Now"** on the dashboard (or call `GET /api/live_validate`
   directly). This fetches a live reading via `fetch_live.py`, finds any logged
   predictions whose target time has now arrived (within a 45-minute window),
   computes the absolute error, and appends it to `data/validation_log.csv`.
3. The dashboard's **Live Model Validation** panel shows the live reading itself,
   any fresh prediction-vs-actual matches, and a running live MAE per target --
   this is your evidence that the model generalizes beyond its 20% hold-out split.

**Why it's a button, not a background poller:** an on-demand check is simpler
and more predictable to demo live in a viva than a background scheduler that
might fire (or fail to fire) at an inconvenient moment. If you want a timed
auto-refresh instead, wrap the same `checkLive()` call in a
`setInterval(checkLive, 15*60*1000)` in `dashboard.js`.

**Honesty notes for your viva:**
- "Live" here means *as fresh as Open-Meteo's own current-conditions feed*
  (roughly hourly), not sub-minute streaming. Say this plainly if asked --
  it's a correct and defensible design choice, not a shortcut.
- Energy demand has no live public data source for Hyderabad, so it is
  excluded from live comparison (`LIVE_FIELD_FOR_TARGET` in `app.py`) -- only
  PM2.5, NO2, and CO are checked against reality.
- A comparison only appears once real time has actually passed (you generated
  a forecast, then waited for its target hour to arrive). Nothing to compare
  immediately after a fresh install is the system working correctly, not a bug.
=======
# FM_SCDT
>>>>>>> 69fa4fd8eadf50b0d4692b11b80575cd17af25a8
