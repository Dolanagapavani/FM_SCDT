from flask import Flask, jsonify, render_template, request
import pandas as pd, numpy as np, joblib, os, sys, csv
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE,"models"))
sys.path.append(os.path.join(HERE,"data"))
from foundation_encoder import FoundationEncoder, FEATURE_COLS
from forecaster import TARGETS, HORIZONS
import fetch_live

app = Flask(__name__)

df        = pd.read_csv(os.path.join(HERE,"data","city_environment.csv"), parse_dates=["timestamp"])
latest_ts = df["timestamp"].max()
latest    = df[df["timestamp"]==latest_ts].copy().reset_index(drop=True)
encoder   = FoundationEncoder.load(os.path.join(HERE,"models","foundation_encoder.joblib"))
fc        = joblib.load(os.path.join(HERE,"models","forecasters.joblib"))
models    = fc["models"]

THRESHOLDS = {"pm25":55,"no2":80,"co":1.5,"energy_demand_kwh":90}

# ---------------------------------------------------------------------------
# Live validation: logs every forecast issued, then later checks it against
# a genuinely live reading from fetch_live.py (Open-Meteo `current=`
# endpoints -- NOT the historical archive used for training).
# ---------------------------------------------------------------------------
PRED_LOG = os.path.join(HERE, "data", "predictions_log.csv")
VALID_LOG = os.path.join(HERE, "data", "validation_log.csv")
PRED_LOG_COLS = ["issued_at", "target_time", "horizon", "target", "predicted_value"]
VALID_LOG_COLS = ["compared_at", "horizon", "target", "predicted_value", "actual_value", "abs_error"]
# fields in the live snapshot that correspond 1:1 to forecast targets
LIVE_FIELD_FOR_TARGET = {"pm25": "pm25", "no2": "no2", "co": "co"}  # energy has no live source


def _ensure_log(path, cols):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(cols)


def log_predictions(results, issued_at=None):
    """Append one row per (horizon, target) city-average forecast so it can
    be checked against reality later, once that target_time arrives."""
    issued_at = issued_at or datetime.now()
    _ensure_log(PRED_LOG, PRED_LOG_COLS)
    rows = []
    for h_name, h_steps in HORIZONS.items():
        target_time = issued_at + timedelta(hours=h_steps)
        for t in TARGETS:
            rows.append([issued_at.isoformat(timespec="seconds"),
                         target_time.isoformat(timespec="seconds"),
                         h_name, t, results[h_name][t]["city_avg"]])
    with open(PRED_LOG, "a", newline="") as f:
        csv.writer(f).writerows(rows)


def risk_score(row):
    s  = min(40, row["pm25"]/THRESHOLDS["pm25"]*40)
    s += min(30, row["no2"]/THRESHOLDS["no2"]*30)
    s += min(20, row["co"]/THRESHOLDS["co"]*20)
    s += min(10, row["energy_demand_kwh"]/THRESHOLDS["energy_demand_kwh"]*10)
    return round(min(100,s),1)

def current_state():
    emb   = encoder.transform(latest)
    state = latest[["cell_id","row","col","zone_type"]+FEATURE_COLS].copy()
    state["risk_score"]      = latest.apply(risk_score, axis=1)
    state["embedding_norm"]  = np.linalg.norm(emb,axis=1).round(2)
    alerts = []
    for _, r in state.iterrows():
        for t, thr in THRESHOLDS.items():
            if r[t] > thr:
                alerts.append({"cell_id":r["cell_id"],"zone_type":r["zone_type"],
                                "metric":t,"value":round(float(r[t]),2),"threshold":thr})
    return state, alerts

def run_forecast(pm25_cut=0.0, energy_cut=0.0):
    sim = latest.copy()
    sim["pm25"] *= (1-pm25_cut)
    sim["no2"]  *= (1-pm25_cut*0.8)
    sim["energy_demand_kwh"] *= (1-energy_cut)
    emb  = encoder.transform(sim)
    feat = pd.concat([pd.DataFrame(emb,columns=fc["emb_cols"]),
                      sim[TARGETS].reset_index(drop=True)],axis=1)
    out  = {}
    for h in HORIZONS:
        out[h] = {}
        for t in TARGETS:
            p = models[h][t].predict(feat[fc["feature_cols"]])
            out[h][t] = {"city_avg":round(float(np.mean(p)),2),
                         "max":round(float(np.max(p)),2),
                         "per_cell":[round(float(v),2) for v in p]}
    return out

@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/twin_state")
def api_twin_state():
    state, alerts = current_state()
    return jsonify({"timestamp":str(latest_ts),
                    "cells":state.to_dict(orient="records"),
                    "alerts":alerts,
                    "city_avg":{t:round(float(latest[t].mean()),2) for t in FEATURE_COLS}})

@app.route("/api/forecast")
def api_forecast():
    pm = float(request.args.get("pm25_cut",0))/100
    en = float(request.args.get("energy_cut",0))/100
    results = run_forecast(pm, en)
    # Only log the no-policy (baseline) forecast -- a policy-simulation
    # forecast is hypothetical, not a real prediction for "now", so it
    # would be meaningless to score against the live reading later.
    if pm == 0 and en == 0:
        log_predictions(results)
    return jsonify({"horizons":list(HORIZONS.keys()),"targets":TARGETS,
                    "results":results,
                    "cell_ids":latest["cell_id"].tolist(),
                    "policy":{"pm25_cut_pct":pm*100,"energy_cut_pct":en*100}})

@app.route("/api/history")
def api_history():
    hist = df.groupby("timestamp")[TARGETS].mean().reset_index().tail(72)
    return jsonify({"timestamps":hist["timestamp"].astype(str).tolist(),
                    **{t:hist[t].round(2).tolist() for t in TARGETS}})

@app.route("/api/data_sources")
def api_data_sources():
    """Shows which % of TRAINING data came from real vs synthetic sources."""
    src_cols = [c for c in df.columns if c.endswith("_src")]
    info = {}
    for col in src_cols:
        info[col] = df[col].value_counts().to_dict()
    return jsonify(info)


@app.route("/api/live_validate")
def api_live_validate():
    """
    The new live-data loop:
      1. Pull a genuinely live reading right now (Open-Meteo `current=`).
      2. Find any earlier forecast whose target_time has now arrived.
      3. Score it (abs error) and log the comparison.
      4. Return the live reading + any fresh matches + rolling MAE so far.
    This is the piece that answers "does the model hold up against real
    data it never saw," as opposed to the historical 20% hold-out split.
    """
    try:
        live = fetch_live.city_average_snapshot()
    except Exception as e:
        return jsonify({"ok": False,
                         "error": f"Live fetch failed: {e}",
                         "hint": "This needs outbound internet access to "
                                 "Open-Meteo's live endpoints."}), 502

    now = datetime.now()
    matches = []
    if os.path.exists(PRED_LOG):
        preds = pd.read_csv(PRED_LOG, parse_dates=["issued_at", "target_time"])
        # a prediction "arrives" once its target_time is in the past,
        # within a +/- 45 min window so we don't match stale, long-elapsed rows
        window = preds[(preds["target_time"] <= now) &
                        (preds["target_time"] >= now - timedelta(minutes=45))]
        _ensure_log(VALID_LOG, VALID_LOG_COLS)
        new_rows = []
        for _, row in window.iterrows():
            target = row["target"]
            live_field = LIVE_FIELD_FOR_TARGET.get(target)
            if live_field is None or live.get(live_field) is None:
                continue  # e.g. energy_demand_kwh has no live ground-truth source
            actual = live[live_field]
            predicted = row["predicted_value"]
            err = abs(actual - predicted)
            matches.append({"horizon": row["horizon"], "target": target,
                             "predicted": round(float(predicted), 2),
                             "actual": round(float(actual), 2),
                             "abs_error": round(float(err), 2),
                             "issued_at": str(row["issued_at"])})
            new_rows.append([now.isoformat(timespec="seconds"), row["horizon"], target,
                              predicted, actual, err])
        if new_rows:
            with open(VALID_LOG, "a", newline="") as f:
                csv.writer(f).writerows(new_rows)

    rolling_mae = {}
    if os.path.exists(VALID_LOG):
        vlog = pd.read_csv(VALID_LOG)
        if not vlog.empty:
            grp = vlog.groupby(["horizon", "target"])["abs_error"].agg(["mean", "count"])
            for (h, t), r in grp.iterrows():
                rolling_mae.setdefault(h, {})[t] = {
                    "live_mae": round(float(r["mean"]), 2),
                    "n_comparisons": int(r["count"]),
                }

    return jsonify({"ok": True, "live": live, "new_matches": matches,
                     "rolling_live_mae": rolling_mae})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
