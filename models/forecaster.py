import numpy as np, pandas as pd, joblib, os, sys
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from foundation_encoder import FoundationEncoder, FEATURE_COLS

TARGETS  = ["pm25","no2","co","energy_demand_kwh"]
HORIZONS = {"1h":1,"6h":6,"24h":24}

def build_supervised(df, encoder):
    df = df.sort_values(["cell_id","timestamp"]).reset_index(drop=True)
    emb = encoder.transform(df)
    ecols = [f"emb_{i}" for i in range(emb.shape[1])]
    full  = pd.concat([df.reset_index(drop=True),
                       pd.DataFrame(emb, columns=ecols)], axis=1)
    out = {}
    for h_name, h_steps in HORIZONS.items():
        blocks = []
        for _, g in full.groupby("cell_id"):
            g = g.reset_index(drop=True)
            shifted = g[TARGETS].shift(-h_steps)
            shifted.columns = [f"target_{c}" for c in TARGETS]
            block = pd.concat([g[ecols+TARGETS], shifted], axis=1).dropna()
            blocks.append(block)
        out[h_name] = pd.concat(blocks, ignore_index=True)
    return out, ecols

def train(csv_path, encoder_path, out_path):
    df  = pd.read_csv(csv_path, parse_dates=["timestamp"]).dropna(subset=FEATURE_COLS)
    enc = FoundationEncoder.load(encoder_path)
    datasets, ecols = build_supervised(df, enc)
    feat_cols = ecols + TARGETS
    models, report = {}, []

    for h_name, data in datasets.items():
        models[h_name] = {}
        X = data[feat_cols]
        for t in TARGETS:
            y = data[f"target_{t}"]
            Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42)
            m = GradientBoostingRegressor(n_estimators=120,max_depth=3,
                                          learning_rate=0.08,random_state=42)
            m.fit(Xtr, ytr)
            preds = m.predict(Xte)
            mae   = mean_absolute_error(yte, preds)
            b_mae = mean_absolute_error(yte, [ytr.mean()]*len(yte))
            imp   = max(0, 1-mae/b_mae)*100
            report.append({"horizon":h_name,"target":t,
                           "MAE":round(mae,3),"baseline_MAE":round(b_mae,3),
                           "improvement_%":round(imp,1)})
            models[h_name][t] = m

    joblib.dump({"models":models,"feature_cols":feat_cols,"emb_cols":ecols}, out_path)
    print(pd.DataFrame(report).to_string(index=False))
    print(f"\n[OK] Forecasters saved -> {out_path}")
    return models

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    train(os.path.join(here,"..","data","city_environment.csv"),
          os.path.join(here,"foundation_encoder.joblib"),
          os.path.join(here,"forecasters.joblib"))
