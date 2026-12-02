import numpy as np, pandas as pd, joblib, os
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = ["pm25","pm10","no2","so2","co",
                "temperature","humidity","wind_speed","pressure","energy_demand_kwh"]
EMBED_DIM = 32

class FoundationEncoder:
    def __init__(self, embed_dim=EMBED_DIM):
        self.embed_dim = embed_dim
        self.scaler = StandardScaler()
        self.net = MLPRegressor(hidden_layer_sizes=(64,embed_dim,64),
                                activation="relu", max_iter=400,
                                random_state=42, early_stopping=True)

    def fit(self, df):
        X = self.scaler.fit_transform(df[FEATURE_COLS].values)
        self.net.fit(X, X)
        return self

    def _bottleneck(self, X_scaled):
        a = X_scaled
        for i in range(2):
            a = a @ self.net.coefs_[i] + self.net.intercepts_[i]
            a = np.maximum(a, 0)
        return a

    def transform(self, df):
        return self._bottleneck(self.scaler.transform(df[FEATURE_COLS].values))

    def save(self, path):
        joblib.dump({"scaler":self.scaler,"net":self.net,"embed_dim":self.embed_dim}, path)

    @classmethod
    def load(cls, path):
        obj = joblib.load(path)
        enc = cls(embed_dim=obj["embed_dim"])
        enc.scaler, enc.net = obj["scaler"], obj["net"]
        return enc

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    csv  = os.path.join(here,"..","data","city_environment.csv")
    out  = os.path.join(here,"foundation_encoder.joblib")
    df   = pd.read_csv(csv).dropna(subset=FEATURE_COLS)
    enc  = FoundationEncoder().fit(df)
    enc.save(out)
    print(f"[OK] Encoder trained. Embedding: {enc.transform(df.head(5)).shape} -> {out}")
