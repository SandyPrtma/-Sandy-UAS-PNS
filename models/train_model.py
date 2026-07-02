"""
train_model.py
Melatih model prediksi Harga Laptop (Price_euros) dari spesifikasi.
Preprocessing (encoding kategori + scaling numerik) dan model digabung
dalam satu Pipeline, lalu diserialisasi ke .joblib (Model Serialization).
"""
import json
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # folder project (root)

NUMERIC = ["Inches", "Ram_GB", "Weight_kg", "Cpu_GHz", "Storage_GB", "PPI"]
BINARY = ["Has_SSD", "Touchscreen", "IPS"]
CATEGORICAL = ["Company", "TypeName", "Cpu_Brand", "Gpu_Brand", "OpSys"]
FEATURES = NUMERIC + BINARY + CATEGORICAL
TARGET = "Price_euros"

df = pd.read_csv(f"{BASE}/data/laptop_dataset.csv")
X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), NUMERIC + BINARY),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
])

model = RandomForestRegressor(n_estimators=400, max_depth=14, min_samples_leaf=2, random_state=42)

pipe = Pipeline([("prep", preprocessor), ("rf", model)])
pipe.fit(X_train, y_train)

pred = pipe.predict(X_test)
rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
r2 = float(r2_score(y_test, pred))
mape = float(np.mean(np.abs((y_test - pred) / y_test)) * 100)

print(f"RMSE : {rmse:.1f} euro")
print(f"R2   : {r2:.3f}")
print(f"MAPE : {mape:.1f}%")
print(f"Range harga: {y.min():.0f} - {y.max():.0f} euro")

joblib.dump(preprocessor.fit(X_train), f"{BASE}/models/preprocessor.joblib")
joblib.dump(pipe.named_steps["rf"], f"{BASE}/models/model_harga.joblib")
joblib.dump(pipe, f"{BASE}/models/pipeline_full.joblib")

metrics = {
    "rmse": rmse, "r2": r2, "mape": mape,
    "numeric": NUMERIC, "binary": BINARY, "categorical": CATEGORICAL,
    "target_min": float(y.min()), "target_max": float(y.max()),
    "feature_ranges": {
        f: {"min": float(df[f].min()), "max": float(df[f].max()), "mean": float(df[f].mean())}
        for f in NUMERIC
    },
    "category_options": {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL},
}
with open(f"{BASE}/models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("Preprocessor, model, dan metrics tersimpan di folder models/")
