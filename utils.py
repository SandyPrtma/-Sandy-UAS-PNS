"""
utils.py
Konstanta, helper formatting, dan loader aset (model + data) untuk app.py.
Dipisah dari app.py supaya file utama fokus ke alur UI/logic saja.
"""
import json
import pandas as pd
import joblib
import shap

NUMERIC = ["Inches", "Ram_GB", "Weight_kg", "Cpu_GHz", "Storage_GB", "PPI"]
BINARY = ["Has_SSD", "Touchscreen", "IPS"]
CATEGORICAL = ["Company", "TypeName", "Cpu_Brand", "Gpu_Brand", "OpSys"]
ALL_FEATURES = NUMERIC + BINARY + CATEGORICAL

# Kurs acuan EUR -> IDR (mid-market, per awal Juli 2026). Dataset asli berdenominasi
# Euro; dikonversi ke Rupiah untuk tampilan agar relevan dengan pengguna Indonesia.
EUR_TO_IDR = 20_400

PHYSICAL_LIMITS = {
    "Inches": (9, 20), "Ram_GB": (2, 128), "Weight_kg": (0.5, 6),
    "Cpu_GHz": (0.5, 6.0), "Storage_GB": (16, 8192), "PPI": (60, 500),
}
GPU_TIER = {"Nvidia": 3, "AMD": 2, "Intel": 1, "Other": 0}

FEATURE_LABEL = {
    "Inches": "Ukuran Layar", "Ram_GB": "RAM", "Weight_kg": "Berat", "Cpu_GHz": "Kecepatan CPU",
    "Storage_GB": "Storage", "PPI": "Kerapatan Layar", "Has_SSD": "SSD", "Touchscreen": "Touchscreen",
    "IPS": "Panel IPS",
}


def rp(x, decimals=0):
    """Format angka jadi Rupiah gaya Indonesia: Rp 15.234.000"""
    x = round(x, decimals)
    s = f"{x:,.{decimals}f}".replace(",", "#").replace(".", ",").replace("#", ".")
    return f"Rp {s}"


def feature_label(raw_name: str) -> str:
    name = raw_name.split("__")[-1]
    for key, label in FEATURE_LABEL.items():
        if name == key:
            return label
    for prefix, tag in [("Company_", "Merek"), ("TypeName_", "Tipe"),
                         ("Cpu_Brand_", "CPU"), ("Gpu_Brand_", "GPU"), ("OpSys_", "OS")]:
        if name.startswith(prefix):
            return f"{tag}: {name.split('_', prefix.count('_'))[-1]}"
    return name


def performa_score(row):
    gpu_score = GPU_TIER.get(row["Gpu_Brand"], 0)
    return 0.4 * row["Ram_GB"] + 0.3 * row["Cpu_GHz"] * 10 + 0.2 * (row["Storage_GB"] / 20) + 0.1 * gpu_score * 20


def metric_card_html(label, value, sub, accent=False, value_size="1.65rem"):
    cls = "metric-card accent" if accent else "metric-card"
    return (f'<div class="{cls}"><div class="label">{label}</div>'
            f'<div class="value" style="font-size:{value_size}">{value}</div>'
            f'<div class="sub">{sub}</div></div>')


def load_assets_raw():
    """Load model, preprocessor, metrics, dan dataset. Dibungkus @st.cache_resource
    di app.py (bukan di sini) supaya modul ini tidak perlu import streamlit."""
    preprocessor = joblib.load("models/preprocessor.joblib")
    rf_model = joblib.load("models/model_harga.joblib")
    with open("models/metrics.json") as f:
        metrics = json.load(f)
    df = pd.read_csv("data/laptop_dataset.csv")
    bg = preprocessor.transform(df[ALL_FEATURES].sample(150, random_state=1))
    explainer = shap.TreeExplainer(rf_model, bg, feature_names=preprocessor.get_feature_names_out())
    return preprocessor, rf_model, metrics, df, explainer
