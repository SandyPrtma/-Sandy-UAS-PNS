"""
prepare_dataset.py
Feature engineering dari dataset mentah laptop_price.csv (upload pengguna)
menjadi dataset numerik siap dipakai untuk training ML.

Kolom mentah -> fitur turunan:
- Ram ("8GB")                    -> Ram_GB (int)
- Weight ("1.37kg")               -> Weight_kg (float)
- Cpu ("Intel Core i5 2.3GHz")    -> Cpu_Brand, Cpu_GHz
- Gpu ("Nvidia GeForce MX150")    -> Gpu_Brand
- Memory ("128GB SSD +  1TB HDD") -> Storage_GB (total), Has_SSD (0/1)
- ScreenResolution                -> PPI (pixel density), Touchscreen, IPS
- Company, TypeName, OpSys        -> dipakai sebagai kategori (one-hot saat training)

Tidak ada informasi personal (PII) dalam dataset ini -- seluruh baris adalah
data produk (spesifikasi & harga laptop), bukan data individu/konsumen.
"""
import os
import re
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # folder project (root)
RAW_PATH = os.path.join(BASE, "data", "laptop_price_raw.csv")
OUT_PATH = os.path.join(BASE, "data", "laptop_dataset.csv")


def parse_ram(x):
    return float(re.sub(r"[^0-9.]", "", x))


def parse_weight(x):
    return float(re.sub(r"[^0-9.]", "", x))


def parse_cpu(x):
    brand = x.split()[0]
    if brand not in ("Intel", "AMD"):
        brand = "Other"
    m = re.search(r"([\d.]+)\s*GHz", x)
    ghz = float(m.group(1)) if m else np.nan
    return pd.Series({"Cpu_Brand": brand, "Cpu_GHz": ghz})


def parse_gpu(x):
    brand = x.split()[0]
    if brand not in ("Intel", "Nvidia", "AMD"):
        brand = "Other"
    return brand


def parse_memory(x):
    total_gb = 0.0
    for amount, unit in re.findall(r"([\d.]+)\s*(GB|TB)", x):
        val = float(amount)
        if unit == "TB":
            val *= 1024
        total_gb += val
    has_ssd = 1 if "SSD" in x.upper() else 0
    return pd.Series({"Storage_GB": total_gb, "Has_SSD": has_ssd})


def parse_screen(row):
    res = row["ScreenResolution"]
    m = re.search(r"(\d+)\s*x\s*(\d+)", res)
    if m:
        w, h = int(m.group(1)), int(m.group(2))
        ppi = np.sqrt(w**2 + h**2) / row["Inches"]
    else:
        ppi = np.nan
    touchscreen = 1 if "Touchscreen" in res else 0
    ips = 1 if "IPS" in res else 0
    return pd.Series({"PPI": ppi, "Touchscreen": touchscreen, "IPS": ips})


def main():
    df = pd.read_csv(RAW_PATH, encoding="latin-1")

    df["Ram_GB"] = df["Ram"].apply(parse_ram)
    df["Weight_kg"] = df["Weight"].apply(parse_weight)
    df[["Cpu_Brand", "Cpu_GHz"]] = df["Cpu"].apply(parse_cpu)
    df["Gpu_Brand"] = df["Gpu"].apply(parse_gpu)
    df[["Storage_GB", "Has_SSD"]] = df["Memory"].apply(parse_memory)
    df[["PPI", "Touchscreen", "IPS"]] = df.apply(parse_screen, axis=1)

    keep_cols = [
        "Company", "Product", "TypeName", "Inches",
        "Ram_GB", "Weight_kg", "Cpu_Brand", "Cpu_GHz", "Gpu_Brand",
        "Storage_GB", "Has_SSD", "PPI", "Touchscreen", "IPS", "OpSys",
        "Price_euros",
    ]
    df = df[keep_cols].dropna().reset_index(drop=True)

    df.to_csv(OUT_PATH, index=False)
    print(f"Dataset bersih tersimpan: {OUT_PATH}")
    print("Shape:", df.shape)
    print(df.describe(include="all").T)


if __name__ == "__main__":
    main()
