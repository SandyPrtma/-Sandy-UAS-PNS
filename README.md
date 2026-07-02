# Simulator Rekomendasi Laptop

Proyek UAS Minggu 16 — Pemodelan & Simulasi.
Integrasi akhir: **Preprocessing (Encoding+Scaler) → ML (Prediksi Harga) → XAI (SHAP)
→ SPK (AHP + SAW/TOPSIS) → Rekomendasi**, ditampilkan dalam dashboard Streamlit interaktif.

Dataset: `laptop_price.csv` (1303 laptop, 13 kolom spesifikasi & harga — diupload pengguna).

## Studi Kasus

Konsumen ingin membeli laptop tapi bingung memilih di antara banyak opsi. Simulator
ini (1) memprediksi **harga wajar** sebuah konfigurasi laptop hipotetis dari
spesifikasinya, lalu (2) membandingkannya dengan laptop nyata di pasar berdasarkan
kombinasi **Harga, Performa, dan Portabilitas**.

## Struktur Proyek

```
.
├── app.py                        # Dashboard Streamlit utama (alur UI & logic)
├── utils.py                      # Konstanta, helper format, loader model/data
├── assets/
│   └── style.css                 # CSS custom untuk tema dashboard
├── spk.py                        # Modul SPK: AHP, SAW, TOPSIS (generik)
├── training_model.ipynb          # Notebook dokumentasi: load dataset + training model
├── requirements.txt              # Dependency + versi pasti (replayability)
├── data/
│   ├── laptop_price_raw.csv      # Dataset mentah (upload pengguna)
│   ├── prepare_dataset.py        # Feature engineering
│   └── laptop_dataset.csv        # Dataset bersih siap ML
└── models/
    ├── train_model.py            # Script training model ML
    ├── preprocessor.joblib       # ColumnTransformer (scaler + one-hot encoder)
    ├── model_harga.joblib        # RandomForestRegressor terlatih
    ├── pipeline_full.joblib      # Pipeline lengkap (preprocessor + model)
    └── metrics.json              # RMSE, R2, MAPE, opsi kategori untuk dashboard
```

## Cara Menjalankan (Reproducibility)

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

# (Opsional) Bangun ulang dataset & model dari raw csv
python3 data/prepare_dataset.py
python3 models/train_model.py

streamlit run app.py
```

Dashboard terbuka di `http://localhost:8501`.

## Feature Engineering

Kolom mentah diubah menjadi fitur numerik/kategori:

| Kolom mentah | Fitur turunan |
|---|---|
| `Ram` ("8GB") | `Ram_GB` |
| `Weight` ("1.37kg") | `Weight_kg` |
| `Cpu` ("Intel Core i5 2.3GHz") | `Cpu_Brand`, `Cpu_GHz` |
| `Gpu` ("Nvidia GeForce MX150") | `Gpu_Brand` |
| `Memory` ("128GB SSD + 1TB HDD") | `Storage_GB` (total), `Has_SSD` |
| `ScreenResolution` | `PPI`, `Touchscreen`, `IPS` |
| `Company`, `TypeName`, `OpSys` | one-hot encoded langsung |

## Performa Model

- **RMSE**: ≈ €325 (≈ Rp6,6 juta pada kurs acuan)
- **R²**: ≈ 0.79
- **MAPE**: ≈ 18%
- Fitur paling berpengaruh (SHAP): **Ram_GB**, disusul **Cpu_GHz**, **PPI**, **Has_SSD**.

## Mata Uang

Dataset asli berdenominasi **Euro** (dari `laptop_price.csv`). Seluruh tampilan di
dashboard dikonversi ke **Rupiah** menggunakan kurs acuan `EUR_TO_IDR = 20.400`
(mid-market, awal Juli 2026) yang didefinisikan di `app.py`. Karena konversi mata
uang adalah perkalian dengan konstanta, hasil prediksi ML, RMSE, dan nilai SHAP
tetap valid secara matematis saat dikonversi (tidak perlu re-training). Untuk
memperbarui kurs, cukup ubah nilai `EUR_TO_IDR` di `app.py`.

## Tampilan (UI)

Dashboard menggunakan tema custom (gradient hero banner, kartu metrik, sidebar
gelap) dan grafik interaktif **Plotly**:
- Waterfall chart SHAP (ganti dari matplotlib statis)
- Tabel ranking SPK dengan medali 🥇🥈🥉 dan highlight baris laptop custom
- Bar chart skor SAW & radar chart perbandingan kriteria (Top Pick vs Custom)
- Pie chart bobot AHP

## Kriteria Kelayakan yang Dipenuhi (Landasan Teori Minggu 16)

| Kriteria | Implementasi |
|---|---|
| Fungsionalitas Prediktif | RandomForestRegressor, RMSE/R²/MAPE ditampilkan di dashboard |
| Transparansi (Explainability) | SHAP waterfall plot per prediksi |
| Kapasitas Preskriptif | Ranking rekomendasi via AHP + SAW/TOPSIS terhadap laptop nyata |
| Interaktivitas | Slider & dropdown What-If real-time di sidebar |

## Catatan Etika Data

Dataset berisi data **produk** (spesifikasi & harga laptop), bukan data individu,
sehingga tidak ada isu PII pada dataset ini. Jika di kemudian hari ditambahkan data
pembeli (nama, email, riwayat transaksi), kolom tersebut wajib dianonimkan sebelum
ditampilkan di dashboard publik.
