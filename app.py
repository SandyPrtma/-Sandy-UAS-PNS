"""
app.py
Simulator Rekomendasi Laptop: ML (prediksi harga) + XAI (SHAP) + SPK (AHP/SAW/TOPSIS)
Versi UI premium: Rupiah, custom styling, grafik interaktif Plotly.

CSS ada di assets/style.css, helper/konstanta ada di utils.py — file ini fokus
ke alur UI & logic saja supaya lebih ringkas dan gampang ditelusuri.

Cara menjalankan:
    streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from spk import ahp_weights, saw_score, topsis_score, normalize_matrix
from utils import (
    ALL_FEATURES, EUR_TO_IDR, PHYSICAL_LIMITS,
    rp, feature_label, performa_score, metric_card_html, load_assets_raw,
)

st.set_page_config(page_title="Simulator Rekomendasi Laptop", page_icon="💻", layout="wide")

with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_assets = st.cache_resource(load_assets_raw)
preprocessor, rf_model, metrics, df, explainer = load_assets()
CATS = metrics["category_options"]

# ---------------------------------------------------------------------------
# HERO BANNER
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero-banner">
    <h1>💻 Simulator Rekomendasi Laptop</h1>
    <p>Integrasi ML (prediksi harga) · XAI/SHAP (transparansi) · SPK AHP + SAW/TOPSIS (rekomendasi) — Minggu 16 UAS</p>
</div>
""", unsafe_allow_html=True)

with st.expander("📌 Problem Statement", expanded=False):
    st.markdown(
        "Konsumen ingin membeli laptop, tapi bingung memilih di antara puluhan opsi. "
        "Simulator ini membantu: (1) **memprediksi harga wajar** sebuah konfigurasi laptop "
        "hipotetis dari spesifikasinya, lalu (2) **membandingkannya** dengan laptop-laptop "
        "nyata di pasar berdasarkan kombinasi **Harga, Performa, dan Portabilitas**."
    )

# ---------------------------------------------------------------------------
# SIDEBAR - Live Intervention (What-If)
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🎛️ Konfigurasi Laptop")
st.sidebar.caption("Ubah nilai di bawah — hasil prediksi & ranking update otomatis.")

tipe_pilihan = st.sidebar.selectbox(
    "Tipe laptop", CATS["TypeName"],
    index=CATS["TypeName"].index("Notebook") if "Notebook" in CATS["TypeName"] else 0,
)
company_pilihan = st.sidebar.selectbox("Merek (brand)", CATS["Company"])
opsys_pilihan = st.sidebar.selectbox("Sistem Operasi", CATS["OpSys"])
cpu_brand_pilihan = st.sidebar.selectbox("Merek CPU", CATS["Cpu_Brand"])
gpu_brand_pilihan = st.sidebar.selectbox("Merek GPU", CATS["Gpu_Brand"])

st.sidebar.markdown("**Spesifikasi:**")
inches = st.sidebar.slider("Ukuran layar (inci)", 9.0, 20.0, 15.6, 0.1)
ram_gb = st.sidebar.slider("RAM (GB)", 2, 128, 8, 2)
storage_gb = st.sidebar.slider("Storage (GB)", 16, 4096, 256, 16)
cpu_ghz = st.sidebar.slider("Kecepatan CPU (GHz)", 0.5, 5.0, 2.5, 0.1)
weight_kg = st.sidebar.slider("Berat (kg)", 0.5, 6.0, 2.0, 0.05)
ppi = st.sidebar.slider("Kerapatan layar / PPI", 60.0, 400.0, 141.0, 1.0)
has_ssd = st.sidebar.checkbox("SSD", value=True)
touchscreen = st.sidebar.checkbox("Touchscreen", value=False)
ips = st.sidebar.checkbox("Panel IPS", value=True)

simulasi_upgrade = st.sidebar.checkbox(
    "🔁 Simulasikan upgrade RAM +8GB",
    help="Menunjukkan sensitivitas model terhadap kenaikan RAM 8GB dari nilai slider saat ini.",
)

input_row = {
    "Inches": inches, "Ram_GB": ram_gb, "Weight_kg": weight_kg, "Cpu_GHz": cpu_ghz,
    "Storage_GB": storage_gb, "PPI": ppi, "Has_SSD": int(has_ssd),
    "Touchscreen": int(touchscreen), "IPS": int(ips),
    "Company": company_pilihan, "TypeName": tipe_pilihan,
    "Cpu_Brand": cpu_brand_pilihan, "Gpu_Brand": gpu_brand_pilihan, "OpSys": opsys_pilihan,
}
if simulasi_upgrade:
    input_row["Ram_GB"] = min(128, input_row["Ram_GB"] + 8)

# ---------------------------------------------------------------------------
# ROBUSTNESS CHECK
# ---------------------------------------------------------------------------
peringatan = [
    f"⚠️ **{feat} = {input_row[feat]}** di luar rentang wajar ({lo}-{hi}). "
    "Model tidak dilatih pada rentang ini — prediksi berisiko tidak valid (drift)."
    for feat, (lo, hi) in PHYSICAL_LIMITS.items()
    if input_row[feat] < lo or input_row[feat] > hi
]
if peringatan:
    st.error("\n\n".join(peringatan))
    st.stop()

# ---------------------------------------------------------------------------
# PREDIKSI ML
# ---------------------------------------------------------------------------
X_input = pd.DataFrame([input_row])[ALL_FEATURES]
X_input_t = preprocessor.transform(X_input)
prediksi_harga_eur = float(rf_model.predict(X_input_t)[0])
prediksi_harga = prediksi_harga_eur * EUR_TO_IDR

rmse_idr = metrics["rmse"] * EUR_TO_IDR
lo_ci, hi_ci = max(0, prediksi_harga - rmse_idr), prediksi_harga + rmse_idr

c1, c2, c3 = st.columns(3)
c1.markdown(metric_card_html("💰 Prediksi Harga", rp(prediksi_harga),
                              "konfigurasi laptop saat ini", accent=True), unsafe_allow_html=True)
c2.markdown(metric_card_html("📏 Perkiraan Rentang (±RMSE)", f"{rp(lo_ci)} – {rp(hi_ci)}",
                              "rentang estimasi, bukan kepastian", value_size="1.25rem"), unsafe_allow_html=True)
c3.markdown(metric_card_html("📊 Model R² (validasi)", f"{metrics['r2']:.2f}",
                              f"MAPE ≈ {metrics['mape']:.1f}%"), unsafe_allow_html=True)

st.caption(
    f"ℹ️ Kurs acuan: 1 EUR ≈ {rp(EUR_TO_IDR)}. Rentang harga aktual di dataset: "
    f"{rp(metrics['target_min']*EUR_TO_IDR)} – {rp(metrics['target_max']*EUR_TO_IDR)}."
)

# ---------------------------------------------------------------------------
# XAI — SHAP (Plotly Waterfall)
# ---------------------------------------------------------------------------
st.markdown('<div class="section-title">🔍 Mengapa Harganya Segini?</div>', unsafe_allow_html=True)

shap_values = explainer(X_input_t)
raw_values = shap_values.values[0] * EUR_TO_IDR
base_value = float(np.array(explainer.expected_value).reshape(-1)[0]) * EUR_TO_IDR
feat_names_raw = list(preprocessor.get_feature_names_out())

order = np.argsort(-np.abs(raw_values))
TOP_N = 7
top_idx = order[:TOP_N]
rest_sum = raw_values[order[TOP_N:]].sum()

wf_labels = [feature_label(feat_names_raw[i]) for i in top_idx] + ["Fitur Lainnya"]
wf_values = [raw_values[i] for i in top_idx] + [rest_sum]

fig_wf = go.Figure(go.Waterfall(
    orientation="v",
    measure=["absolute"] + ["relative"] * len(wf_values) + ["total"],
    x=["Rata-rata Model"] + wf_labels + ["Prediksi Akhir"],
    y=[base_value] + wf_values + [0],
    text=[rp(base_value)] + [rp(v) for v in wf_values] + [rp(base_value + sum(wf_values))],
    textposition="outside",
    connector={"line": {"color": "#cbd5e1"}},
    increasing={"marker": {"color": "#ef4444"}},
    decreasing={"marker": {"color": "#3b82f6"}},
    totals={"marker": {"color": "#4338ca"}},
))
fig_wf.update_layout(
    height=430, margin=dict(l=10, r=10, t=20, b=10),
    plot_bgcolor="white", paper_bgcolor="white",
    font=dict(family="Inter, sans-serif", size=12, color="#1e1b4b"),
    yaxis=dict(title="Harga (Rp)", gridcolor="#f1f5f9"),
)
st.plotly_chart(fig_wf, use_container_width=True)

idx_top = top_idx[0]
top_feature = feature_label(feat_names_raw[idx_top])
top_contrib = raw_values[idx_top]
arah = "menaikkan" if top_contrib > 0 else "menurunkan"
st.markdown(f"""<div class="insight-box">
💡 Kontributor terbesar pada prediksi ini adalah <b>{top_feature}</b>, yang {arah} harga
sekitar <b>{rp(abs(top_contrib))}</b> dibanding rata-rata laptop di dataset.
</div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SPK — Rekomendasi (AHP + SAW/TOPSIS)
# ---------------------------------------------------------------------------
st.markdown('<div class="section-title">🧭 Bandingkan dengan Laptop Nyata</div>', unsafe_allow_html=True)

pairwise = [[1, 3, 5], [1/3, 1, 3], [1/5, 1/3, 1]]
bobot, cr = ahp_weights(pairwise)
kriteria_nama = ["Harga (cost)", "Performa (benefit)", "Portabilitas (cost)"]

col_w, col_pie = st.columns([1.3, 1])
with col_w:
    st.markdown("**Bobot Kriteria (AHP)**")
    st.dataframe(
        pd.DataFrame({"Kriteria": kriteria_nama, "Bobot": bobot.round(3)}),
        hide_index=True, use_container_width=True,
    )
    st.caption(f"Consistency Ratio (CR) = {cr:.3f} — {'✅ konsisten' if cr < 0.1 else '❌ perlu revisi'}")
with col_pie:
    fig_pie = go.Figure(go.Pie(
        labels=kriteria_nama, values=bobot, hole=0.55,
        marker=dict(colors=["#4338ca", "#8b5cf6", "#c4b5fd"]),
        textinfo="percent", textfont=dict(size=13),
    ))
    fig_pie.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0),
                           showlegend=True, legend=dict(font=dict(size=10)))
    st.plotly_chart(fig_pie, use_container_width=True)

kandidat = (
    df[df["TypeName"] == tipe_pilihan]
    .drop_duplicates(subset=["Company"])
    .sample(min(5, len(df[df["TypeName"] == tipe_pilihan])), random_state=7)
    .copy()
)
kandidat["Performa"] = kandidat.apply(performa_score, axis=1)
kandidat["Nama"] = "💼 " + kandidat["Company"] + " (" + kandidat["TypeName"] + ")"
kandidat["Harga_IDR"] = kandidat["Price_euros"] * EUR_TO_IDR
kandidat_tabel = kandidat[["Nama", "Harga_IDR", "Performa", "Weight_kg"]].rename(columns={"Harga_IDR": "Harga"})

custom_row = pd.DataFrame([{
    "Nama": "🆕 Laptop Custom Anda",
    "Harga": prediksi_harga,
    "Performa": performa_score(input_row),
    "Weight_kg": weight_kg,
}])
tabel = pd.concat([kandidat_tabel, custom_row], ignore_index=True)

matrix = tabel[["Harga", "Performa", "Weight_kg"]].values
types = ["cost", "benefit", "cost"]
tabel["Skor_SAW"] = saw_score(matrix, bobot, types)
tabel["Skor_TOPSIS"] = topsis_score(matrix, bobot, types)

norm_matrix_all = normalize_matrix(matrix, types)  # baris sejajar dengan 'tabel' SEBELUM sort

tabel = tabel.sort_values("Skor_SAW", ascending=False)
sort_order = tabel.index.to_numpy()
tabel = tabel.reset_index(drop=True)

MEDALS = ["🥇", "🥈", "🥉"]
tabel.insert(0, "Peringkat", [MEDALS[i] if i < 3 else f"#{i+1}" for i in range(len(tabel))])

is_custom = tabel["Nama"].str.contains("Custom")
row_colors = ["#d7f7dc" if c else ("#f8fafc" if i % 2 else "white") for i, c in enumerate(is_custom)]

fig_table = go.Figure(go.Table(
    columnwidth=[60, 200, 110, 90, 90, 90, 90],
    header=dict(
        values=["Peringkat", "Laptop", "Harga", "Performa", "Berat", "Skor SAW", "Skor TOPSIS"],
        fill_color="#4338ca", font=dict(color="white", size=12, family="Inter"),
        align="center", height=36,
    ),
    cells=dict(
        values=[
            tabel["Peringkat"], tabel["Nama"],
            [rp(v) for v in tabel["Harga"]],
            [f"{v:.1f}" for v in tabel["Performa"]],
            [f"{v:.2f} kg" for v in tabel["Weight_kg"]],
            [f"{v:.3f}" for v in tabel["Skor_SAW"]],
            [f"{v:.3f}" for v in tabel["Skor_TOPSIS"]],
        ],
        fill_color=[row_colors] * 7,
        align="center", height=32,
        font=dict(size=12, color="#1e1b4b", family="Inter"),
    ),
))
fig_table.update_layout(height=60 + 32 * len(tabel), margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig_table, use_container_width=True)

posisi_custom = int(tabel.index[is_custom][0]) + 1
top_pick = tabel.iloc[0]

col_bar, col_radar = st.columns(2)
with col_bar:
    fig_bar = go.Figure(go.Bar(
        x=tabel["Skor_SAW"], y=tabel["Nama"], orientation="h",
        marker=dict(color=["#10b981" if c else "#a5b4fc" for c in is_custom]),
        text=[f"{v:.3f}" for v in tabel["Skor_SAW"]], textposition="outside",
    ))
    fig_bar.update_layout(
        title="Skor SAW per Laptop", height=320, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white", paper_bgcolor="white",
        yaxis=dict(autorange="reversed"), xaxis=dict(gridcolor="#f1f5f9"),
        font=dict(family="Inter, sans-serif", size=11, color="#1e1b4b"),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with col_radar:
    # Ambil baris ternormalisasi (0-1) untuk Top Pick (posisi 0 setelah sort) & Custom,
    # dengan melacak balik ke index original sebelum sort.
    top_pick_orig_pos = int(sort_order[0])
    custom_orig_pos = int(sort_order[np.where(is_custom.values)[0][0]])
    top_norm_row = norm_matrix_all[top_pick_orig_pos]
    custom_norm_row = norm_matrix_all[custom_orig_pos]

    categories = ["Harga (murah=baik)", "Performa", "Portabilitas (ringan=baik)"]
    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(
        r=list(top_norm_row) + [top_norm_row[0]], theta=categories + [categories[0]],
        fill="toself", name=str(top_pick["Nama"]), line=dict(color="#4338ca"),
    ))
    fig_radar.add_trace(go.Scatterpolar(
        r=list(custom_norm_row) + [custom_norm_row[0]], theta=categories + [categories[0]],
        fill="toself", name="🆕 Laptop Custom Anda", line=dict(color="#10b981"),
    ))
    fig_radar.update_layout(
        title="Profil Kriteria: Top Pick vs Custom", height=320,
        margin=dict(l=30, r=30, t=40, b=10),
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        font=dict(family="Inter, sans-serif", size=11, color="#1e1b4b"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

st.markdown(f"""<div class="recommend-box">
🏆 <b>Laptop custom Anda berada di peringkat {posisi_custom} dari {len(tabel)}</b> dibanding sampel
laptop nyata bertipe <b>{tipe_pilihan}</b>, berdasarkan kombinasi Harga, Performa, dan Portabilitas.
Rekomendasi teratas saat ini: <b>{top_pick['Nama']}</b> (Skor SAW {top_pick['Skor_SAW']:.3f}).
</div>""", unsafe_allow_html=True)

if simulasi_upgrade:
    st.caption("💡 Simulasi upgrade RAM +8GB aktif — perhatikan perubahan harga & peringkat di atas.")

st.divider()
st.markdown("""<div class="ethics-box">
🔒 <b>Catatan Etika Data:</b> dataset ini berisi data <i>produk</i> (spesifikasi & harga laptop),
bukan data individu/konsumen, sehingga tidak ada isu PII. Jika di kemudian hari ditambahkan data
pembeli (nama, email, riwayat transaksi), kolom tersebut wajib dianonimkan sebelum ditampilkan
di dashboard publik.
</div>""", unsafe_allow_html=True)
