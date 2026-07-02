"""
spk.py
Modul Sistem Pendukung Keputusan (SPK / MCDM).
- AHP (Analytic Hierarchy Process)  -> bobot kriteria dari matriks perbandingan
  berpasangan, plus pengecekan konsistensi (CR).
- SAW  (Simple Additive Weighting)  -> ranking alternatif.
- TOPSIS                            -> ranking alternatif via jarak ke solusi ideal.

PRINSIP LOGIC CONSISTENCY (Landasan Teori Minggu 16):
Bobot kriteria "Harga" (bersumber dari prediksi ML) harus selaras dengan fitur
yang menurut SHAP paling berpengaruh terhadap harga. Jika SHAP menunjukkan RAM/
Storage sangat berpengaruh pada harga namun kriteria performa terkait diberi
bobot sangat kecil di SPK, rekomendasi sistem menjadi tidak konsisten secara
logika (lihat answers.md soal no. 2).
"""
import numpy as np


def ahp_weights(pairwise_matrix: np.ndarray):
    pairwise_matrix = np.array(pairwise_matrix, dtype=float)
    n = pairwise_matrix.shape[0]

    col_sum = pairwise_matrix.sum(axis=0)
    norm_matrix = pairwise_matrix / col_sum
    weights = norm_matrix.mean(axis=1)

    weighted_sum = pairwise_matrix @ weights
    lambda_max = (weighted_sum / weights).mean()
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0
    RI_TABLE = {1: 0, 2: 0, 3: 0.58, 4: 0.9, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41}
    ri = RI_TABLE.get(n, 1.45)
    cr = ci / ri if ri > 0 else 0

    return weights, cr


def normalize_matrix(matrix: np.ndarray, criteria_types: list):
    """Normalisasi matriks keputusan (0-1) ala SAW. Diekspos terpisah agar bisa
    dipakai ulang untuk visualisasi (mis. radar chart) tanpa duplikasi logika."""
    matrix = np.array(matrix, dtype=float)
    norm = np.zeros_like(matrix)
    for j, ctype in enumerate(criteria_types):
        col = matrix[:, j]
        if ctype == "benefit":
            norm[:, j] = col / col.max() if col.max() != 0 else 0
        else:
            norm[:, j] = col.min() / col if np.all(col != 0) else 0
    return norm


def saw_score(matrix: np.ndarray, weights: np.ndarray, criteria_types: list):
    norm = normalize_matrix(matrix, criteria_types)
    return norm @ np.array(weights)


def topsis_score(matrix: np.ndarray, weights: np.ndarray, criteria_types: list):
    matrix = np.array(matrix, dtype=float)
    denom = np.sqrt((matrix ** 2).sum(axis=0))
    denom[denom == 0] = 1
    norm = matrix / denom
    weighted = norm * np.array(weights)

    ideal_pos = np.zeros(matrix.shape[1])
    ideal_neg = np.zeros(matrix.shape[1])
    for j, ctype in enumerate(criteria_types):
        if ctype == "benefit":
            ideal_pos[j] = weighted[:, j].max()
            ideal_neg[j] = weighted[:, j].min()
        else:
            ideal_pos[j] = weighted[:, j].min()
            ideal_neg[j] = weighted[:, j].max()

    dist_pos = np.sqrt(((weighted - ideal_pos) ** 2).sum(axis=1))
    dist_neg = np.sqrt(((weighted - ideal_neg) ** 2).sum(axis=1))
    denom2 = dist_pos + dist_neg
    denom2[denom2 == 0] = 1e-9
    return dist_neg / denom2


if __name__ == "__main__":
    pairwise = [[1, 3, 5], [1/3, 1, 3], [1/5, 1/3, 1]]
    w, cr = ahp_weights(pairwise)
    print("Bobot AHP:", w.round(3), "| CR:", round(cr, 3))

    matrix = np.array([[1200, 70, 1.8], [900, 55, 1.3], [2000, 90, 2.4]])
    types = ["cost", "benefit", "cost"]  # Harga & Berat = cost, Performa = benefit
    print("SAW   :", saw_score(matrix, w, types).round(3))
    print("TOPSIS:", topsis_score(matrix, w, types).round(3))
