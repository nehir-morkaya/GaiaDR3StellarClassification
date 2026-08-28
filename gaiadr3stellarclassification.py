# -*- coding: utf-8 -*-
"""
Unsupervised Identification of Stellar Populations in Gaia DR3
HR + Kinematik (vT) ile 3B Kümeleme ve Çok Aşamalı Doğrulama (MERGED FINAL)

- Veri      : gaiadr3.gaia_source (Gaia DR3)
- Özellikler: bp_rp, abs_g (M_G), vT_log = log10(vT+1)
- Modeller  : GMM (ana), KMeans (karşılaştırma)
- K seçimi  : BIC (GMM)
- İç kalite : Silhouette / Davies-Bouldin / Calinski-Harabasz

KANIT ZİNCİRİ:
(i)   Kinematik proxy sanity check (vT-proxy) — bağımsız doğrulama değil.
(ii)  ΔM_G ofset testi (quantile-based): fastest 5% vs slowest 50%  (fiziksel ilişki)
(iii) ΔM_G ofset testi (cluster-based): GMM high-vT cluster vs others (algoritma zincirini kapatır)
(iv)  Sağlamlık: |b| > 30° alt örnekleminde ofset testlerini tekrar et (toz/extinction etkisini sınırlamak)

Not: vT sadece teğetsel hız proxy’sidir; tam 3B uzay hızı değildir (RV yok).
"""

# Colab:
# !pip install astroquery -q

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from astroquery.gaia import Gaia
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)

import warnings
warnings.filterwarnings("ignore")

import time
import random
import requests


# ------------------------------------------------------------
# 0) AYARLAR
# ------------------------------------------------------------
N = 60000
PARALLAX_MIN = 1.0
PARALLAX_OVER_ERR_MIN = 10

RUWE_MAX = 1.4
VIS_PERIODS_MIN = 8

G_MIN, G_MAX = 6, 20
VT_MAX = 500

K_RANGE = range(2, 16)
RANDOM_SEED = 42

# HR kırpma
BP_RP_MIN, BP_RP_MAX = -0.5, 4.0
MG_MIN, MG_MAX = -5, 15

# Ofset testi parametreleri
HI_Q = 0.95
LO_Q = 0.50
MS_BP_MIN, MS_BP_MAX = 0.6, 3.2
MS_MG_MIN, MS_MG_MAX = 4.0, 13.5
N_BINS = 13
MIN_BIN_N = 20  # her grupta bin başına min yıldız

# Bootstrap
N_BOOT = 500
CI_LO, CI_HI = 2.5, 97.5

# Sağlamlık: galaktik enlem
B_LAT_MIN = 30.0

# Grafik ayarı
VT_HIST_XMAX = 250

# İstersen cache (Gaia stabil değilken çok işe yarar)
USE_CACHE = False
CACHE_PATH = "gaia_sample.parquet"


# ------------------------------------------------------------
# 1) DAYANIKLI GAIA SORGUSU (Retry + Backoff)
# ------------------------------------------------------------
def run_gaia_query_with_retry(query: str, attempts: int = 6, base_sleep: float = 4.0, use_async: bool = True):
    last_err = None
    for i in range(1, attempts + 1):
        try:
            job = Gaia.launch_job_async(query) if use_async else Gaia.launch_job(query)
            return job.get_results().to_pandas()
        except requests.exceptions.HTTPError as e:
            last_err = e
            sleep = base_sleep * (2 ** (i - 1)) + random.uniform(0, 1.0)
            print(f"[Retry {i}/{attempts}] HTTPError: {e} -> {sleep:.1f}s")
            time.sleep(sleep)
        except Exception as e:
            last_err = e
            sleep = base_sleep * (2 ** (i - 1)) + random.uniform(0, 1.0)
            print(f"[Retry {i}/{attempts}] Hata: {e} -> {sleep:.1f}s")
            time.sleep(sleep)
    raise RuntimeError(f"Gaia sorgusu {attempts} denemede de başarısız oldu. Son hata: {last_err}")


# ------------------------------------------------------------
# 2) İç kümeleme skorları (Silhouette pahalı → sample_size düşük)
# ------------------------------------------------------------
def clustering_scores(X, labels, sample_size=2000, random_state=42):
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= len(X):
        return np.nan, np.nan, np.nan

    sil = silhouette_score(
        X, labels,
        sample_size=min(sample_size, len(X)),
        random_state=random_state
    )
    db = davies_bouldin_score(X, labels)
    ch = calinski_harabasz_score(X, labels)
    return sil, db, ch


# ------------------------------------------------------------
# 3) Proxy sanity check (vT zaten feature → bağımsız doğrulama değil)
# ------------------------------------------------------------
def proxy_validation(df, cluster_col, proxy_col="pop_proxy"):
    tmp = df[[cluster_col, proxy_col]].dropna().copy()
    count_table = pd.crosstab(tmp[cluster_col], tmp[proxy_col])
    frac_table = pd.crosstab(tmp[cluster_col], tmp[proxy_col], normalize="index")

    purity = count_table.max(axis=1).sum() / count_table.values.sum()
    ari = adjusted_rand_score(tmp[proxy_col].astype(str), tmp[cluster_col].astype(str))
    nmi = normalized_mutual_info_score(tmp[proxy_col].astype(str), tmp[cluster_col].astype(str))
    return count_table, frac_table, purity, ari, nmi


# ------------------------------------------------------------
# 4) ΔM_G Ofset testi (bin bazlı + genel ortalama CI) — vektörize bootstrap
# ------------------------------------------------------------
def offset_test(data, hi_mask, lo_mask, test_name, n_boot=N_BOOT, seed=42, make_plot=True):
    """
    ΔM_G = median(M_G|hi) - median(M_G|lo)  (renk binlerinde)
    Bootstrap ile:
      - her bin için %95 CI
      - genel ortalama (bin ortalaması) için %95 CI
    """
    rng = np.random.default_rng(seed)

    # Ana kol benzeri bölge
    ms_mask = data["bp_rp"].between(MS_BP_MIN, MS_BP_MAX) & data["abs_g"].between(MS_MG_MIN, MS_MG_MAX)
    d = data[ms_mask].copy()

    # Grupları ata
    d["grp"] = np.where(
        hi_mask.reindex(d.index, fill_value=False), "high",
        np.where(lo_mask.reindex(d.index, fill_value=False), "low", "mid")
    )
    d = d[d["grp"].isin(["high", "low"])].copy()

    # Renk binleri
    bins = np.linspace(MS_BP_MIN, MS_BP_MAX, N_BINS + 1)
    d["bin"] = pd.cut(d["bp_rp"], bins=bins, include_lowest=True)

    rows = []
    boot_cols = []

    for b, g in d.groupby("bin"):
        hi_vals = g.loc[g["grp"] == "high", "abs_g"].to_numpy()
        lo_vals = g.loc[g["grp"] == "low", "abs_g"].to_numpy()

        if len(hi_vals) < MIN_BIN_N or len(lo_vals) < MIN_BIN_N:
            continue

        obs = np.median(hi_vals) - np.median(lo_vals)

        # Vektörize bootstrap (n_boot x n_samples)
        idx_hi = rng.integers(0, len(hi_vals), size=(n_boot, len(hi_vals)))
        idx_lo = rng.integers(0, len(lo_vals), size=(n_boot, len(lo_vals)))

        boots = np.median(hi_vals[idx_hi], axis=1) - np.median(lo_vals[idx_lo], axis=1)
        ci_low, ci_high = np.percentile(boots, [CI_LO, CI_HI])

        rows.append({
            "bin_center": b.mid,
            "n_high": len(hi_vals),
            "n_low": len(lo_vals),
            "delta_MG": obs,
            "ci_low": ci_low,
            "ci_high": ci_high
        })
        boot_cols.append(boots)

    res = pd.DataFrame(rows).sort_values("bin_center").reset_index(drop=True)
    if res.empty:
        print(f"[{test_name}] Uyarı: Yeterli veri içeren bin bulunamadı (MIN_BIN_N / aralıkları kontrol).")
        return res, np.nan, (np.nan, np.nan)

    # Genel ortalama CI (her bootstrap turunda binlerin ortalaması)
    boot_matrix = np.column_stack(boot_cols)  # (n_boot, n_bins)
    overall_boots = boot_matrix.mean(axis=1)
    overall_mean = float(res["delta_MG"].mean())
    o_lo, o_hi = np.percentile(overall_boots, [CI_LO, CI_HI])

    if make_plot:
        y = res["delta_MG"].to_numpy()
        x = res["bin_center"].to_numpy()
        yerr = np.vstack([y - res["ci_low"].to_numpy(), res["ci_high"].to_numpy() - y])

        plt.figure(figsize=(7.5, 4.5))
        plt.errorbar(x, y, yerr=yerr, fmt="o-", capsize=3)
        plt.axhline(0, linewidth=1, color="black")
        plt.xlabel("BP-RP (bin merkezleri)")
        plt.ylabel("ΔM_G = median(high) - median(low)")
        plt.title(f"{test_name}\n"
                  f"Mean ΔM_G = {overall_mean:+.3f} mag  (95% CI: {o_lo:+.3f}, {o_hi:+.3f})")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    return res, overall_mean, (float(o_lo), float(o_hi))


# ------------------------------------------------------------
# 5) GAIA VERİSİNİ AL
# ------------------------------------------------------------
print("1) Gaia DR3 sorgusu başlatılıyor...")

query = f"""
SELECT TOP {N}
  source_id,
  ra, dec, l, b,
  parallax, parallax_over_error,
  pmra, pmdec,
  phot_g_mean_mag, bp_rp,
  ruwe, visibility_periods_used, phot_bp_rp_excess_factor,
  random_index
FROM gaiadr3.gaia_source
WHERE parallax IS NOT NULL
  AND parallax > {PARALLAX_MIN}
  AND parallax_over_error > {PARALLAX_OVER_ERR_MIN}
  AND pmra IS NOT NULL
  AND pmdec IS NOT NULL
  AND phot_g_mean_mag IS NOT NULL
  AND bp_rp IS NOT NULL
  AND phot_g_mean_mag BETWEEN {G_MIN} AND {G_MAX}
  AND ruwe < {RUWE_MAX}
  AND visibility_periods_used > {VIS_PERIODS_MIN}
ORDER BY random_index
"""

if USE_CACHE:
    try:
        df = pd.read_parquet(CACHE_PATH)
        print(f"   Cache okundu: {CACHE_PATH} (N={len(df)})")
    except Exception:
        df = run_gaia_query_with_retry(query, attempts=6, base_sleep=4, use_async=True)
        df.to_parquet(CACHE_PATH, index=False)
        print(f"   Cache yazıldı: {CACHE_PATH}")
else:
    df = run_gaia_query_with_retry(query, attempts=6, base_sleep=4, use_async=True)

print(f"   İndirilen satır: {len(df)}")


# ------------------------------------------------------------
# 6) KALİTE FİLTRELERİ + FİZİKSEL DÖNÜŞÜMLER
# ------------------------------------------------------------
df = df.dropna(subset=["bp_rp", "phot_g_mean_mag", "parallax", "pmra", "pmdec"]).copy()

# Fotometrik kalite (BP/RP excess factor bandı)
df = df[df["phot_bp_rp_excess_factor"] < (1.3 + 0.06 * df["bp_rp"]**2)]
df = df[df["phot_bp_rp_excess_factor"] > (1.0 + 0.015 * df["bp_rp"]**2)]
print(f"   Fotometri filtresi sonrası: {len(df)}")

print("2) Fiziksel dönüşümler (M_G, vT) hesaplanıyor...")

# M_G
df["abs_g"] = df["phot_g_mean_mag"] + 5 * np.log10(df["parallax"] / 1000.0) + 5

# vT
mu = np.sqrt(df["pmra"]**2 + df["pmdec"]**2)
df["vT"] = 4.74047 * (mu / df["parallax"])

# Kırpma
df = df[(df["vT"] > 0) & (df["vT"] < VT_MAX)].copy()
df = df[(df["bp_rp"] > BP_RP_MIN) & (df["bp_rp"] < BP_RP_MAX) & (df["abs_g"] > MG_MIN) & (df["abs_g"] < MG_MAX)].copy()

# log dönüşümü
df["vT_log"] = np.log10(df["vT"] + 1)

print(f"   Dönüşüm+kırpma sonrası: {len(df)}")


# ------------------------------------------------------------
# 7) 3B KÜMELEME: GMM + KMeans, K taraması, skorlar
# ------------------------------------------------------------
print("3) 3B GMM ve KMeans için K taranıyor...")

X = df[["bp_rp", "abs_g", "vT_log"]].to_numpy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

bics = []
gmm_models = []
score_rows = []

for k in K_RANGE:
    gmm_k = GaussianMixture(n_components=k, covariance_type="full", random_state=RANDOM_SEED)
    gmm_k.fit(X_scaled)
    labels_gmm = gmm_k.predict(X_scaled)
    bic_k = gmm_k.bic(X_scaled)
    sil_gmm, db_gmm, ch_gmm = clustering_scores(X_scaled, labels_gmm, sample_size=2000, random_state=RANDOM_SEED)

    km_k = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_SEED)
    labels_km = km_k.fit_predict(X_scaled)
    sil_km, db_km, ch_km = clustering_scores(X_scaled, labels_km, sample_size=2000, random_state=RANDOM_SEED)

    bics.append(bic_k)
    gmm_models.append(gmm_k)
    score_rows.append({
        "k": k,
        "gmm_bic": bic_k,
        "gmm_silhouette": sil_gmm,
        "gmm_db": db_gmm,
        "gmm_ch": ch_gmm,
        "kmeans_silhouette": sil_km,
        "kmeans_db": db_km,
        "kmeans_ch": ch_km
    })

score_df = pd.DataFrame(score_rows)
print("\n--- K'lere göre skor tablosu ---")
print(score_df.round(4).to_string(index=False))

best_idx = int(np.argmin(bics))
best_k = list(K_RANGE)[best_idx]
gmm = gmm_models[best_idx]

if best_k == max(K_RANGE):
    print("\nUyarı: BIC taranan aralığın üst sınırında minimum yaptı (K üst sınırı artarsa daha düşük olabilir).")
print(f"\nBIC'e göre GMM için seçilen K (taranan aralık içinde): {best_k}")

df["cluster_gmm"] = gmm.predict(X_scaled)

kmeans = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_SEED)
df["cluster_kmeans"] = kmeans.fit_predict(X_scaled)

# High-vT cluster (GMM)
summary = (df.groupby("cluster_gmm")
           .agg(n=("source_id","count"),
                vT_med=("vT","median"),
                vT_p90=("vT", lambda x: np.percentile(x, 90)))
           .reset_index()
           .sort_values("vT_med", ascending=False))
high_vT_cluster = int(summary.iloc[0]["cluster_gmm"])
print(f"\nHigh-vT candidate cluster id (GMM): C{high_vT_cluster}")

# GMM confidence
proba = gmm.predict_proba(X_scaled)
df["confidence"] = proba.max(axis=1)

# Basit grafik seti
plt.figure(figsize=(7, 4))
plt.plot(list(K_RANGE), bics, marker="o")
plt.xlabel("K")
plt.ylabel("BIC (küçük daha iyi)")
plt.title("GMM için K seçimi (BIC)")
plt.grid(True, alpha=0.3)
plt.show()

plt.figure(figsize=(7, 9))
plt.scatter(df["bp_rp"], df["abs_g"], s=2, alpha=0.15)
plt.gca().invert_yaxis()
plt.xlabel("BP-RP")
plt.ylabel("M_G")
plt.title("HR Diyagramı (ham)")
plt.grid(True, alpha=0.2)
plt.show()

plt.figure(figsize=(7, 9))
plt.scatter(df["bp_rp"], df["abs_g"], c=df["cluster_gmm"], s=3, alpha=0.6)
plt.gca().invert_yaxis()
plt.xlabel("BP-RP")
plt.ylabel("M_G")
plt.title(f"HR Diyagramı – GMM cluster (K={best_k})")
plt.grid(True, alpha=0.2)
plt.show()

plt.figure(figsize=(7, 9))
sc = plt.scatter(df["bp_rp"], df["abs_g"], c=df["vT"], s=2, alpha=0.5)
plt.gca().invert_yaxis()
plt.xlabel("BP-RP")
plt.ylabel("M_G")
plt.title("HR üzerinde vT (km/s)")
plt.grid(True, alpha=0.2)
plt.colorbar(sc, label="vT (km/s)")
plt.show()

plt.figure(figsize=(10, 4))
for c in sorted(df["cluster_gmm"].unique()):
    plt.hist(df.loc[df["cluster_gmm"] == c, "vT"], bins=60, alpha=0.25, label=f"C{c}")
plt.xlabel("vT (km/s)")
plt.ylabel("count")
plt.title("GMM kümelerine göre vT dağılımı")
plt.xlim(0, VT_HIST_XMAX)
plt.grid(True, alpha=0.2)
plt.legend(ncol=3, fontsize=8)
plt.show()

plt.figure(figsize=(7, 9))
sc2 = plt.scatter(df["bp_rp"], df["abs_g"], c=df["confidence"], s=2, alpha=0.6)
plt.gca().invert_yaxis()
plt.xlabel("BP-RP")
plt.ylabel("M_G")
plt.title("GMM üyelik güveni (max posterior)")
plt.grid(True, alpha=0.2)
plt.colorbar(sc2, label="confidence")
plt.show()


# ------------------------------------------------------------
# 8) (i) Proxy sanity check
# ------------------------------------------------------------
print("\n4) Proxy sanity check (kinematik tutarlılık; bağımsız doğrulama değil)...")

df["pop_proxy"] = pd.cut(
    df["vT"],
    bins=[-np.inf, 40, 180, np.inf],
    labels=["low_vT_proxy", "mid_vT_proxy", "high_vT_proxy"]
)

count_gmm, frac_gmm, purity_gmm, ari_gmm, nmi_gmm = proxy_validation(df, "cluster_gmm", "pop_proxy")
count_km,  frac_km,  purity_km,  ari_km,  nmi_km  = proxy_validation(df, "cluster_kmeans", "pop_proxy")

proxy_compare = pd.DataFrame([
    {"model": "GMM",    "purity_vs_proxy": purity_gmm, "ARI_vs_proxy": ari_gmm, "NMI_vs_proxy": nmi_gmm},
    {"model": "KMeans", "purity_vs_proxy": purity_km,  "ARI_vs_proxy": ari_km,  "NMI_vs_proxy": nmi_km}
])
print(proxy_compare.round(4).to_string(index=False))


# ------------------------------------------------------------
# 9) (ii) & (iii) ΔM_G ofset testleri + (iv) |b| sağlamlık
# ------------------------------------------------------------
print("\n5A) Quantile-based ofset testi (fastest 5% vs slowest 50%) ...")
hi_q = df["vT"] >= df["vT"].quantile(HI_Q)
lo_q = df["vT"] <= df["vT"].quantile(LO_Q)
res_q, mean_q, ci_q = offset_test(df, hi_q, lo_q, "Quantile-based ΔM_G (bootstrap CI)", seed=RANDOM_SEED)

print("\n5B) Cluster-based ofset testi (GMM high-vT cluster vs others) ...")
hi_c = df["cluster_gmm"] == high_vT_cluster
lo_c = df["cluster_gmm"] != high_vT_cluster
res_c, mean_c, ci_c = offset_test(df, hi_c, lo_c, f"Cluster-based ΔM_G: C{high_vT_cluster} vs others (bootstrap CI)", seed=RANDOM_SEED + 1)

print(f"\n5C) Sağlamlık: |b| > {B_LAT_MIN}° alt örneklem ...")
df_highb = df[df["b"].abs() > B_LAT_MIN].copy()
print(f"   Alt örneklem: {len(df_highb)} / {len(df)}")

if len(df_highb) > 1500:
    hi_q_b = df_highb["vT"] >= df_highb["vT"].quantile(HI_Q)
    lo_q_b = df_highb["vT"] <= df_highb["vT"].quantile(LO_Q)
    _, mean_q_b, ci_q_b = offset_test(df_highb, hi_q_b, lo_q_b,
                                     f"Quantile-based ΔM_G, |b|>{B_LAT_MIN}° (bootstrap CI)", seed=RANDOM_SEED + 2)

    hi_c_b = df_highb["cluster_gmm"] == high_vT_cluster
    lo_c_b = df_highb["cluster_gmm"] != high_vT_cluster
    _, mean_c_b, ci_c_b = offset_test(df_highb, hi_c_b, lo_c_b,
                                     f"Cluster-based ΔM_G, |b|>{B_LAT_MIN}° (bootstrap CI)", seed=RANDOM_SEED + 3)
else:
    mean_q_b, ci_q_b = np.nan, (np.nan, np.nan)
    mean_c_b, ci_c_b = np.nan, (np.nan, np.nan)
    print("   Alt örneklem küçük; sağlamlık testleri atlandı.")


# ------------------------------------------------------------
# 10) SON ÖZET + LIMITATIONS
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("SONUÇ ÖZETİ (rapor cümleleri için)")
print("=" * 60)
print(f"GMM (K={best_k}) — high-vT candidate cluster: C{high_vT_cluster}")
print(f"(i)  Proxy sanity check: (GMM) purity={purity_gmm:.3f}, ARI={ari_gmm:.3f}, NMI={nmi_gmm:.3f}")
print(f"(ii) Quantile ΔM_G : {mean_q:+.3f} mag  (95% CI: {ci_q[0]:+.3f}, {ci_q[1]:+.3f})")
print(f"(iii)Cluster ΔM_G : {mean_c:+.3f} mag  (95% CI: {ci_c[0]:+.3f}, {ci_c[1]:+.3f})")
if not np.isnan(mean_q_b):
    print(f"(iv) |b|>{B_LAT_MIN}° Quantile ΔM_G : {mean_q_b:+.3f}  (95% CI: {ci_q_b[0]:+.3f}, {ci_q_b[1]:+.3f})")
    print(f"(iv) |b|>{B_LAT_MIN}° Cluster  ΔM_G : {mean_c_b:+.3f}  (95% CI: {ci_c_b[0]:+.3f}, {ci_c_b[1]:+.3f})")

print("""
LIMITATIONS (mülakat/rapor için):
1) vT yalnızca teğetsel hız proxy’sidir; tam 3B uzay hızı (U,V,W) değildir (radial velocity yok).
2) Proxy sanity check bağımsız doğrulama değildir; vT zaten kümeleme özelliği olduğu için kısmen döngüseldir.
3) Extinction (toz/sönümleme) tam düzeltilmedi; |b|>30° kontrolü yalnızca yaklaşık bir sağlamlık testidir.
4) Unresolved binaries (çözülemeyen ikililer) yıldızları sistematik olarak daha parlak gösterebilir; ofseti maskeleyebilir/şişirebilir.
5) 40/180 km/s proxy eşikleri kaba ve sezgiseldir; kesin thin/thick/halo sınıflaması iddia edilmemektedir.
""")

print("Bitti.")
