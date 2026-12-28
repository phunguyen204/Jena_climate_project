"""Bước 3 & 4: K-Means đối chứng, bất thường theo mùa, dự báo T(t+24h), kiểm định & độ ổn định (CV-05 -> CV-10)."""

from itertools import combinations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "jena_climate_2009_2016.csv"
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "jena_hourly_clean.parquet"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"

SELECTED_FEATURES = ["p (mbar)", "T (degC)", "rh (%)", "VPdef (mbar)", "wv (m/s)", "Wx", "Wy"]
ANOMALY_VARS = ["T (degC)", "p (mbar)", "wv (m/s)"]
STAT_VARS = ["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)"]
VERIFY_COLS = ["section", "item", "mae", "rmse", "r2", "stat", "p_value", "alpha_bonf", "pass_bonferroni", "pct_2009_2012", "pct_2013_2016", "abs_diff_pct"]
SPLIT_DATE = pd.Timestamp("2013-01-01 00:00:00")
SEASON_MAP = {12: "Đông", 1: "Đông", 2: "Đông", 3: "Xuân", 4: "Xuân", 5: "Xuân", 6: "Hạ", 7: "Hạ", 8: "Hạ", 9: "Thu", 10: "Thu", 11: "Thu"}
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

def run_kmeans_contrast(df_raw: pd.DataFrame, df_clean: pd.DataFrame, csv_path: Path | None = None, fig_path: Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Đối chứng phân cụm K-Means (K=4) giữa dữ liệu thô và dữ liệu sạch chuẩn hóa Z-score."""
    raw_num = df_raw.drop(columns=["Date Time"], errors="ignore")
    raw_err = ((raw_num["wv (m/s)"] < 0) | (raw_num["max. wv (m/s)"] < 0)).to_numpy()
    cases = [
        ("raw", raw_num, raw_num.to_numpy(dtype=float), raw_err, "Trước làm sạch (Thô & lỗi -9999.0)"),
        ("clean", df_clean, StandardScaler().fit_transform(df_clean[SELECTED_FEATURES]),
         np.zeros(len(df_clean), dtype=bool), "Sau làm sạch (7 biến chuẩn hóa Z-score)"),
    ]
    rows, labels_out, cache = [], {}, []
    for tag, df_p, X, err, title in cases:
        labels = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X)
        sil = float(silhouette_score(X, labels, sample_size=(10000 if len(X) > 10000 else None), random_state=42))
        labels_out[tag] = labels
        cache.append((tag, df_p, labels, err, sil, title))
        for cid in range(4):
            m = labels == cid
            means = df_p.loc[m, ["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)"]].mean().round(2).to_dict()
            rows.append({"dataset": tag, "cluster": cid, "count": int(m.sum()), "pct": round(100.0 * float(m.mean()), 4),
                         "err_rows": int((m & err).sum()), "silhouette": round(sil, 4), **means})

    compare_df = pd.DataFrame(rows)
    if csv_path is not None:
        compare_df.to_csv(csv_path, index=False)
    if fig_path is not None:
        rng = np.random.default_rng(42)
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=300)
        for ax, (tag, df_p, labels, err, sil, title) in zip(axes, cache):
            sub_df = compare_df[compare_df["dataset"] == tag].reset_index(drop=True)
            idx = np.unique(np.concatenate([rng.choice(len(df_p), min(6000, len(df_p)), replace=False), np.flatnonzero(err)]))
            for cid in range(4):
                pts = idx[labels[idx] == cid]
                ax.scatter(df_p["T (degC)"].iloc[pts], df_p["wv (m/s)"].iloc[pts], s=13, alpha=0.5,
                           label=f"Cụm {cid} ({sub_df.loc[cid, 'pct']:.2f}%)")
            ax.scatter(sub_df["T (degC)"], sub_df["wv (m/s)"], marker="*", s=190, c="black", edgecolor="white", zorder=5, label="Tâm cụm")
            note = "cao giả tạo do cụm lỗi -9999" if tag == "raw" else "4 chế độ thời tiết thực tế"
            ax.set(title=f"{title}\nSilhouette = {sil:.4f} ({note})", xlabel="Nhiệt độ T (°C)", ylabel="Tốc độ gió wv (m/s)")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="center left" if tag == "raw" else "upper right", fontsize=8.5)
        fig.suptitle("Đối chứng phân cụm K-Means (K=4): Tác động của lỗi cảm biến -9999.0 và chuẩn hóa", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(fig_path, dpi=300)
        plt.close(fig)
    return compare_df, labels_out["clean"]

def detect_seasonal_anomalies(df_clean: pd.DataFrame, fig_path: Path | None = None) -> pd.DataFrame:
    """Phát hiện thời tiết cực đoan theo 4 mùa bằng Seasonal Z-score (|Z| > 3.0)."""
    flags = pd.DataFrame({"season": df_clean.index.month.map(SEASON_MAP)}, index=df_clean.index)
    for col in ANOMALY_VARS:
        grp = df_clean.groupby(flags["season"])[col]
        flags[col] = ((df_clean[col] - grp.transform("mean")) / grp.transform("std")).abs() > 3.0
    seasons = ["Xuân", "Hạ", "Thu", "Đông"]
    counts = flags.groupby("season")[ANOMALY_VARS].sum().reindex(seasons, fill_value=0).astype(int)
    print(f"[CV-06] Số điểm bất thường theo mùa (|Z| > 3.0):\n{counts}")

    if fig_path is not None:
        colors = {"Xuân": "#2ca02c", "Hạ": "#d62728", "Thu": "#ff7f0e", "Đông": "#1f77b4"}
        fig, axes = plt.subplots(2, 1, figsize=(14.5, 7.5), dpi=300, sharex=True)
        for ax, col in zip(axes, ["T (degC)", "p (mbar)"]):
            ax.plot(df_clean.index, df_clean[col], color="#64748b", lw=0.5, alpha=0.75, label="Chuỗi 1 giờ")
            for sn in seasons:
                m = (flags["season"] == sn) & flags[col]
                ax.scatter(df_clean.index[m], df_clean.loc[m, col], s=15, color=colors[sn], zorder=4, label=f"{sn} ({int(m.sum())})")
            ax.margins(y=0.18)
            ax.set(ylabel=col, title=f"Bất thường {col} theo mùa — Tổng: {int(flags[col].sum())} giờ (|Z| > 3.0)")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="upper right", ncol=5, fontsize=8.5)
        axes[-1].set_xlabel(f"Thời gian (2009–2016) | Ghi chú: Gió mạnh wv (m/s) có {int(flags['wv (m/s)'].sum())} giờ bất thường (|Z| > 3.0)")
        fig.suptitle("Phát hiện thời tiết cực đoan theo mùa tại Jena (Seasonal |Z| > 3.0, 2009–2016)", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(fig_path, dpi=300)
        plt.close(fig)
    return flags

def build_forecast_features(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Tạo 16 đặc trưng hiện tại, trễ, sai phân, chu kỳ và biến mục tiêu T(t+24h)."""
    feat = df_clean[SELECTED_FEATURES].copy()
    feat["T_lag1"], feat["T_lag24"], feat["T_lag48"] = df_clean["T (degC)"].shift(1), df_clean["T (degC)"].shift(24), df_clean["T (degC)"].shift(48)
    feat["T_diff24"] = df_clean["T (degC)"] - feat["T_lag24"]
    feat["p_diff24"] = df_clean["p (mbar)"] - df_clean["p (mbar)"].shift(24)
    feat["hour_sin"], feat["hour_cos"] = np.sin(2.0 * np.pi * df_clean.index.hour / 24.0), np.cos(2.0 * np.pi * df_clean.index.hour / 24.0)
    feat["doy_sin"], feat["doy_cos"] = np.sin(2.0 * np.pi * df_clean.index.day_of_year / 365.25), np.cos(2.0 * np.pi * df_clean.index.day_of_year / 365.25)
    feat["target_T24h"] = df_clean["T (degC)"].shift(-24)
    return feat.dropna()

def run_forecast_24h(df_clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia tập cứng tại mốc 2013-01-01 (chống rò rỉ nhãn) và đánh giá 3 mô hình dự báo T(t+24h)."""
    feat = build_forecast_features(df_clean)
    fcols = [c for c in feat.columns if c != "target_T24h"]
    X_train, y_train = feat.loc[(feat.index + pd.Timedelta(hours=24)) < SPLIT_DATE, fcols], feat.loc[(feat.index + pd.Timedelta(hours=24)) < SPLIT_DATE, "target_T24h"]
    X_test, y_test = feat.loc[feat.index >= SPLIT_DATE, fcols], feat.loc[feat.index >= SPLIT_DATE, "target_T24h"]
    scaler = StandardScaler()
    X_train_sc, X_test_sc = scaler.fit_transform(X_train), scaler.transform(X_test)

    preds = {
        "Persistence": X_test["T (degC)"].to_numpy(),
        "Ridge": Ridge(alpha=1.0).fit(X_train_sc, y_train).predict(X_test_sc),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=150, random_state=42).fit(X_train_sc, y_train).predict(X_test_sc),
    }
    rows = [{"model": name, "mae": round(float(mean_absolute_error(y_test, p)), 4),
             "rmse": round(float(np.sqrt(mean_squared_error(y_test, p))), 4),
             "r2": round(float(r2_score(y_test, p)), 4), "train_rows": len(X_train), "test_rows": len(X_test)}
            for name, p in preds.items()]
    return pd.DataFrame(rows), pd.DataFrame({"y_true": y_test, **preds}, index=X_test.index)

def run_statistical_tests(df_clean: pd.DataFrame, clean_labels: np.ndarray) -> pd.DataFrame:
    """Kiểm định Kruskal-Wallis (tổng thể) và Mann-Whitney U (cặp) kèm hiệu chỉnh Bonferroni."""
    labels = np.asarray(clean_labels)
    assert len(df_clean) == len(labels), "Số lượng nhãn cụm không khớp số dòng df_clean!"
    clusters = sorted(int(c) for c in np.unique(labels))
    pairs, vars_use = list(combinations(clusters, 2)), [c for c in STAT_VARS if c in df_clean.columns]
    assert len(clusters) >= 2 and len(vars_use) > 0, "Cần tối thiểu 2 cụm và 1 biến khí tượng!"
    alpha_kw, alpha_mwu, rows = 0.05 / len(vars_use), 0.05 / (len(vars_use) * len(pairs)), []
    for col in vars_use:
        groups = {c: df_clean.loc[labels == c, col].to_numpy() for c in clusters}
        h_stat, kw_p = kruskal(*(groups[c] for c in clusters))
        rows.append({"section": "kruskal_wallis", "item": col, "stat": round(float(h_stat), 4), "p_value": float(kw_p), "alpha_bonf": round(alpha_kw, 6), "pass_bonferroni": bool(kw_p < alpha_kw)})
        for c1, c2 in pairs:
            u_stat, u_p = mannwhitneyu(groups[c1], groups[c2], alternative="two-sided")
            rows.append({"section": "mann_whitney_u", "item": f"{col}|C{c1}_vs_C{c2}", "stat": round(float(u_stat), 4), "p_value": float(u_p), "alpha_bonf": round(alpha_mwu, 6), "pass_bonferroni": bool(u_p < alpha_mwu)})
    return pd.DataFrame(rows)

def run_temporal_stability(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Fit StandardScaler + K-Means (K=4) chỉ trên 2009-2012, gán nhãn cho 2013-2016 để kiểm chứng ổn định."""
    df_p1, df_p2 = df_clean.loc[df_clean.index < SPLIT_DATE, SELECTED_FEATURES], df_clean.loc[df_clean.index >= SPLIT_DATE, SELECTED_FEATURES]
    assert len(df_p1) >= 4 and len(df_p2) >= 4 and df_p1.index.max() < SPLIT_DATE <= df_p2.index.min()
    scaler = StandardScaler()
    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(scaler.fit_transform(df_p1))
    lbl_p1, lbl_p2 = km.labels_, km.predict(scaler.transform(df_p2))
    rows = []
    for cid in range(4):
        p1, p2 = round(100.0 * float((lbl_p1 == cid).mean()), 2), round(100.0 * float((lbl_p2 == cid).mean()), 2)
        rows.append({"section": "cluster_stability", "item": f"Cluster_{cid}", "pct_2009_2012": p1, "pct_2013_2016": p2, "abs_diff_pct": round(abs(p1 - p2), 2)})
    return pd.DataFrame(rows)

def plot_temporal_forecast(preds_df: pd.DataFrame, metrics_df: pd.DataFrame, stab_df: pd.DataFrame, fig_path: Path) -> None:
    """Vẽ biểu đồ 2 khung (300 DPI): Thực tế vs Dự báo +24h (14 ngày) và Độ ổn định 4 cụm 2 giai đoạn."""
    sub = preds_df.loc["2015-04-01":"2015-04-14 23:00:00"]
    sub = sub if len(sub) >= 48 else preds_df.iloc[:min(336, len(preds_df))]
    m_map = metrics_df.set_index("model")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax1.plot(sub.index, sub["y_true"], color="#0f172a", lw=2.0, label="Thực tế T(t+24h)")
    for name, col, ls, lw in [("Persistence", "#94a3b8", "--", 1.2), ("Ridge", "#2563eb", "-.", 1.5), ("HistGradientBoosting", "#dc2626", "-", 1.6)]:
        r = m_map.loc[name]
        ax1.plot(sub.index, sub[name], color=col, ls=ls, lw=lw, label=f"{name} (MAE={r['mae']:.2f}°C, RMSE={r['rmse']:.2f}°C)")
    ax1.margins(y=0.22)
    ax1.tick_params(axis="x", rotation=22)
    ax1.set(title="Khung 1: Thực tế vs Dự báo nhiệt độ +24h (Trích đoạn 14 ngày tập Test)", xlabel="Thời gian (Tập Test độc lập 2013–2016)", ylabel="Nhiệt độ T (°C)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True)
    x = np.arange(len(stab_df))
    b1 = ax2.bar(x - 0.18, stab_df["pct_2009_2012"], 0.36, color="#1d4ed8", label="Train 2009–2012 (%)")
    b2 = ax2.bar(x + 0.18, stab_df["pct_2013_2016"], 0.36, color="#f97316", label="Test 2013–2016 (%)")
    ax2.bar_label(b1, fmt="%.1f%%", padding=2, fontsize=8)
    ax2.bar_label(b2, fmt="%.1f%%", padding=2, fontsize=8)
    ax2.set_xticks(x, [f"Cụm {i}\n(|Δ|={d:.2f}%)" for i, d in enumerate(stab_df["abs_diff_pct"])])
    ax2.set(ylim=(0, max(float(stab_df[["pct_2009_2012", "pct_2013_2016"]].to_numpy().max()) * 1.22, 10.0)), xlabel="Chế độ thời tiết (K-Means fit trên 2009–2012)", ylabel="Tỷ lệ phân bố (%)", title="Khung 2: Độ ổn định 4 cụm (2009–2012 vs 2013–2016)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.suptitle("Dự báo nhiệt độ +24h và kiểm chứng độ ổn định cụm theo thời gian (2009–2012 -> 2013–2016)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)

def main() -> None:
    """Điều phối chạy trọn vẹn Script 02 (CV-05 -> CV-10): K-Means, bất thường, dự báo, kiểm định & ổn định."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df_raw, df_clean = pd.read_csv(RAW_DATA_PATH), pd.read_parquet(PROCESSED_DATA_PATH)
    _, clean_labels = run_kmeans_contrast(df_raw, df_clean, TABLES_DIR / "04_before_after_mining.csv", FIGURES_DIR / "02_kmeans_before_after.png")
    detect_seasonal_anomalies(df_clean, FIGURES_DIR / "03_weather_anomalies.png")
    metrics_df, preds_df = run_forecast_24h(df_clean)
    print(f"[CV-08] Dự báo Test 2013–2016 ({len(clean_labels)} nhãn sạch):\n{metrics_df.to_string(index=False)}")
    stats_df, stab_df = run_statistical_tests(df_clean, clean_labels), run_temporal_stability(df_clean)
    fc_rows = metrics_df.rename(columns={"model": "item"}).assign(section="forecast")[["section", "item", "mae", "rmse", "r2"]]
    verify_df = pd.concat([fc_rows, stats_df, stab_df], ignore_index=True).reindex(columns=VERIFY_COLS)
    verify_df.to_csv(TABLES_DIR / "05_forecast_and_verify.csv", index=False)
    plot_temporal_forecast(preds_df, metrics_df, stab_df, FIGURES_DIR / "04_temporal_forecast.png")
    kw_ok = int(stats_df.loc[stats_df["section"] == "kruskal_wallis", "pass_bonferroni"].sum())
    mwu_ok = int(stats_df.loc[stats_df["section"] == "mann_whitney_u", "pass_bonferroni"].sum())
    print(f"[CV-09 & CV-10] KW={kw_ok}/4, MWU={mwu_ok}/24, max |Δ| cụm={stab_df['abs_diff_pct'].max():.2f}% -> 05_forecast_and_verify.csv & 04_temporal_forecast.png")

if __name__ == "__main__":
    main()
