"""
Bước 1 & 2: Kiểm toán, làm sạch dữ liệu cảm biến, so sánh tần suất lấy mẫu & EDA.
Outputs: jena_hourly_clean.parquet, 01_data_audit.csv, 02_preprocessing_log.csv,
         03_summary_stats.csv, 01_seasonality_and_corr.png (300 DPI).
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import trim_mean

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "jena_climate_2009_2016.csv"
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "jena_hourly_clean.parquet"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"

WIND_COLS = ["wv (m/s)", "max. wv (m/s)"]
MAIN_VARS = ["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)"]
SELECTED_FEATURES = ["p (mbar)", "T (degC)", "rh (%)", "VPdef (mbar)", "wv (m/s)", "Wx", "Wy"]


def audit_raw_data(df: pd.DataFrame, dt: pd.Series) -> tuple[pd.DataFrame, int, int]:
    """Kiểm toán toàn bộ dữ liệu gốc (420.551 dòng) và xuất thống kê từng cột."""
    dup_count = int(dt.duplicated().sum())
    gap_count = int((dt.sort_values().diff() > pd.Timedelta(minutes=10)).sum())
    rows = [{
        "column": "Date Time", "dtype": str(dt.dtype), "count": int(dt.notna().sum()),
        "nan_count": int(dt.isna().sum()), "min": str(dt.min()), "max": str(dt.max()),
        "mean": np.nan, "median": np.nan, "neg_sensor_errors": 0,
        "duplicate_timestamps": dup_count, "time_gaps_gt_10min": gap_count,
    }]
    for col in df.columns[1:]:
        s = df[col]
        rows.append({
            "column": col, "dtype": str(s.dtype), "count": int(s.notna().sum()),
            "nan_count": int(s.isna().sum()), "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4), "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "neg_sensor_errors": int((s < 0).sum()) if col in WIND_COLS else 0,
            "duplicate_timestamps": 0, "time_gaps_gt_10min": 0,
        })
    return pd.DataFrame(rows), dup_count, gap_count


def clean_and_log(df_raw: pd.DataFrame, dt: pd.Series, dup_count: int, gap_count: int):
    """Tiền xử lý 6 bước có nhật ký quyết định và tự kiểm chứng bằng assert."""
    df = df_raw.copy()
    df["Date Time"] = dt
    logs = [("2.0", "Dữ liệu gốc 10 phút (2009-2016)",
             "Đọc CSV & parse Date Time (%d.%m.%Y %H:%M:%S)", 0, f"{df.shape[0]} x {df.shape[1]}")]

    out_of_order = int((df["Date Time"].diff() < pd.Timedelta(0)).sum())
    df = df.sort_values("Date Time").reset_index(drop=True)
    logs.append(("2.1", "Thứ tự thời gian chưa tăng dần nghiêm ngặt",
                 "Sắp xếp tăng dần theo Date Time", out_of_order, f"{df.shape[0]} x {df.shape[1]}"))

    wv_err, mwv_err = int((df["wv (m/s)"] < 0).sum()), int((df["max. wv (m/s)"] < 0).sum())
    for col in WIND_COLS:
        df.loc[df[col] < 0, col] = np.nan
    df_10min = df.copy()
    logs.append(("2.2", f"Lỗi cảm biến gió âm (-9999.0): {wv_err} wv, {mwv_err} max. wv",
                 "Đổi toàn bộ giá trị < 0 ở wv (m/s) và max. wv (m/s) thành NaN",
                 wv_err + mwv_err, f"{df.shape[0]} x {df.shape[1]}"))

    df = df.groupby("Date Time", sort=True).mean()
    logs.append(("2.3", f"Trùng lặp {dup_count} mốc Date Time",
                 "Gom nhóm theo Date Time và lấy trung bình (groupby.mean)",
                 dup_count, f"{df.shape[0]} x {df.shape[1]}"))

    df_hourly = df.resample("1h").mean()
    nan_rows, nan_cells = int(df_hourly.isna().any(axis=1).sum()), int(df_hourly.isna().sum().sum())
    df_hourly = df_hourly.interpolate(method="time")
    logs.append(("2.4", f"Nhiễu 10 phút & {gap_count} khe đứt quãng > 10 phút ({nan_rows} giờ khuyết)",
                 "Resample 10p -> 1h bằng trung bình & nội suy tuyến tính interpolate(method='time')",
                 nan_cells, f"{df_hourly.shape[0]} x {df_hourly.shape[1]}"))

    wd_rad = np.deg2rad(df_hourly["wd (deg)"])
    df_hourly["Wx"] = df_hourly["wv (m/s)"] * np.cos(wd_rad)
    df_hourly["Wy"] = df_hourly["wv (m/s)"] * np.sin(wd_rad)
    logs.append(("2.5", "Biến góc hướng gió wd (deg) tuần hoàn 0-360 độ",
                 "Tạo vector trực giao Wx = wv*cos(wd), Wy = wv*sin(wd)",
                 2, f"{df_hourly.shape[0]} x {df_hourly.shape[1]}"))

    orig_cols = list(df.columns)
    corr_orig = df_hourly[orig_cols].corr()
    collinear = [f"{c1} vs {c2} (r={corr_orig.loc[c1, c2]:.4f})"
                 for i, c1 in enumerate(orig_cols) for c2 in orig_cols[i + 1:]
                 if abs(corr_orig.loc[c1, c2]) > 0.98]
    logs.append(("2.6", "Đa cộng tuyến |r| > 0.98: " + "; ".join(collinear),
                 "Định nghĩa 7 biến đại diện khai phá: " + ", ".join(SELECTED_FEATURES),
                 len(collinear), f"{df_hourly.shape[0]} x {df_hourly.shape[1]} (7 chọn khai phá)"))

    assert int(df_hourly.isna().sum().sum()) == 0, "Còn giá trị NaN trong bảng sạch!"
    assert float(df_hourly["wv (m/s)"].min()) >= 0.0, "Còn giá trị âm ở wv (m/s)!"
    assert float(df_hourly["max. wv (m/s)"].min()) >= 0.0, "Còn giá trị âm ở max. wv (m/s)!"
    assert df_hourly.index.is_monotonic_increasing and df_hourly.index.is_unique

    log_df = pd.DataFrame(logs, columns=["step", "issue", "decision", "affected_count", "shape_after"])
    return df_10min, df_hourly, corr_orig, log_df


def summarize_resolutions(df_10min: pd.DataFrame, df_hourly: pd.DataFrame) -> pd.DataFrame:
    """So sánh thống kê 3 mức phân giải: 10 phút, 1 giờ (1h), và 1 ngày (1D)."""
    res_map = {"10min": df_10min[MAIN_VARS], "1h": df_hourly[MAIN_VARS],
               "1D": df_hourly[MAIN_VARS].resample("1D").mean()}
    rows = []
    for res_name, data in res_map.items():
        for var in MAIN_VARS:
            s = data[var].dropna()
            q = np.percentile(s, [25, 50, 75, 95, 99])
            rows.append({
                "resolution": res_name, "variable": var, "count": int(s.size),
                "mean": round(float(s.mean()), 4), "median": round(float(s.median()), 4),
                "trimmed_mean_5pct": round(float(trim_mean(s, 0.05)), 4),
                "std": round(float(s.std()), 4), "p25": round(float(q[0]), 4),
                "p50": round(float(q[1]), 4), "p75": round(float(q[2]), 4),
                "p95": round(float(q[3]), 4), "p99": round(float(q[4]), 4),
            })
    return pd.DataFrame(rows)


def plot_eda_figure(df_hourly: pd.DataFrame, corr_orig: pd.DataFrame, out_path: Path) -> None:
    """Vẽ biểu đồ 3 khung (300 DPI): Heatmap 14 biến gốc, chu kỳ 24h và chu kỳ 12 tháng."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16.5, 8.8), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], wspace=0.28, hspace=0.35)

    # Khung 1: Bản đồ nhiệt tương quan 14 biến khí tượng gốc
    ax1 = fig.add_subplot(gs[:, 0])
    im = ax1.imshow(corr_orig.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    labels = [c.split(" (")[0] for c in corr_orig.columns]
    ax1.set_xticks(range(len(labels)))
    ax1.set_yticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.5)
    ax1.set_yticklabels(labels, fontsize=8.5)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr_orig.values[i, j]
            ax1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                     color="white" if abs(val) >= 0.65 else "#1a202c")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Hệ số tương quan Pearson (r)")
    ax1.set_title("Khung 1: Ma trận tương quan 14 biến khí tượng gốc", fontsize=11, fontweight="bold", pad=10)

    # Khung 2: Chu kỳ ngày 24 giờ (T và rh trung bình theo giờ 0-23h)
    ax2 = fig.add_subplot(gs[0, 1])
    hc = df_hourly.groupby(df_hourly.index.hour)[["T (degC)", "rh (%)"]].mean()
    l1 = ax2.plot(hc.index, hc["T (degC)"], color="#d95f02", marker="o", ms=4, lw=2, label="Nhiệt độ T (°C)")
    ax2.set(xlabel="Giờ trong ngày (0–23h)", ylabel="Nhiệt độ trung bình (°C)", ylim=(5.8, 14.5))
    ax2.yaxis.label.set_color("#d95f02")
    ax2.tick_params(axis="y", labelcolor="#d95f02")
    ax2.set_xticks(range(0, 24, 3))
    ax2.grid(True, linestyle="--", alpha=0.4)

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(hc.index, hc["rh (%)"], color="#1f78b4", marker="s", ms=4, lw=2, ls="--", label="Độ ẩm rh (%)")
    ax2_r.set(ylabel="Độ ẩm tương đối trung bình (%)", ylim=(61, 92))
    ax2_r.yaxis.label.set_color("#1f78b4")
    ax2_r.tick_params(axis="y", labelcolor="#1f78b4")
    ax2.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="upper center", ncol=2, frameon=True, fontsize=8.5)
    ax2.set_title("Khung 2: Chu kỳ ngày 24 giờ (Nhiệt độ & Độ ẩm)", fontsize=11, fontweight="bold", pad=8)

    # Khung 3: Chu kỳ mùa 365 ngày (T trung bình theo tháng 1-12 qua 8 năm)
    ax3 = fig.add_subplot(gs[1, 1])
    mc = df_hourly.groupby(df_hourly.index.month)["T (degC)"].agg(["mean", "std"])
    ax3.fill_between(mc.index, mc["mean"] - mc["std"], mc["mean"] + mc["std"],
                     color="#9ecae1", alpha=0.45, label="Trung bình ± 1 độ lệch chuẩn")
    ax3.plot(mc.index, mc["mean"], color="#08519c", marker="o", ms=5, lw=2.2, label="Nhiệt độ trung bình tháng")
    for m, val in zip(mc.index, mc["mean"]):
        ax3.annotate(f"{val:.1f}", (m, val), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=7.5, color="#08306b")
    ax3.set(xticks=range(1, 13), xticklabels=[f"T{m}" for m in range(1, 13)],
            xlabel="Tháng trong năm (2009–2016)", ylabel="Nhiệt độ T (°C)",
            ylim=(mc["mean"].min() - 10, mc["mean"].max() + 10))
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax3.set_title("Khung 3: Chu kỳ mùa 365 ngày (Nhiệt độ theo tháng 1–12)", fontsize=11, fontweight="bold", pad=8)

    fig.suptitle("Khám phá tương quan & tính chu kỳ dữ liệu khí tượng Jena Climate (2009–2016)",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.90, bottom=0.10)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(RAW_DATA_PATH)
    dt = pd.to_datetime(df_raw["Date Time"], format="%d.%m.%Y %H:%M:%S")

    audit_df, dup_count, gap_count = audit_raw_data(df_raw, dt)
    audit_df.to_csv(TABLES_DIR / "01_data_audit.csv", index=False)

    df_10min, df_hourly, corr_orig, log_df = clean_and_log(df_raw, dt, dup_count, gap_count)
    log_df.to_csv(TABLES_DIR / "02_preprocessing_log.csv", index=False)
    df_hourly.to_parquet(PROCESSED_DATA_PATH)

    summarize_resolutions(df_10min, df_hourly).to_csv(TABLES_DIR / "03_summary_stats.csv", index=False)
    plot_eda_figure(df_hourly, corr_orig, FIGURES_DIR / "01_seasonality_and_corr.png")
    print(f"[OK] Hoàn tất Script 01: {df_hourly.shape[0]} dòng sạch -> {PROCESSED_DATA_PATH.name}")


if __name__ == "__main__":
    main()
