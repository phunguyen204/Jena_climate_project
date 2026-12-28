r"""
Kiểm thử độc lập cho Phần 2 của Thái (CV-09 -> CV-11: Kiểm định thống kê, Độ ổn định 2 giai đoạn & End-to-End).
Chạy trực tiếp: .\.venv\Scripts\python.exe tests\test_thai_script02_p2.py
Hoặc chạy bằng pytest: .\.venv\Scripts\python.exe -m pytest tests\test_thai_script02_p2.py -v
"""

import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_01 = ROOT_DIR / "src" / "01_audit_clean_eda.py"
SCRIPT_02 = ROOT_DIR / "src" / "02_mining_and_verify.py"
PARQUET_PATH = ROOT_DIR / "data" / "processed" / "jena_hourly_clean.parquet"
VERIFY_CSV = ROOT_DIR / "outputs" / "tables" / "05_forecast_and_verify.csv"
FIG_FORECAST = ROOT_DIR / "outputs" / "figures" / "04_temporal_forecast.png"

ALL_TABLES = [
    ROOT_DIR / "outputs" / "tables" / "01_data_audit.csv",
    ROOT_DIR / "outputs" / "tables" / "02_preprocessing_log.csv",
    ROOT_DIR / "outputs" / "tables" / "03_summary_stats.csv",
    ROOT_DIR / "outputs" / "tables" / "04_before_after_mining.csv",
    VERIFY_CSV,
]
ALL_FIGURES = [
    ROOT_DIR / "outputs" / "figures" / "01_seasonality_and_corr.png",
    ROOT_DIR / "outputs" / "figures" / "02_kmeans_before_after.png",
    ROOT_DIR / "outputs" / "figures" / "03_weather_anomalies.png",
    FIG_FORECAST,
]
VERIFY_COLS = [
    "section", "item", "mae", "rmse", "r2", "stat", "p_value",
    "alpha_bonf", "pass_bonferroni", "pct_2009_2012", "pct_2013_2016", "abs_diff_pct",
]


def _load_script02():
    """Nạp động mô-đun src/02_mining_and_verify.py để kiểm thử đơn vị Phần 2."""
    spec = importlib.util.spec_from_file_location("script02_p2", SCRIPT_02)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_png_300dpi(path: Path) -> tuple[int, int]:
    """Xác minh chữ ký nhị phân PNG và kích thước pixel đạt chuẩn 300 DPI."""
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} không phải định dạng PNG hợp lệ!"
    width, height = struct.unpack(">II", raw[16:24])
    assert width >= 3000 and height >= 1500, f"Kích thước {path.name} quá nhỏ cho 300 DPI: {width}x{height}px"
    return width, height


def test_guardrails_and_total_line_budget() -> None:
    """Guardrails: Script 02 <= 220 dòng, tổng 2 script < 450 dòng, không class/DL/nhồi lệnh."""
    assert SCRIPT_01.exists() and SCRIPT_02.exists(), "Thiếu tệp mã nguồn trong src/!"
    code1 = SCRIPT_01.read_text(encoding="utf-8")
    code2 = SCRIPT_02.read_text(encoding="utf-8")
    n1, n2 = len(code1.splitlines()), len(code2.splitlines())
    assert n1 <= 220, f"Script 01 dài {n1} dòng (> 220)!"
    assert n2 <= 220, f"Script 02 dài {n2} dòng (> 220)!"
    assert (n1 + n2) < 450, f"Tổng mã nguồn {n1 + n2} dòng (vượt trần 450 dòng)!"
    assert "\nclass " not in code2 and not code2.startswith("class "), "Cấm tạo class trong Script 02!"
    for banned in ("argparse", "tensorflow", "torch", "keras"):
        assert banned not in code2.lower(), f"Phát hiện từ khóa cấm trong Script 02: {banned}"
    assert not any(";" in ln and not ln.lstrip().startswith("#") for ln in code2.splitlines() if "import" in ln or "=" in ln)


def test_cv09_statistical_tests_synthetic() -> None:
    """CV-09 (Unit): Kiểm chứng Kruskal-Wallis (m=4) và Mann-Whitney U (m=24) + Bonferroni trên dữ liệu giả lập."""
    mod = _load_script02()
    rng = np.random.default_rng(42)
    n_per = 120
    labels = np.repeat([0, 1, 2, 3], n_per)
    # Tạo 4 cụm: T, rh, wv tách biệt rõ; riêng p (mbar) cho Cụm 0 và Cụm 3 cùng phân phối để kiểm tra Bonferroni chặn dương tính giả
    p_shared = rng.normal(990.0, 1.5, n_per)
    df_syn = pd.DataFrame({
        "T (degC)": np.concatenate([rng.normal(m, 0.8, n_per) for m in (-2.0, 8.0, 18.0, 28.0)]),
        "p (mbar)": np.concatenate([p_shared, rng.normal(978.0, 1.5, n_per), rng.normal(1005.0, 1.5, n_per), p_shared.copy()]),
        "rh (%)": np.concatenate([rng.normal(m, 2.0, n_per) for m in (90.0, 75.0, 60.0, 45.0)]),
        "wv (m/s)": np.concatenate([rng.normal(m, 0.3, n_per) for m in (1.0, 2.5, 4.5, 7.0)]),
    })
    stats_df = mod.run_statistical_tests(df_syn, labels)
    assert len(stats_df) == 28, f"Cần 28 dòng kiểm định (4 KW + 24 MWU), nhận {len(stats_df)}"
    kw = stats_df[stats_df["section"] == "kruskal_wallis"]
    mwu = stats_df[stats_df["section"] == "mann_whitney_u"]
    assert len(kw) == 4 and len(mwu) == 24
    assert np.allclose(kw["alpha_bonf"], 0.0125)
    assert np.allclose(mwu["alpha_bonf"], round(0.05 / 24, 6))
    assert ((stats_df["p_value"] >= 0.0) & (stats_df["p_value"] <= 1.0)).all()
    assert kw["pass_bonferroni"].all(), "4 biến tách cụm phải đạt Kruskal-Wallis!"
    same_pair = mwu.loc[mwu["item"] == "p (mbar)|C0_vs_C3"].iloc[0]
    assert not bool(same_pair["pass_bonferroni"]) and float(same_pair["p_value"]) > 0.5


def test_cv10_temporal_stability_and_plot_synthetic() -> None:
    """CV-10 (Unit): Kiểm chứng ổn định cụm 2 giai đoạn chống rò rỉ mốc 2013 và vẽ biểu đồ PNG 300 DPI."""
    mod = _load_script02()
    rng = np.random.default_rng(123)
    idx = pd.date_range("2012-12-18 00:00:00", periods=672, freq="1h")
    hrs = np.arange(len(idx), dtype=float)
    wv = 2.6 + 1.1 * np.cos(2.0 * np.pi * hrs / 24.0)
    df_syn = pd.DataFrame({
        "p (mbar)": 991.0 + 4.0 * np.cos(2.0 * np.pi * hrs / 48.0) + rng.normal(0.0, 0.3, len(idx)),
        "T (degC)": 8.0 + 6.0 * np.sin(2.0 * np.pi * hrs / 24.0) + rng.normal(0.0, 0.4, len(idx)),
        "rh (%)": 76.0 - 10.0 * np.sin(2.0 * np.pi * hrs / 24.0),
        "VPdef (mbar)": 3.0 + 1.0 * np.sin(2.0 * np.pi * hrs / 24.0),
        "wv (m/s)": wv,
        "Wx": wv * np.cos(2.0 * np.pi * hrs / 36.0),
        "Wy": wv * np.sin(2.0 * np.pi * hrs / 36.0),
    }, index=idx)

    stab_df = mod.run_temporal_stability(df_syn)
    assert len(stab_df) == 4 and list(stab_df["item"]) == [f"Cluster_{i}" for i in range(4)]
    assert abs(float(stab_df["pct_2009_2012"].sum()) - 100.0) <= 0.1
    assert abs(float(stab_df["pct_2013_2016"].sum()) - 100.0) <= 0.1
    assert (stab_df["abs_diff_pct"] < 10.0).all(), "Chuỗi tuần hoàn dừng phải có phân bố cụm ổn định giữa 2 giai đoạn!"

    metrics_df, preds_df = mod.run_forecast_24h(df_syn)
    with tempfile.TemporaryDirectory() as tmp:
        fig_out = Path(tmp) / "04_test.png"
        mod.plot_temporal_forecast(preds_df, metrics_df, stab_df, fig_out)
        _check_png_300dpi(fig_out)


def test_cv09_cv10_real_verify_csv() -> None:
    """CV-09 & CV-10 (Real Data): Kiểm tra bảng 05_forecast_and_verify.csv đủ 35 dòng và hợp lệ toán học."""
    assert VERIFY_CSV.exists() and VERIFY_CSV.stat().st_size > 0, "Thiếu 05_forecast_and_verify.csv!"
    df = pd.read_csv(VERIFY_CSV)
    assert list(df.columns) == VERIFY_COLS, f"Sai lược đồ cột: {list(df.columns)}"
    assert len(df) == 35, f"Cần đúng 35 dòng (3 forecast + 4 KW + 24 MWU + 4 stability), nhận {len(df)}"
    assert not np.isinf(df.select_dtypes("number").to_numpy()).any(), "Bảng 05 chứa giá trị inf!"

    fc = df[df["section"] == "forecast"].set_index("item")
    assert list(fc.index) == ["Persistence", "Ridge", "HistGradientBoosting"]
    assert fc.loc["Ridge", "mae"] < fc.loc["Persistence", "mae"]
    assert fc.loc["HistGradientBoosting", "rmse"] < fc.loc["Persistence", "rmse"]

    kw = df[df["section"] == "kruskal_wallis"]
    mwu = df[df["section"] == "mann_whitney_u"]
    assert len(kw) == 4 and len(mwu) == 24
    assert ((df.loc[df["p_value"].notna(), "p_value"] >= 0.0) & (df.loc[df["p_value"].notna(), "p_value"] <= 1.0)).all()
    assert kw["pass_bonferroni"].astype(bool).all()

    stab = df[df["section"] == "cluster_stability"]
    assert len(stab) == 4
    assert abs(float(stab["pct_2009_2012"].sum()) - 100.0) <= 0.1
    assert abs(float(stab["pct_2013_2016"].sum()) - 100.0) <= 0.1
    assert np.allclose(stab["abs_diff_pct"], (stab["pct_2009_2012"] - stab["pct_2013_2016"]).abs().round(2), atol=0.02)


def test_cv11_end_to_end_outputs_and_figures() -> None:
    """CV-11 (End-to-End): Xác minh toàn bộ 1 Parquet, 5 bảng CSV và 4 biểu đồ PNG 300 DPI đều đạt chuẩn."""
    assert PARQUET_PATH.exists() and PARQUET_PATH.stat().st_size > 0, "Thiếu jena_hourly_clean.parquet!"
    for csv_path in ALL_TABLES:
        assert csv_path.exists() and csv_path.stat().st_size > 0, f"Thiếu hoặc rỗng bảng CSV: {csv_path.name}"
    for fig_path in ALL_FIGURES:
        assert fig_path.exists() and fig_path.stat().st_size > 0, f"Thiếu hoặc rỗng hình PNG: {fig_path.name}"
        _check_png_300dpi(fig_path)


def main() -> int:
    tests = [
        test_guardrails_and_total_line_budget,
        test_cv09_statistical_tests_synthetic,
        test_cv10_temporal_stability_and_plot_synthetic,
        test_cv09_cv10_real_verify_csv,
        test_cv11_end_to_end_outputs_and_figures,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}")
    print("-" * 60)
    if failed == 0:
        print(f"KẾT QUẢ: PASS {len(tests)}/{len(tests)} hạng mục (Phần việc của Thái & End-to-End ĐẠT 100%).")
        return 0
    print(f"KẾT QUẢ: FAIL {failed}/{len(tests)} hạng mục.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
