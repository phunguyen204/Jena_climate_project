r"""
Kiểm thử độc lập cho phần công việc của Phú (CV-01 -> CV-04: Script 01).
Chạy trực tiếp: .\.venv\Scripts\python.exe tests\test_phu_script01.py
Hoặc chạy bằng pytest: .\.venv\Scripts\python.exe -m pytest tests\test_phu_script01.py -v
"""

from pathlib import Path
import struct
import sys
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_01 = ROOT_DIR / "src" / "01_audit_clean_eda.py"
PARQUET_PATH = ROOT_DIR / "data" / "processed" / "jena_hourly_clean.parquet"
AUDIT_CSV = ROOT_DIR / "outputs" / "tables" / "01_data_audit.csv"
LOG_CSV = ROOT_DIR / "outputs" / "tables" / "02_preprocessing_log.csv"
SUMMARY_CSV = ROOT_DIR / "outputs" / "tables" / "03_summary_stats.csv"
FIG_EDA = ROOT_DIR / "outputs" / "figures" / "01_seasonality_and_corr.png"

SELECTED_FEATURES = ["p (mbar)", "T (degC)", "rh (%)", "VPdef (mbar)", "wv (m/s)", "Wx", "Wy"]
MAIN_VARS = ["T (degC)", "p (mbar)", "rh (%)", "wv (m/s)"]


def test_cv01_guardrails_and_gitignore() -> None:
    """CV-01 & Guardrails: kiểm tra giới hạn <= 220 dòng, cấm class/DL và .gitignore."""
    assert SCRIPT_01.exists(), "Thiếu src/01_audit_clean_eda.py"
    code = SCRIPT_01.read_text(encoding="utf-8")
    lines = code.splitlines()
    assert len(lines) <= 220, f"Script 01 dài {len(lines)} dòng (vượt mức 220 dòng)!"
    assert "\nclass " not in code and not code.startswith("class "), "Không được tạo class trong Script 01!"
    for banned in ("argparse", "tensorflow", "torch", "keras"):
        assert banned not in code.lower(), f"Phát hiện từ khóa cấm: {banned}"

    gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".venv/", "data/raw/*", "data/processed/*"):
        assert pattern in gitignore, f".gitignore thiếu quy tắc chặn: {pattern}"


def test_outputs_exist_and_nonempty() -> None:
    """Kiểm tra đủ 5 tệp đầu ra của Phú đều tồn tại và dung lượng > 0 byte."""
    for path in (PARQUET_PATH, AUDIT_CSV, LOG_CSV, SUMMARY_CSV, FIG_EDA):
        assert path.exists(), f"Thiếu tệp đầu ra: {path}"
        assert path.stat().st_size > 0, f"Tệp rỗng (0 byte): {path}"


def test_cv02_data_audit_csv() -> None:
    """CV-02: Kiểm tra bảng 01_data_audit.csv đủ 15 cột gốc, 420.551 dòng và đúng lỗi cảm biến."""
    df = pd.read_csv(AUDIT_CSV)
    assert len(df) == 15, f"Cần đủ 15 dòng (Date Time + 14 biến), nhận {len(df)}"
    assert not np.isinf(df.select_dtypes("number").to_numpy()).any(), "01_data_audit.csv chứa inf!"
    assert (df["count"] == 420551).all(), "Chưa kiểm toán đủ toàn bộ 420.551 dòng gốc!"

    by_col = df.set_index("column")
    assert int(by_col.loc["Date Time", "duplicate_timestamps"]) == 327
    assert int(by_col.loc["Date Time", "time_gaps_gt_10min"]) == 5
    assert int(by_col.loc["wv (m/s)", "neg_sensor_errors"]) == 18
    assert int(by_col.loc["max. wv (m/s)", "neg_sensor_errors"]) == 20
    assert float(by_col.loc["wv (m/s)", "min"]) == -9999.0


def test_cv03_preprocessing_log_and_parquet() -> None:
    """CV-03: Kiểm tra nhật ký 6 bước 2.1->2.6 và chất lượng tập sạch jena_hourly_clean.parquet."""
    log_df = pd.read_csv(LOG_CSV)
    steps = set(log_df["step"].astype(str))
    for req_step in ("2.1", "2.2", "2.3", "2.4", "2.5", "2.6"):
        assert req_step in steps, f"Thiếu bước {req_step} trong 02_preprocessing_log.csv"
    assert not np.isinf(log_df.select_dtypes("number").to_numpy()).any(), "02_preprocessing_log.csv chứa inf!"

    df = pd.read_parquet(PARQUET_PATH)
    assert isinstance(df.index, pd.DatetimeIndex), "Index phải là DatetimeIndex!"
    assert df.index.is_monotonic_increasing and df.index.is_unique, "Index chưa tăng dần nghiêm ngặt hoặc còn trùng!"
    assert (df.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all(), "Khoảng cách thời gian chưa đều 1h!"
    assert 70120 <= len(df) <= 70135, f"Số dòng 1h bất thường: {len(df)}"
    assert (df.index < "2013-01-01").sum() > 35000, "Thiếu dữ liệu giai đoạn Train 2009-2012!"
    assert (df.index >= "2013-01-01").sum() > 35000, "Thiếu dữ liệu giai đoạn Test 2013-2016!"

    assert int(df.isna().sum().sum()) == 0, "Dữ liệu sạch vẫn còn NaN!"
    assert not np.isinf(df.select_dtypes("number").to_numpy()).any(), "Dữ liệu sạch chứa inf!"
    assert (df["wv (m/s)"] >= 0).all() and (df["max. wv (m/s)"] >= 0).all(), "Còn tốc độ gió âm!"

    for col in SELECTED_FEATURES + ["max. wv (m/s)"]:
        assert col in df.columns, f"Thiếu cột bắt buộc trong parquet: {col}"

    wind_mag = np.hypot(df["Wx"], df["Wy"])
    assert np.allclose(wind_mag, df["wv (m/s)"], atol=1e-6), "Công thức vector gió (Wx, Wy) không khớp wv!"


def test_cv04_summary_stats_and_eda_figure() -> None:
    """CV-04: Kiểm tra bảng 03_summary_stats.csv (3 mức phân giải) và biểu đồ PNG 300 DPI."""
    df = pd.read_csv(SUMMARY_CSV)
    req_cols = ["resolution", "variable", "count", "mean", "median", "trimmed_mean_5pct",
                "std", "p25", "p50", "p75", "p95", "p99"]
    for col in req_cols:
        assert col in df.columns, f"Thiếu cột {col} trong 03_summary_stats.csv"

    assert len(df) == 12, f"Cần 12 dòng (3 phân giải x 4 biến), nhận {len(df)}"
    assert set(df["resolution"]) == {"10min", "1h", "1D"}
    assert set(df["variable"]) == set(MAIN_VARS)
    assert not df.isna().any().any(), "03_summary_stats.csv chứa NaN!"
    assert not np.isinf(df.select_dtypes("number").to_numpy()).any(), "03_summary_stats.csv chứa inf!"
    assert (df["std"] > 0).all()
    assert ((df["p25"] <= df["p50"]) & (df["p50"] <= df["p75"])
            & (df["p75"] <= df["p95"]) & (df["p95"] <= df["p99"])).all(), "Thứ tự phân vị không hợp lệ!"

    counts = df[df["variable"] == "T (degC)"].set_index("resolution")["count"]
    assert counts["10min"] > counts["1h"] > counts["1D"], "Thứ tự số mẫu theo phân giải không hợp lý!"

    # Kiểm tra chữ ký PNG và kích thước ảnh (300 DPI -> chiều rộng >= 3000 px)
    raw = FIG_EDA.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", "01_seasonality_and_corr.png không phải định dạng PNG hợp lệ!"
    width, height = struct.unpack(">II", raw[16:24])
    assert width >= 3000 and height >= 1500, f"Kích thước ảnh quá nhỏ cho 300 DPI: {width}x{height}px"


def main() -> int:
    tests = [
        test_cv01_guardrails_and_gitignore,
        test_outputs_exist_and_nonempty,
        test_cv02_data_audit_csv,
        test_cv03_preprocessing_log_and_parquet,
        test_cv04_summary_stats_and_eda_figure,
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
        print(f"KẾT QUẢ: PASS {len(tests)}/{len(tests)} hạng mục (Phần việc của Phú ĐẠT 100%).")
        return 0
    print(f"KẾT QUẢ: FAIL {failed}/{len(tests)} hạng mục.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
