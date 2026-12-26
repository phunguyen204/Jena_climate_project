r"""
Kiểm thử độc lập cho Phần 1 của Tân (CV-05 -> CV-08: Script 02).
Chạy bằng .venv: .\.venv\Scripts\python.exe -m unittest tests/test_tan_script02_p1.py -v
"""

import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_02 = ROOT_DIR / "src" / "02_mining_and_verify.py"
MINING_CSV = ROOT_DIR / "outputs" / "tables" / "04_before_after_mining.csv"
FIG_KMEANS = ROOT_DIR / "outputs" / "figures" / "02_kmeans_before_after.png"
FIG_ANOM = ROOT_DIR / "outputs" / "figures" / "03_weather_anomalies.png"


def _load_script02():
    """Nạp mô-đun src/02_mining_and_verify.py để kiểm thử trực tiếp các hàm Phần 1.
    - Input: Không nhận tham số; đọc tệp từ đường dẫn SCRIPT_02.
    - Output: module (đối tượng mô-đun Python chứa các hàm CV-05 -> CV-08)."""
    spec = importlib.util.spec_from_file_location("script02", SCRIPT_02)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_synthetic_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tạo dữ liệu giả lập nhỏ gọn (thô có lỗi -9999.0 và sạch 1h quanh mốc 2013-01-01).
    - Input: Không nhận tham số; cố định seed=42 để tái lập 100%.
    - Output: Tuple (df_raw shape (120, 15), df_clean shape (480, 7) có DatetimeIndex 1h)."""
    rng = np.random.default_rng(42)
    n_raw = 120
    df_raw = pd.DataFrame({
        "Date Time": pd.date_range("2009-01-01", periods=n_raw, freq="10min").strftime("%d.%m.%Y %H:%M:%S"),
        "p (mbar)": rng.normal(990.0, 6.0, n_raw),
        "T (degC)": rng.normal(10.0, 7.0, n_raw),
        "Tpot (K)": rng.normal(283.0, 7.0, n_raw),
        "Tdew (degC)": rng.normal(5.0, 5.0, n_raw),
        "rh (%)": rng.uniform(45.0, 95.0, n_raw),
        "VPmax (mbar)": rng.uniform(5.0, 22.0, n_raw),
        "VPact (mbar)": rng.uniform(3.0, 15.0, n_raw),
        "VPdef (mbar)": rng.uniform(0.5, 9.0, n_raw),
        "sh (g/kg)": rng.uniform(2.0, 9.0, n_raw),
        "H2OC (mmol/mol)": rng.uniform(3.0, 14.0, n_raw),
        "rho (g/m**3)": rng.normal(1225.0, 35.0, n_raw),
        "wv (m/s)": rng.uniform(0.5, 6.0, n_raw),
        "max. wv (m/s)": rng.uniform(1.0, 9.0, n_raw),
        "wd (deg)": rng.uniform(0.0, 360.0, n_raw),
    })
    df_raw.loc[115:, ["wv (m/s)", "max. wv (m/s)"]] = -9999.0

    idx = pd.date_range("2012-12-22 00:00:00", periods=480, freq="1h")
    hrs = np.arange(len(idx), dtype=float)
    wv = 2.5 + 0.8 * np.cos(2.0 * np.pi * hrs / 24.0)
    df_clean = pd.DataFrame({
        "p (mbar)": 992.0 + 3.0 * np.cos(2.0 * np.pi * hrs / 72.0) + rng.normal(0.0, 0.4, len(idx)),
        "T (degC)": 6.0 + 4.5 * np.sin(2.0 * np.pi * hrs / 24.0) + rng.normal(0.0, 0.6, len(idx)),
        "rh (%)": 78.0 - 8.0 * np.sin(2.0 * np.pi * hrs / 24.0),
        "VPdef (mbar)": 2.5 + 0.8 * np.sin(2.0 * np.pi * hrs / 24.0),
        "wv (m/s)": wv,
        "Wx": wv * np.cos(hrs * 0.2),
        "Wy": wv * np.sin(hrs * 0.2),
    }, index=idx)
    df_clean.loc["2012-12-25 12:00:00", "T (degC)"] = -35.0
    return df_raw, df_clean


def _check_png_300dpi(path: Path) -> tuple[int, int]:
    """Đọc header tệp PNG để kiểm tra chữ ký ảnh hợp lệ và kích thước pixel 300 DPI.
    - Input: path (đường dẫn tệp PNG trên đĩa).
    - Output: Tuple (width, height) tính theo pixel."""
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"{path.name} không đúng định dạng PNG!"
    return struct.unpack(">II", raw[16:24])


class TestTanScript02Part1(unittest.TestCase):
    """Bộ kiểm thử đơn vị cho Phần 1 Script 02 của Tân (CV-05 -> CV-08).
    - Dữ liệu bên trong: Bảng thô giả lập 120 dòng (5 lỗi -9999.0) và bảng sạch 480 giờ quanh mốc 2013.
    - Bản chất bài toán: Kiểm chứng K-Means đối chứng K=4, Seasonal Z-score, đặc trưng trễ và dự báo chống rò rỉ."""

    @classmethod
    def setUpClass(cls) -> None:
        """Khởi tạo mô-đun Script 02 và bộ dữ liệu giả lập dùng chung cho các bài kiểm thử.
        - Input: cls (lớp kiểm thử TestTanScript02Part1).
        - Output: Không trả về giá trị; gán cls.mod, cls.df_raw (120, 15) và cls.df_clean (480, 7)."""
        cls.mod = _load_script02()
        cls.df_raw, cls.df_clean = _make_synthetic_data()

    def test_cv05_kmeans_contrast(self) -> None:
        """CV-05: Kiểm tra K-Means (K=4) tách cụm lỗi -9999.0 ở bản thô và chuẩn hóa đúng ở bản sạch.
        - Input: self.df_raw shape (120, 15) và self.df_clean shape (480, 7).
        - Output: Xác nhận bảng đối chứng 8 dòng, bảo toàn 5 dòng lỗi -9999.0 và sinh ảnh PNG 300 DPI."""
        with tempfile.TemporaryDirectory() as tmp:
            csv_out = Path(tmp) / "04_test.csv"
            fig_out = Path(tmp) / "02_test.png"
            comp_df, clean_labels = self.mod.run_kmeans_contrast(self.df_raw, self.df_clean, csv_out, fig_out)

            self.assertEqual(len(comp_df), 8)
            self.assertEqual(clean_labels.shape, (len(self.df_clean),))
            raw_part = comp_df[comp_df["dataset"] == "raw"]
            clean_part = comp_df[comp_df["dataset"] == "clean"]
            self.assertEqual(int(raw_part["count"].sum()), 120)
            self.assertEqual(int(raw_part["err_rows"].sum()), 5)
            self.assertTrue((raw_part["p (mbar)"] > 900.0).all())
            self.assertLess(float(raw_part["wv (m/s)"].min()), -9000.0)
            self.assertEqual(int(clean_part["err_rows"].sum()), 0)
            w, h = _check_png_300dpi(fig_out)
            self.assertTrue(w >= 3000 and h >= 1500)

    def test_cv06_seasonal_anomalies(self) -> None:
        """CV-06: Kiểm tra Seasonal Z-score (|Z| > 3.0) phát hiện đúng điểm rét đậm giả lập mùa Đông.
        - Input: self.df_clean shape (480, 7) chứa điểm cực đoan T = -35.0°C ngày 2012-12-25.
        - Output: Xác nhận cờ bất thường bật True tại đúng mốc cực đoan và sinh ảnh PNG 300 DPI."""
        with tempfile.TemporaryDirectory() as tmp:
            fig_out = Path(tmp) / "03_test.png"
            flags = self.mod.detect_seasonal_anomalies(self.df_clean, fig_out)
            self.assertEqual(flags.loc["2012-12-25 12:00:00", "season"], "Đông")
            self.assertTrue(bool(flags.loc["2012-12-25 12:00:00", "T (degC)"]))
            w, h = _check_png_300dpi(fig_out)
            self.assertTrue(w >= 3000 and h >= 1500)

    def test_cv07_build_forecast_features(self) -> None:
        """CV-07: Kiểm tra hàm build_forecast_features tạo đủ 16 đặc trưng + target_T24h không còn NaN.
        - Input: self.df_clean shape (480, 7) đều 1 giờ.
        - Output: Xác nhận shape (408, 17), target_T24h khớp T(t+24h) và sin^2 + cos^2 == 1."""
        feat = self.mod.build_forecast_features(self.df_clean)
        self.assertEqual(feat.shape, (480 - 72, 17))
        self.assertEqual(int(feat.isna().sum().sum()), 0)
        ts = pd.Timestamp("2012-12-26 06:00:00")
        self.assertAlmostEqual(feat.loc[ts, "target_T24h"], self.df_clean.loc[ts + pd.Timedelta(hours=24), "T (degC)"])
        self.assertTrue(np.allclose(feat["hour_sin"] ** 2 + feat["hour_cos"] ** 2, 1.0))

    def test_cv08_forecast_24h_anti_leakage(self) -> None:
        """CV-08: Kiểm tra chia cứng mốc 2013-01-01 (loại 24 dòng biên cuối 2012) và 3 mô hình dự báo.
        - Input: self.df_clean shape (480, 7) trải từ 2012-12-22 đến 2013-01-10.
        - Output: Xác nhận train_rows loại đúng 24 giờ ngày 2012-12-31, MAE > 0, RMSE >= MAE, R2 <= 1."""
        metrics_df, preds_df = self.mod.run_forecast_24h(self.df_clean)
        self.assertEqual(list(metrics_df["model"]), ["Persistence", "Ridge", "HistGradientBoosting"])
        # 2012-12-22 -> 2012-12-31 gồm 240 giờ: bỏ 48h lag đầu và 24h cuối năm 2012 -> còn đúng 168 dòng Train
        self.assertEqual(int(metrics_df["train_rows"].iloc[0]), 168)
        self.assertTrue((preds_df.index >= pd.Timestamp("2013-01-01 00:00:00")).all())
        self.assertTrue((metrics_df["mae"] > 0).all())
        self.assertTrue((metrics_df["rmse"] >= metrics_df["mae"]).all())
        self.assertTrue((metrics_df["r2"] <= 1.0).all())

    def test_guardrails_and_real_outputs(self) -> None:
        """Guardrails: Kiểm tra Script 02 sạch đẹp (không class, không nhồi lệnh ';', <= 220 dòng) và file thật.
        - Input: Mã nguồn src/02_mining_and_verify.py và các tệp thực tế trong outputs/ (nếu đã chạy).
        - Output: Xác nhận code ngắn gọn chuẩn PEP 8 và các tệp CSV/PNG đầu ra hợp lệ."""
        code = SCRIPT_02.read_text(encoding="utf-8")
        lines = code.splitlines()
        self.assertLessEqual(len(lines), 220)
        self.assertNotIn("\nclass ", code)
        self.assertFalse(any(";" in ln and not ln.lstrip().startswith("#") for ln in lines if "import" in ln or "=" in ln))
        if MINING_CSV.exists() and FIG_KMEANS.exists() and FIG_ANOM.exists():
            df = pd.read_csv(MINING_CSV)
            self.assertEqual(len(df), 8)
            self.assertTrue(_check_png_300dpi(FIG_KMEANS)[0] >= 3000)
            self.assertTrue(_check_png_300dpi(FIG_ANOM)[0] >= 3000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
