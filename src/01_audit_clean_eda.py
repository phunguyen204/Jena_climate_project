"""
Bước 1 & 2: Kiểm toán, làm sạch dữ liệu cảm biến, so sánh tần suất lấy mẫu & EDA.

Input:
    - data/raw/jena_climate_2009_2016.csv

Outputs:
    - data/processed/jena_hourly_clean.parquet
    - outputs/tables/01_data_audit.csv
    - outputs/tables/02_preprocessing_log.csv
    - outputs/tables/03_summary_stats.csv
    - outputs/figures/01_seasonality_and_corr.png
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "jena_climate_2009_2016.csv"
PROCESSED_DATA_PATH = ROOT_DIR / "data" / "processed" / "jena_hourly_clean.parquet"
TABLES_DIR = ROOT_DIR / "outputs" / "tables"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    # TODO: Bước 1 - Kiểm toán dữ liệu gốc & xử lý 5 nhóm lỗi cảm biến
    # TODO: Bước 2 - So sánh 3 mức phân giải (10 phút, 1 giờ, 1 ngày) & trực quan hóa EDA
    raise NotImplementedError("Triển khai quy trình kiểm toán, làm sạch và EDA tại đây.")


if __name__ == "__main__":
    main()
