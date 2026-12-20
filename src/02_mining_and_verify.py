"""
Bước 3 & 4: Phân cụm K-Means đối chứng (trước vs sau làm sạch), phát hiện bất thường,
dự báo chuỗi thời gian (2009-2012 -> 2013-2016) & kiểm định thống kê.

Input:
    - data/raw/jena_climate_2009_2016.csv
    - data/processed/jena_hourly_clean.parquet

Outputs:
    - outputs/tables/04_before_after_mining.csv
    - outputs/tables/05_forecast_and_verify.csv
    - outputs/figures/02_kmeans_before_after.png
    - outputs/figures/03_weather_anomalies.png
    - outputs/figures/04_temporal_forecast.png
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

    # TODO: Bước 3 - Phân cụm K-Means đối chứng trước vs sau làm sạch & phát hiện bất thường theo mùa
    # TODO: Bước 4 - Dự báo T (degC) train 2009-2012, test 2013-2016 & kiểm định Kruskal-Wallis / Mann-Whitney U + Bonferroni
    raise NotImplementedError("Triển khai quy trình khai phá, dự báo và kiểm định tại đây.")


if __name__ == "__main__":
    main()
