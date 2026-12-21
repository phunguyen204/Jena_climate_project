# 🌦️ Jena Climate Data Mining Pipeline (2009–2016)

> **Đồ án Giữa kì — Môn Khai thác Dữ liệu (Data Mining)**\
> **Đề tài:** Quy trình khai thác dữ liệu chuỗi thời gian thời tiết Jena Climate (2009–2016): Làm sạch dữ liệu cảm biến, phân tích chu kỳ, phân nhóm trạng thái thời tiết, dự báo và kiểm chứng theo thời gian.

---

## 1. Giới thiệu & Mục tiêu dự án

Dự án triển khai trọn vẹn **đường ống Khai thác dữ liệu 4 bước** trên toàn bộ 8 năm dữ liệu chuỗi thời gian đa biến **Jena Climate** (420.551 bản ghi đo mỗi 10 phút từ 2009 đến 2016), tập trung vào sự minh bạch của tiền xử lý và bài toán dự báo đặc trưng của chuỗi thời gian (không dùng mô hình Học sâu phức tạp):

1. **Kiểm toán & Làm sạch dữ liệu cảm biến:** Phát hiện và xử lý có giải trình 5 nhóm lỗi thực tế trên toàn bộ dữ liệu gốc (giá trị rác `-9999.0 m/s`, mốc thời gian trùng/đứt quãng, đa cộng tuyến $|r| > 0.98$, chênh lệch thang đo và biến tuần hoàn hướng gió $0^\circ\text{–}360^\circ$).
2. **Thử nghiệm tần suất lấy mẫu & Khám phá đa chu kỳ (EDA):** So sánh 3 mức phân giải (`10 phút` vs `1 giờ` vs `1 ngày`) và trực quan hóa chu kỳ ngày (24h) cùng chu kỳ mùa (365 ngày).
3. **Khai phá mẫu đối chứng & Dự báo chuỗi thời gian:**
   * Phân cụm chế độ thời tiết **K-Means ($K=4$)** đối chứng trực tiếp **trước vs sau khi làm sạch & chuẩn hóa**.
   * Phát hiện thời tiết cực đoan (bão, rét đậm, nắng nóng) bằng **Seasonal Z-score ($|Z| > 3.0$)** theo từng mùa.
   * **Dự báo nhiệt độ 24 giờ tới ($T_{t+24\text{h}}$):** Chia tập nghiêm ngặt theo mốc thời gian (không xáo trộn ngẫu nhiên) — **Huấn luyện trên 2009–2012** và **Kiểm thử độc lập trên 2013–2016**, đối chiếu giữa **Baseline (Persistence)**, **Ridge Regression** và **HistGradientBoostingRegressor**.
4. **Kiểm định thống kê & Kiểm chứng độ ổn định:** Chạy kiểm định **Kruskal-Wallis / Mann-Whitney U** kèm **hiệu chỉnh Bonferroni** ($\alpha_{\text{bonf}} = 0.05 / m$) và đánh giá độ ổn định của các chế độ thời tiết giữa 2 giai đoạn 4 năm (tránh *Nghịch lý Rhine*).

---

## 2. Bộ dữ liệu sử dụng

* **Nguồn:** [Jena Climate Dataset (Kaggle)](https://www.kaggle.com/datasets/mnassrib/jena-climate) — trạm khí tượng Viện Max Planck (Jena, Đức).
* **Quy mô:** 1 tệp CSV duy nhất (`jena_climate_2009_2016.csv`, \~43,16 MB), gồm **420.551 dòng $\times$ 15 cột**.
* **Cấu trúc:** Dữ liệu chuỗi thời gian đa biến có thứ tự (*Ordered / Multivariate Time-Series*), gồm 1 cột mốc thời gian (`Date Time`) và 14 biến số liên tục (*Continuous Numeric*).

---

## 3. Cấu trúc thư mục dự án

```text
jena-climate-data-mining/
├── PROJECT_SPEC.md                        # Đặc tả kỹ thuật chi tiết cho toàn bộ pipeline
├── README.md                              # Tài liệu giới thiệu & hướng dẫn chạy dự án
├── AI_usage.md                            # Nhật ký minh bạch việc sử dụng công cụ AI
├── requirements.txt                       # Danh sách thư viện Python cần thiết
├── .gitignore                             # Chặn đẩy file dữ liệu gốc >43MB và file tạm lên GitHub
├── docs/
│   ├── Ke_Hoach_Do_An_Jena_Climate.docx   # Đề cương kế hoạch đã được giảng viên duyệt
│   └── Phan_Cong_Cong_Viec_Jena_Climate-v3.xlsx  # Bảng phân công lập trình & lịch trình 5 ngày
├── data/
│   ├── raw/                               # Đặt tệp gốc jena_climate_2009_2016.csv tại đây
│   └── processed/                         # Lưu dữ liệu sạch jena_hourly_clean.parquet
├── src/                                   # Đúng 2 tệp mã nguồn thẳng mạch (tổng < 450 dòng)
│   ├── 01_audit_clean_eda.py              # Giai đoạn 1 & 2: Kiểm toán, Làm sạch, Lấy mẫu & EDA
│   └── 02_mining_and_verify.py            # Giai đoạn 3 & 4: K-Means, Bất thường, Dự báo & Kiểm định
├── tests/                                 # Thư mục kiểm thử nhanh (Smoke Test)
│   └── smoke_test.py                      # Kiểm tra tệp đầu ra, không còn NaN/lỗi âm & sanity check số liệu
└── outputs/
    ├── tables/                            # 5 bảng chứng cứ định lượng (CSV)
    │   ├── 01_data_audit.csv
    │   ├── 02_preprocessing_log.csv
    │   ├── 03_summary_stats.csv
    │   ├── 04_before_after_mining.csv
    │   └── 05_forecast_and_verify.csv
    └── figures/                           # 4 biểu đồ trực quan hóa (PNG 300 DPI)
        ├── 01_seasonality_and_corr.png
        ├── 02_kmeans_before_after.png
        ├── 03_weather_anomalies.png
        └── 04_temporal_forecast.png
```

---

## 4. Hướng dẫn cài đặt và chạy dự án

### Bước 1: Clone repository và tạo môi trường ảo `.venv`

```bash
git clone https://github.com/<ten-tai-khoan>/jena-climate-data-mining.git
cd jena-climate-data-mining

# Tạo môi trường ảo .venv
python -m venv .venv
```

**Kích hoạt môi trường ảo `.venv`:**

* **Trên Windows (PowerShell):**

  ```powershell
  .venv\Scripts\Activate.ps1
  ```
* **Trên Windows (Command Prompt):**

  ```cmd
  .venv\Scripts\activate.bat
  ```
* **Trên macOS / Linux:**

  ```bash
  source .venv/bin/activate
  ```

**Cài đặt thư viện trong môi trường `.venv`:**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

*(Lưu ý: Đảm bảo dòng `.venv/` đã có trong tệp `.gitignore` để không đẩy thư mục môi trường ảo lên GitHub.)*

### Bước 2: Tải dữ liệu gốc

1. Tải tệp `jena_climate_2009_2016.csv` từ [Kaggle](https://www.kaggle.com/datasets/mnassrib/jena-climate).
2. Đặt tệp vào đường dẫn: `data/raw/jena_climate_2009_2016.csv`.

### Bước 3: Chạy đường ống Khai thác dữ liệu

```bash
# Chạy Script 1: Kiểm toán, Làm sạch, So sánh tần suất lấy mẫu & EDA
python src/01_audit_clean_eda.py

# Chạy Script 2: Phân cụm đối chứng, Bất thường theo mùa, Dự báo (2009-2012 -> 2013-2016) & Kiểm định
python src/02_mining_and_verify.py
```

### Bước 4: Chạy Smoke Test kiểm tra kết quả & số liệu

Sau khi chạy xong 2 script chính, chạy tệp kiểm thử trong thư mục `tests/` để xác minh nhanh toàn bộ dự án hoạt động ổn định và số liệu đầu ra hợp lệ:

```bash
python tests/smoke_test.py
```

**Các hạng mục chính `tests/smoke_test.py` sẽ kiểm tra:**

* Tồn tại đầy đủ **1 tệp dữ liệu sạch** (`data/processed/jena_hourly_clean.parquet`), **5 bảng CSV** trong `outputs/tables/` và **4 biểu đồ PNG** trong `outputs/figures/` (dung lượng > 0 KB).
* Dữ liệu sạch `jena_hourly_clean.parquet` **không còn `NaN`**, **không còn tốc độ gió âm** (`wv >= 0`, `max. wv >= 0`), trục thời gian tăng dần nghiêm ngặt và không trùng lặp.
* Kiểm tra nhanh tính hợp lý (*sanity check*) của số liệu: các bảng kết quả không rỗng, chỉ số `MAE`/`RMSE` dương, $p\text{-value} \in [0, 1]$, và không có giá trị `inf`/`NaN` bất thường.

---

## 5. Phân công lập trình & Quy trình phối hợp (3 thành viên / 2 Script)

Để tránh xung đột mã nguồn trên GitHub khi 3 thành viên cùng làm việc trên 2 tệp Python, nhóm phân chia phạm vi code và thứ tự merge như sau:

| Thành viên | Tệp phụ trách chính | Phạm vi lập trình & Kiểm thử | Quy trình Git |
| :--- | :--- | :--- | :--- |
| **Phú** | `src/01_audit_clean_eda.py` | Setup repo, `.venv`, `.gitignore`; viết trọn vẹn Script 1 (kiểm toán 420.551 dòng, làm sạch `-9999.0`, gom 10p $\rightarrow$ 1h + nội suy, đổi hướng gió $\sin/\cos$, so sánh 3 mức lấy mẫu & vẽ biểu đồ EDA). | Code trên nhánh riêng, hoàn thiện và merge vào `main` trước (Ngày 1–2). |
| **Tân** | `src/02_mining_and_verify.py` *(Phần 1)* | Viết nửa đầu Script 2: Phân cụm K-Means đối chứng (trước–sau làm sạch), phát hiện thời tiết cực đoan theo mùa, tạo đặc trưng trễ và chạy dự báo nhiệt độ 24h tới (**Baseline Persistence**, **Ridge Regression**, **HistGradientBoostingRegressor**; train 2009–2012, test 2013–2016). | Pull `main` sau Phú, viết xong Phần 1 và merge vào `main` (Ngày 3–4). |
| **Thái** | `src/02_mining_and_verify.py` *(Phần 2)* & `tests/smoke_test.py` | Viết nửa sau Script 2: Kiểm định Kruskal-Wallis / Mann-Whitney U + Bonferroni, kiểm chứng độ ổn định cụm 2 giai đoạn; chủ trì **Giai đoạn 4 (Ngày 5)**: viết và chạy `tests/smoke_test.py` kiểm tra toàn bộ đầu ra, chống rò rỉ dữ liệu mốc 2013 và tính hợp lý số liệu. | Pull Phần 1 của Tân về, nối tiếp Phần 2 và chạy smoke test toàn hệ thống (Ngày 4–5). |

*(Chi tiết 12 đầu việc và lịch trình Gantt 5 ngày xem tại `docs/Phan_Cong_Cong_Viec_Jena_Climate.xlsx`.)*

---

## 6. Công nghệ sử dụng

* **Ngôn ngữ:** Python 3.10+ (chạy trong môi trường ảo `.venv`)
* **Thư viện chính:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `pyarrow`
