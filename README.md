# 🌦️ Jena Climate Data Mining Pipeline (2009–2016)

> **Đồ án Giữa kì — Môn Khai thác Dữ liệu (Data Mining)**\
> **Đề tài:** Quy trình khai thác dữ liệu chuỗi thời gian thời tiết Jena Climate (2009–2016): Làm sạch dữ liệu cảm biến, phân tích chu kỳ, phân nhóm trạng thái thời tiết, dự báo và kiểm chứng theo thời gian.\
> **Nhóm thực hiện:** Phú, Tân, Thái | **GVHD:** Thầy Huy Tăng Lê Ngọc Gia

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
* **Quy mô:** 1 tệp CSV duy nhất (`jena_climate_2009_2016.csv`, ~43,16 MB), gồm **420.551 dòng $\times$ 15 cột**.
* **Cấu trúc:** Dữ liệu chuỗi thời gian đa biến có thứ tự (*Ordered / Multivariate Time-Series*), gồm 1 cột mốc thời gian (`Date Time`) và 14 biến số liên tục (*Continuous Numeric*).

---

## 3. Cấu trúc thư mục dự án

```text
Jena_climate_project/
├── PROJECT_SPEC.md                            # Đặc tả kỹ thuật chi tiết cho toàn bộ pipeline
├── README.md                                  # Tài liệu giới thiệu, hướng dẫn chạy & kiểm thử
├── requirements.txt                           # Danh sách thư viện Python cho .venv (gồm pytest)
├── .gitignore                                 # Chặn đẩy .venv/, data/raw/*, data/processed/* lên GitHub
├── docs/
│   ├── Ke_Hoach_Do_An_Jena_Climate.docx       # Đề cương kế hoạch đã được giảng viên duyệt
│   └── Phan_Cong_Cong_Viec_Jena_Climate.xlsx  # Bảng phân công 11 đầu việc & lịch trình 5 ngày
├── data/
│   ├── raw/                                   # Đặt tệp gốc jena_climate_2009_2016.csv tại đây
│   └── processed/                             # Lưu dữ liệu sạch jena_hourly_clean.parquet (sinh bởi Script 01)
├── src/                                       # Đúng 2 tệp mã nguồn thẳng mạch (mỗi tệp <= 220 dòng)
│   ├── 01_audit_clean_eda.py                  # Giai đoạn 1 & 2: Kiểm toán, Làm sạch, Lấy mẫu & EDA
│   └── 02_mining_and_verify.py                # Giai đoạn 3 & 4: K-Means, Bất thường, Dự báo & Kiểm định
├── tests/                                     # Bộ 3 tệp kiểm thử độc lập theo thành viên
│   ├── test_phu_script01.py                   # Kiểm thử độc lập phần việc Phú (Script 01: CV-01 -> CV-04)
│   ├── test_tan_script02_p1.py                # Kiểm thử độc lập phần việc Tân (Script 02 Phần 1: CV-05 -> CV-08)
│   └── test_thai_script02_p2.py               # Kiểm thử độc lập phần việc Thái (Script 02 Phần 2: CV-09 -> CV-10)
└── outputs/
    ├── tables/                                # 5 bảng chứng cứ định lượng (CSV)
    │   ├── 01_data_audit.csv
    │   ├── 02_preprocessing_log.csv
    │   ├── 03_summary_stats.csv
    │   ├── 04_before_after_mining.csv
    │   └── 05_forecast_and_verify.csv
    └── figures/                               # 4 biểu đồ trực quan hóa (PNG 300 DPI)
        ├── 01_seasonality_and_corr.png
        ├── 02_kmeans_before_after.png
        ├── 03_weather_anomalies.png
        └── 04_temporal_forecast.png
```

---

## 4. Hướng dẫn cài đặt, chạy dự án & kiểm thử

### Yêu cầu trước khi chạy

* **Python 3.10+** (khuyến nghị bản CPython chuẩn từ [python.org](https://www.python.org/downloads/); trên Windows tránh dùng Python của MSYS2/MinGW vì không có sẵn wheel cho `pyarrow`).
* **Git** và tối thiểu ~200 MB dung lượng ổ cứng trống cho `.venv` và dữ liệu.

### Bước 1: Clone repository và cài đặt môi trường ảo `.venv`

```bash
git clone https://github.com/phunguyen204/Jena_climate_project.git
cd Jena_climate_project

# Tạo môi trường ảo .venv
python -m venv .venv
```

**Kích hoạt môi trường ảo `.venv`:**

* **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  *(Nếu PowerShell báo lỗi chặn chạy script, chạy 1 lần lệnh `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, hoặc bỏ qua bước kích hoạt và gọi trực tiếp `.\.venv\Scripts\python.exe` ở các bước dưới.)*
* **Windows (Command Prompt):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
* **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

**Cài đặt toàn bộ thư viện (bao gồm `pytest`):**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 2: Tải và đặt dữ liệu gốc đúng vị trí

1. Tải tệp `jena_climate_2009_2016.csv` (~43,16 MB) từ [Kaggle — Jena Climate](https://www.kaggle.com/datasets/mnassrib/jena-climate).
2. Giải nén (nếu ở dạng `.zip`) và đặt đúng vào đường dẫn:
   ```text
   data/raw/jena_climate_2009_2016.csv
   ```
   *(Tệp dữ liệu gốc và tệp `.parquet` đã được chặn sẵn trong `.gitignore`, tuyệt đối không push lên GitHub.)*

### Bước 3: Chạy đường ống Khai thác dữ liệu (`src/`)

> **Lưu ý thứ tự chạy:** Bắt buộc chạy **Script 1 trước Script 2**, vì `src/02_mining_and_verify.py` đọc trực tiếp tệp sạch `data/processed/jena_hourly_clean.parquet` do `src/01_audit_clean_eda.py` sinh ra.

#### Chạy từng Script (đã kích hoạt `.venv`)

```bash
# 1. Script 1 (Phú — Đã hoàn thành): Kiểm toán 420.551 dòng, làm sạch, resample 1h & vẽ biểu đồ EDA
#    Đầu ra: data/processed/jena_hourly_clean.parquet,
#            outputs/tables/01..03_*.csv, outputs/figures/01_seasonality_and_corr.png
python src/01_audit_clean_eda.py

# 2. Script 2 (Tân & Thái): K-Means đối chứng, bất thường theo mùa, dự báo +24h & kiểm định thống kê
#    Đầu ra: outputs/tables/04..05_*.csv, outputs/figures/02..04_*.png
python src/02_mining_and_verify.py
```

#### Chạy nhanh toàn bộ Pipeline trong 1 lệnh (không cần kích hoạt `.venv`)

* **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\python.exe src\01_audit_clean_eda.py; if ($LASTEXITCODE -eq 0) { .\.venv\Scripts\python.exe src\02_mining_and_verify.py }
  ```
* **macOS / Linux (Bash):**
  ```bash
  .venv/bin/python src/01_audit_clean_eda.py && .venv/bin/python src/02_mining_and_verify.py
  ```

Khi **Script 1** chạy thành công (~5–10 giây), console sẽ in:
```text
[OK] Hoàn tất Script 01: 70129 dòng sạch -> jena_hourly_clean.parquet
```

### Bước 4: Chạy kiểm thử theo từng thành viên (`tests/`)

> **Điều kiện trước khi chạy test:** Cần chạy script tương ứng ở Bước 3 trước để sinh đầy đủ dữ liệu sạch, bảng CSV và biểu đồ PNG rồi mới chạy kiểm thử.

Nhóm **không dùng file test chung chung**; mỗi thành viên sau khi hoàn thiện code **bắt buộc tự viết và chạy tệp kiểm thử riêng** cho phần nhiệm vụ của mình đạt **PASS 100%** trước khi tạo Pull Request vào `main`. Mỗi tệp test hỗ trợ chạy theo **2 cách**:

#### Cách 1: Chạy trực tiếp bằng Python (in `[PASS]`/`[FAIL]` chi tiết, exit code `0`/`1`)

```bash
# Kiểm thử phần việc Phú (Script 01: CV-01 -> CV-04) — Đã sẵn sàng chạy
python tests/test_phu_script01.py

# Kiểm thử phần việc Tân (Script 02 Phần 1: CV-05 -> CV-08)
python tests/test_tan_script02_p1.py

# Kiểm thử phần việc Thái (Script 02 Phần 2: CV-09 -> CV-10)
python tests/test_thai_script02_p2.py
```

#### Cách 2: Chạy bằng `pytest` (chạy riêng từng tệp hoặc chạy toàn bộ ở GĐ 4)

```bash
# Chạy kiểm thử riêng 1 thành viên (ví dụ phần việc của Phú)
pytest tests/test_phu_script01.py -v

# Chạy toàn bộ 3 tệp kiểm thử khi nghiệm thu End-to-End (Giai đoạn 4)
pytest tests/ -v
```

*(Nếu chưa kích hoạt `.venv` trên PowerShell, thay `python` bằng `.\.venv\Scripts\python.exe` và thay `pytest` bằng `.\.venv\Scripts\python.exe -m pytest`.)*

#### Phạm vi kiểm chứng của từng tệp test

| Tệp kiểm thử | Phụ trách | Trạng thái | Các tiêu chí kiểm tra chính |
| :--- | :--- | :--- | :--- |
| `tests/test_phu_script01.py` | **Phú** | ✅ Hoàn thành (PASS 5/5) | Giới hạn ≤ 220 dòng, cấm `class`/Deep Learning, `.gitignore`, đủ 5 tệp đầu ra > 0 byte, kiểm toán đúng 420.551 dòng (`18` `wv`, `20` `max. wv`, `327` trùng, `5` khe > 10p), `jena_hourly_clean.parquet` đều `1h`, `0 NaN`/`inf`, $\sqrt{W_x^2 + W_y^2} = wv$, thứ tự phân vị `03_summary_stats.csv` và PNG 300 DPI. |
| `tests/test_tan_script02_p1.py` | **Tân** | ✅ Hoàn thành (PASS 5/5) | Bảng đối chứng K-Means `04_before_after_mining.csv` (Silhouette hợp lệ, đủ 4 cụm trước/sau), biểu đồ `02_kmeans_before_after.png` & `03_weather_anomalies.png` (300 DPI), kiểm tra không rò rỉ dữ liệu mốc `2013-01-01`, và chỉ số dự báo +24h hợp lệ (`MAE > 0`, `RMSE >= MAE`, $R^2 \le 1$). |
| `tests/test_thai_script02_p2.py` | **Thái** | ✅ Hoàn thành (PASS 5/5) | Tổng số dòng Script 02 ≤ 220 (tổng 2 script < 450), kiểm định Kruskal-Wallis / Mann-Whitney U + Bonferroni ($p\text{-value} \in [0, 1]$), tỷ lệ độ ổn định 4 cụm 2009–2012 vs 2013–2016 (tổng ≈ 100%), hoàn chỉnh `05_forecast_and_verify.csv` và biểu đồ `04_temporal_forecast.png` (300 DPI). |

**Ví dụ kết quả đạt chuẩn khi chạy `.\.venv\Scripts\python.exe tests\test_phu_script01.py`:**

```text
[PASS] test_cv01_guardrails_and_gitignore
[PASS] test_outputs_exist_and_nonempty
[PASS] test_cv02_data_audit_csv
[PASS] test_cv03_preprocessing_log_and_parquet
[PASS] test_cv04_summary_stats_and_eda_figure
------------------------------------------------------------
KẾT QUẢ: PASS 5/5 hạng mục (Phần việc của Phú ĐẠT 100%).
```

---

## 5. Kết quả thực nghiệm đã đạt được (Cập nhật từ `outputs/tables/`)

### Giai đoạn 1: Kiểm toán, Làm sạch & So sánh tần suất lấy mẫu (`01_audit_clean_eda.py` — 210 dòng)

* **Kiểm toán dữ liệu gốc (`01_data_audit.csv`):** 420.551 bản ghi (`2009-01-01 00:10:00` → `2017-01-01 00:00:00`), phát hiện **18** giá trị `wv (m/s) = -9999.0`, **20** giá trị `max. wv (m/s) = -9999.0` (làm méo `mean` của `wv` từ `2,1303` xuống `1,7022 m/s`), **327** mốc thời gian trùng, **2** dòng nghịch thứ tự và **5** khe đứt quãng > 10 phút.
* **Tập sạch theo giờ (`jena_hourly_clean.parquet`):** **70.129 dòng $\times$ 16 cột** (`0 NaN`, không `inf`, gió $\ge 0$, `DatetimeIndex` đều `1h`; chia mốc `2013-01-01` gồm **35.064 giờ Train 2009–2012** và **35.065 giờ Test 2013–2016**). Phát hiện **5 cặp đa cộng tuyến $|r| > 0.98$** (`T–Tpot`, `Tpot–rho`, `VPact–sh`, `VPact–H2OC`, `sh–H2OC`) và chọn 7 biến đại diện: `p (mbar)`, `T (degC)`, `rh (%)`, `VPdef (mbar)`, `wv (m/s)`, `Wx`, `Wy`.
* **So sánh 3 mức phân giải (`03_summary_stats.csv`):** Mức **`1h`** giữ gần như nguyên vẹn phân bố so với `10min` (`T` trung bình `9,44°C`, độ lệch chuẩn `8,41°C`, P99 `28,38°C`), trong khi mức `1D` làm mất biên độ ngày–đêm (`std` nhiệt độ giảm còn `7,84°C`, độ ẩm giảm từ `16,48%` xuống `11,37%`).

### Giai đoạn 2: Khai phá đối chứng, Phát hiện bất thường & Dự báo +24h (`02_mining_and_verify.py` — Phần 1)

* **Phân cụm K-Means đối chứng (`K = 4`, `04_before_after_mining.csv`):** Trên dữ liệu thô chưa làm sạch, **18 dòng lỗi `-9999.0 m/s`** bị tách riêng thành 1 cụm rác (`0,0043%`), đẩy `Silhouette = 0,3477` **cao giả tạo**; sau khi làm sạch và chuẩn hóa Z-score trên 7 biến đại diện, K-Means tách rõ **4 chế độ thời tiết thực tế** (`Silhouette = 0,2851`, `0` dòng lỗi):
  * **Cụm 0 (`9,82%` — 6.888 giờ):** Lạnh ẩm, gió khá mạnh (`T = 3,90°C`, `p = 990,34 mbar`, `rh = 81,54%`, `wv = 3,28 m/s`).
  * **Cụm 1 (`13,87%` — 9.729 giờ):** Áp thấp, gió mạnh (`T = 10,11°C`, `p = 982,80 mbar`, `rh = 69,69%`, `wv = 4,43 m/s`).
  * **Cụm 2 (`18,91%` — 13.262 giờ):** Nóng khô mùa hè (`T = 19,99°C`, `p = 990,18 mbar`, `rh = 52,58%`, `wv = 2,16 m/s`).
  * **Cụm 3 (`57,39%` — 40.250 giờ):** Mát/lạnh ẩm, gió nhẹ (`T = 6,76°C`, `p = 990,27 mbar`, `rh = 84,35%`, `wv = 1,36 m/s`).
* **Phát hiện thời tiết cực đoan theo mùa (`Seasonal |Z| > 3.0`, `03_weather_anomalies.png`):** Khoanh vùng **290 giờ** bất thường nhiệt độ (nhiều nhất mùa Đông với `136` giờ rét đậm), **255 giờ** bất thường áp suất (nhiều nhất mùa Thu với `109` giờ) và **1.048 giờ** gió mạnh bất thường trên 8 năm.
* **Dự báo nhiệt độ 24 giờ tới (`T(t+24h)`, Train `2009–2012`: `34.992` mẫu, Test độc lập `2013–2016`: `35.041` mẫu):** Cả hai mô hình học máy đều vượt rõ **Persistence Baseline** (`MAE = 2,5084°C`, `RMSE = 3,2753°C`, $R^2 = 0,8325$):
  * **Ridge Regression:** `MAE = 2,3276°C`, `RMSE = 2,9740°C`, $R^2 = 0,8619$.
  * **HistGradientBoostingRegressor:** Đạt kết quả tốt nhất với **`MAE = 2,2952°C`, `RMSE = 2,9377°C`, $R^2 = 0,8653$** (giảm `0,3376°C` RMSE so với Baseline).

### Giai đoạn 3 & 4: Kiểm định thống kê, Độ ổn định 2 giai đoạn & Nghiệm thu End-to-End (`02_mining_and_verify.py` — 215 dòng; Tổng dự án `425/450` dòng)

* **Kiểm định phi tham số & Hiệu chỉnh Bonferroni (`05_forecast_and_verify.csv`):**
  * **Kruskal-Wallis (`m = 4`, $\alpha_{\text{bonf}} = 0,0125$):** Đạt **4/4 biến** (`p_value = 0.0`, $H \in [6260,98;\ 35311,40]$), bác bỏ hoàn toàn giả thuyết đồng nhất phân bố giữa 4 cụm.
  * **Mann-Whitney U hai phía (`m = 24`, $\alpha_{\text{bonf}} \approx 0,002083$):** Đạt **22/24 cặp** (`T`, `rh`, `wv` khác biệt có ý nghĩa thống kê trên `6/6` cặp; riêng `p (mbar)` có 2 cặp cùng nền áp bình thường không vượt ngưỡng Bonferroni là `C0 vs C3` với `p = 0,8104` và `C0 vs C2` với `p = 0,00764` — minh chứng thực tế vai trò kiểm soát dương tính giả của Bonferroni).
* **Độ ổn định cụm qua 2 giai đoạn (Tránh *Nghịch lý Rhine*, `04_temporal_forecast.png`):** Khi chỉ `fit` `StandardScaler` + `KMeans(K=4)` trên `2009–2012` rồi dự đoán sang `2013–2016`, tỷ lệ 4 chế độ thời tiết giữ ổn định cao với độ lệch tuyệt đối tối đa chỉ **`1,39%`** (`Cụm 0`: `9,33%` vs `10,25%`; `Cụm 1`: `14,50%` vs `13,11%`; `Cụm 2`: `19,43%` vs `19,81%`; `Cụm 3`: `56,74%` vs `56,83%`).
* **Nghiệm thu End-to-End (`pytest tests/ -v`):** **PASS 15/15** bài kiểm thử độc lập trên toàn bộ 3 tệp test cá nhân (`5/5` Phú + `5/5` Tân + `5/5` Thái).

---

## 6. Phân công lập trình & Quy trình phối hợp Git (3 thành viên / 2 Script)

Để tránh xung đột mã nguồn trên GitHub khi 3 thành viên cùng làm việc trên 2 tệp Python, nhóm phân chia phạm vi code và thứ tự merge như sau:

| Thành viên | Tệp phụ trách chính | Phạm vi lập trình & Kiểm thử | Nhánh Git & Thứ tự Merge |
| :--- | :--- | :--- | :--- |
| **Phú** | `src/01_audit_clean_eda.py` & `tests/test_phu_script01.py` | Setup repo, `.venv`, `.gitignore`; viết trọn vẹn Script 1 (kiểm toán 420.551 dòng, làm sạch `-9999.0`, gom 10p $\rightarrow$ 1h + nội suy, đổi hướng gió $\sin/\cos$, so sánh 3 mức lấy mẫu & vẽ biểu đồ EDA); viết & chạy `tests/test_phu_script01.py` (PASS 5/5). | `feat/phu-script01-clean-eda` — hoàn thiện & merge vào `main` trước (Ngày 1–2). |
| **Tân** | `src/02_mining_and_verify.py` *(Phần 1)* & `tests/test_tan_script02_p1.py` | Viết nửa đầu Script 2: Phân cụm K-Means đối chứng (trước–sau làm sạch), phát hiện thời tiết cực đoan theo mùa, tạo đặc trưng trễ và chạy dự báo nhiệt độ 24h tới (**Baseline Persistence**, **Ridge Regression**, **HistGradientBoostingRegressor**; train 2009–2012, test 2013–2016); viết & chạy `tests/test_tan_script02_p1.py`. | `feat/tan-script02-mining` — pull `main` sau Phú, PASS test cá nhân rồi merge `main` (Ngày 3–4). |
| **Thái** | `src/02_mining_and_verify.py` *(Phần 2)* & `tests/test_thai_script02_p2.py` | Viết nửa sau Script 2: Kiểm định Kruskal-Wallis / Mann-Whitney U + Bonferroni, kiểm chứng độ ổn định cụm 2 giai đoạn; viết & chạy `tests/test_thai_script02_p2.py`; chủ trì **Giai đoạn 4 (Ngày 5)** chạy tích hợp End-to-End và toàn bộ 3 tệp kiểm thử (`pytest tests/ -v`) trên `main`. | `feat/thai-script02-verify` — pull Phần 1 của Tân, PASS test cá nhân rồi nghiệm thu tổng trên `main` (Ngày 4–5). |

**Quy trình Git chuẩn cho mỗi thành viên:**

```bash
git checkout main && git pull origin main
git checkout -b feat/<ten-nhanh-cua-ban>
# ... viết code trong src/ và tệp test cá nhân trong tests/ ...
python src/01_audit_clean_eda.py
pytest tests/test_<ten>_*.py -v
git add src/ tests/ outputs/
git commit -m "feat: mô tả ngắn gọn hạng mục hoàn thành"
git push -u origin feat/<ten-nhanh-cua-ban>
# Tạo Pull Request trên GitHub để review chéo trước khi merge vào main
```

*(Chi tiết 11 đầu việc và lịch trình Gantt 5 ngày xem tại `docs/Phan_Cong_Cong_Viec_Jena_Climate.xlsx`.)*

---

## 7. Khắc phục lỗi thường gặp (Troubleshooting)

* **Lỗi `FileNotFoundError` ở `data/raw/jena_climate_2009_2016.csv`:** Kiểm tra lại đã tải file CSV từ Kaggle và đặt đúng tên/đường dẫn `data/raw/jena_climate_2009_2016.csv` chưa.
* **PowerShell báo `running scripts is disabled` khi chạy `Activate.ps1`:** Chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` hoặc chạy trực tiếp bằng `.\.venv\Scripts\python.exe src\01_audit_clean_eda.py` và `.\.venv\Scripts\python.exe tests\test_phu_script01.py`.
* **Test báo `FAIL` do thiếu tệp parquet/CSV/PNG:** Cần chạy `python src/01_audit_clean_eda.py` (và `python src/02_mining_and_verify.py` cho Phần 2) trước khi chạy bộ kiểm thử trong `tests/`.
* **Lỗi `No matching distribution found for pandas/pyarrow` khi `pip install`:** Kiểm tra lệnh `where python` (Windows); đảm bảo tạo `.venv` bằng CPython chuẩn (`Python310`–`Python314`), không dùng bản MSYS2/MinGW.

---

## 8. Công nghệ sử dụng

* **Ngôn ngữ:** Python 3.10+ (chạy trong môi trường ảo `.venv`)
* **Thư viện chính:** `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `pyarrow`, `pytest`
