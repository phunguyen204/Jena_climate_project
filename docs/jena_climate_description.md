# JENA CLIMATE DATA MINING PIPELINE (2009–2016) — TECHNICAL SPECIFICATION

> **Tài liệu đặc tả kỹ thuật chuẩn (Define → Design)**\
> **Workflow tham chiếu:** `Define → Design → Break down → Build MVP → Test → Refactor → Commit → Document`\
> **Phạm vi tài liệu:** Chuẩn hóa 2 pha nền tảng **Define** và **Design**, đồng bộ 100% với mã nguồn thực thi, bộ kiểm thử và đầu ra định lượng đã kiểm chứng trên repository hiện tại.

---

## Phần 1 — DEFINE

### 1.1 Project Name & Metadata

| Thuộc tính | Giá trị thực tế (Audit Snapshot) |
| :--- | :--- |
| **Tên dự án** | **Jena Climate Data Mining Pipeline (2009–2016)** |
| **Đề tài đầy đủ** | Quy trình khai thác dữ liệu chuỗi thời gian thời tiết Jena Climate (2009–2016): Làm sạch dữ liệu cảm biến, phân tích chu kỳ, phân nhóm trạng thái thời tiết, dự báo và kiểm chứng theo thời gian |
| **Môn học** | Khai thác dữ liệu (*Data Mining* — Đồ án Giữa kỳ) |
| **Nhóm thực hiện** | **Phú** (Trưởng nhóm), **Tân**, **Thái** |
| **Giảng viên hướng dẫn** | **Thầy Huy Tăng Lê Ngọc Gia** |
| **Repository** | `phunguyen204/Jena_climate_project` |
| **Git Branch hiện tại** | `feat/thai-script02-verify` |
| **Git Commit SHA** | `75a882288d14b2f142ec6d2ca5ff0289926ceaba` (`75a8822`) |
| **Môi trường kiểm chứng** | Python `3.11.9` (`.venv`), `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `pyarrow`, `pytest 9.2.0` |
| **Trạng thái kiểm chứng** | **Runtime Verified** (`pytest tests/ -v`: `15/15 PASS` trong `17.65s`; toàn bộ `1` Parquet, `5` CSV và `4` PNG 300 DPI tồn tại và hợp lệ) |

---

### 1.2 Problem & Mathematical Formulation

#### 1.2.1 Bài toán & 5 lỗi thực tế của dữ liệu cảm biến Jena (2009–2016)

Bộ dữ liệu gốc (`jena_climate_2009_2016.csv`) được thu thập từ trạm khí tượng Viện Max Planck về Sinh địa hóa (Jena, Đức) trong giai đoạn `01/01/2009 00:10:00` đến `01/01/2017 00:00:00` (`420.551` bản ghi $\times$ `15` cột, tần suất gốc 10 phút). Kết quả kiểm toán thực tế từ `01_data_audit.csv` và `02_preprocessing_log.csv` xác nhận đầy đủ **5 vấn đề kinh điển** của chuỗi thời gian cảm biến ngoài trời:

| # | Nhóm lỗi / Đặc thù | Bằng chứng định lượng từ dữ liệu gốc | Tác động nếu bỏ qua | Biện pháp xử lý triển khai |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Giá trị lỗi phi vật lý (`-9999.0 m/s`)** | `18` dòng lỗi ở `wv (m/s)` và `20` dòng lỗi ở `max. wv (m/s)` (tổng `38` ô lỗi trên `20` bản ghi); làm tụt trung bình `wv (m/s)` từ `2,1303` xuống `1,7022 m/s`. | Phá vỡ trung bình, độ lệch chuẩn và kéo K-Means tạo cụm rác cô lập `18` dòng lỗi. | Chuyển toàn bộ giá trị `< 0` ở 2 cột tốc độ gió thành `NaN` trước khi gom giờ và nội suy. |
| **2** | **Mốc thời gian sai thứ tự, trùng & đứt quãng** | `2` bản ghi nghịch thứ tự thời gian, `327` mốc `Date Time` trùng lặp (`420.551 → 420.224` mốc duy nhất), `5` khe đứt quãng `> 10 phút` (gây `91` giờ khuyết / `1.237` ô `NaN` sau resample `1h`). | Xóa dòng làm gãy bước thời gian đều (`Δt`), gây sai lệch biến trễ (`shift`). | Sắp xếp tăng dần, `groupby("Date Time").mean()`, resample `10min → 1h` bằng trung bình và nội suy tuyến tính theo trục thời gian `interpolate(method="time")`. |
| **3** | **Đa cộng tuyến mạnh ($\lvert r \rvert > 0.98$)** | Phát hiện `5` cặp dư thừa thông tin trên dữ liệu sạch: `T–Tpot` ($r = 0.9968$), `Tpot–rho` ($r = -0.9813$), `VPact–sh` ($r = 0.9999$), `VPact–H2OC` ($r = 0.9999$), `sh–H2OC` ($r = 1.0000$). | Lặp trọng số ẩn cho nhóm nhiệt độ/độ ẩm trong khoảng cách Euclidean của K-Means và làm kém ổn định hồi quy tuyến tính. | Giữ lại **7 biến đại diện độc lập**: `p (mbar)`, `T (degC)`, `rh (%)`, `VPdef (mbar)`, `wv (m/s)`, `Wx`, `Wy`. |
| **4** | **Chênh lệch thang đo hàng trăm lần** | `rho (g/m**3)` $\in [1059.45, 1393.54]$, `p (mbar)` $\in [913.60, 1015.35]$, trong khi `wv (m/s)` sạch chỉ khoảng $0\text{–}28.49\text{ m/s}$. | Các biến có biên độ lớn áp đảo hoàn toàn hàm khoảng cách của K-Means và hệ số điều chuẩn Ridge. | Chuẩn hóa Z-score (`StandardScaler`); riêng mọi bước dự báo và kiểm chứng liên giai đoạn chỉ `fit` trên tập `2009–2012`. |
| **5** | **Biến hướng gió tuần hoàn góc (`0°–360°`)** | `wd (deg)` $\in [0.0, 360.0]$; góc $0^\circ$ và $359^\circ$ cùng chỉ hướng Bắc nhưng cách nhau $359$ đơn vị tuyến tính. | Sai bản chất hình học khi tính khoảng cách hoặc đưa vào mô hình tuyến tính. | Biến đổi sang 2 thành phần vector gió trực giao $(W_x, W_y)$ theo hàm lượng giác $\cos/\sin$. |

#### 1.2.2 Công thức toán học cốt lõi

1. **Biến đổi vector gió trực giao (`Wx`, `Wy`):**
   $$
   W_x = wv \cdot \cos\!\left(wd \cdot \frac{\pi}{180}\right), \qquad W_y = wv \cdot \sin\!\left(wd \cdot \frac{\pi}{180}\right)
   $$
   Tính chất bất biến độ lớn được kiểm chứng bằng unit test (`atol = 1e-6`): $\sqrt{W_x^2 + W_y^2} = wv$.

2. **Phát hiện thời tiết cực đoan bằng Seasonal Z-score:**
   Chia chuỗi giờ sạch theo 4 mùa khí hậu $s \in \{\text{Xuân (T3–T5)},\ \text{Hạ (T6–T8)},\ \text{Thu (T9–T11)},\ \text{Đông (T12–T2)}\}$. Với mỗi biến $v \in \{\text{T (degC)},\ \text{p (mbar)},\ \text{wv (m/s)}\}$:
   $$
   Z_{t,s}^{(v)} = \frac{x_t^{(v)} - \mu_s^{(v)}}{\sigma_s^{(v)}}, \qquad \text{IsAnomaly}(t, v) = \mathbb{I}\!\left(\left|Z_{t,s}^{(v)}\right| > 3.0\right)
   $$
   trong đó $\mu_s^{(v)}$ và $\sigma_s^{(v)}$ là trung bình và độ lệch chuẩn mẫu tính riêng trong mùa $s$.

3. **Bài toán dự báo nhiệt độ 24 giờ tới ($T_{t+24\text{h}}$):**
   - **Biến mục tiêu:** $y_t = T(t + 24\text{h})$.
   - **Vector đặc trưng $\mathbf{x}_t \in \mathbb{R}^{16}$:**
     - 7 biến hiện tại tại $t$: `p (mbar)`, `T (degC)`, `rh (%)`, `VPdef (mbar)`, `wv (m/s)`, `Wx`, `Wy`.
     - 5 biến trễ & sai phân: $T_{t-1\text{h}}$, $T_{t-24\text{h}}$, $T_{t-48\text{h}}$, $\Delta_{24} T_t = T_t - T_{t-24\text{h}}$, $\Delta_{24} p_t = p_t - p_{t-24\text{h}}$.
     - 4 biến điều hòa chu kỳ ngày và năm:
       $$
       \text{hour\_sin} = \sin\!\left(\frac{2\pi h}{24}\right),\ \text{hour\_cos} = \cos\!\left(\frac{2\pi h}{24}\right),\ \text{doy\_sin} = \sin\!\left(\frac{2\pi d}{365.25}\right),\ \text{doy\_cos} = \cos\!\left(\frac{2\pi d}{365.25}\right)
       $$
   - **Chia tập cứng chống rò rỉ nhãn tại mốc $t_{\text{split}} = \text{2013-01-01 00:00:00}$:**
     $$
     \mathcal{D}_{\text{train}} = \{t : t + 24\text{h} < t_{\text{split}}\}\ (34.992\text{ mẫu}), \qquad \mathcal{D}_{\text{test}} = \{t : t \ge t_{\text{split}} \land t + 24\text{h} \le t_{\max}\}\ (35.041\text{ mẫu})
     $$
   - **3 mô hình đối chiếu:**
     - **Persistence Baseline:** $\hat{y}_t = T_t$.
     - **Ridge Regression ($\alpha = 1.0$):** $\min_{\mathbf{w}, b} \sum_{i \in \mathcal{D}_{\text{train}}} (y_i - \mathbf{w}^\top \tilde{\mathbf{x}}_i - b)^2 + \alpha \|\mathbf{w}\|_2^2$, với $\tilde{\mathbf{x}}$ chuẩn hóa bằng `StandardScaler` chỉ `fit` trên $\mathcal{D}_{\text{train}}$.
     - **HistGradientBoostingRegressor (`max_iter=150`, `random_state=42`):** Mô hình cây tăng cường dựa trên histogram học quan hệ phi tuyến trên $\tilde{\mathbf{x}}$.

4. **Kiểm định phi tham số & Hiệu chỉnh Bonferroni tách họ:**
   Do phân bố các biến khí tượng (`rh`, `wv`, `T`) lệch và đa đỉnh theo mùa, dự án sử dụng kiểm định phi tham số trên $K = 4$ cụm sạch (`N = 70.129`):
   - **Kruskal-Wallis H-test** (kiểm định tổng thể $K = 4$ cụm trên $m_{\text{KW}} = 4$ biến `T`, `p`, `rh`, `wv`):
     $$
     H = \frac{12}{N(N+1)} \sum_{k=0}^{3} \frac{R_k^2}{n_k} - 3(N+1), \qquad \alpha_{\text{bonf, KW}} = \frac{0.05}{4} = 0.0125
     $$
   - **Mann-Whitney U-test hai phía** (kiểm định hậu kiểm từng cặp cụm $(C_i, C_j)$ trong $\binom{4}{2} = 6$ cặp $\times$ $4$ biến $\implies m_{\text{MWU}} = 24$ phép thử):
     $$
     U_{ij} = n_i n_j + \frac{n_i(n_i + 1)}{2} - R_i, \qquad \alpha_{\text{bonf, MWU}} = \frac{0.05}{24} \approx 0.002083
     $$
   - **Quy tắc bác bỏ $H_0$:** `pass_bonferroni = True` khi và chỉ khi $p < \alpha_{\text{bonf}}$ của đúng họ kiểm định tương ứng.

---

### 1.3 Target Users & Uses

| Nhóm người dùng | Mục đích sử dụng chính | Giá trị tài liệu & pipeline mang lại |
| :--- | :--- | :--- |
| **Nhóm sinh viên (Phú, Tân, Thái)** | Soạn báo cáo giữa kỳ, slide trình chiếu, tái lập thực nghiệm trên máy cá nhân và ôn tập vấn đáp kỹ thuật. | Truy xuất nhanh toàn bộ số liệu thực đo (`outputs/tables/`), công thức toán học và lập luận bảo vệ trước các câu hỏi phản biện (data leakage, Rhine Paradox, Bonferroni, *statistical* vs *practical significance*). |
| **Giảng viên hướng dẫn (Thầy Huy Tăng Lê Ngọc Gia)** | Thẩm định độ chặt chẽ của quy trình khai thác dữ liệu 4 bước và tính xác thực giữa báo cáo với mã nguồn. | Kiểm tra đối chiếu trực tiếp từ đặc tả → code (`425` dòng) → kết quả CSV/PNG → bộ test độc lập (`15/15 PASS`). |
| **Người kế thừa / Review kỹ thuật** | Tái lập pipeline end-to-end trong `.venv` hoặc mở rộng mô hình/chỉ số đánh giá sau đồ án giữa kỳ. | Hợp đồng Input/Output, lược đồ cột 5 bảng CSV và ranh giới trách nhiệm từng hàm rõ ràng, không cần đọc đoán mã nguồn. |

---

### 1.4 Input / Output Contract

#### Đầu vào (Input)
- **Đường dẫn:** `data/raw/jena_climate_2009_2016.csv` *(không commit lên GitHub; tải từ Kaggle `mnassrib/jena-climate`)*.
- **Quy mô thực tế:** `420.551` dòng $\times$ `15` cột (`43.164.220` bytes $\approx 43.16\text{ MB}$), gồm `1` cột thời gian (`Date Time`, định dạng `%d.%m.%Y %H:%M:%S`) và `14` biến số thực `float64`.

#### Đầu ra cố định (Fixed Output Contract — Runtime Verified)

| Loại | Đường dẫn | Kích thước / Cấu trúc thực tế | Dung lượng | Sinh bởi | Trạng thái |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **Parquet** | `data/processed/jena_hourly_clean.parquet` | `70.129 × 16` + `DatetimeIndex` (`1h`, `0 NaN`) | `5.079.799 B` | Script 01 | Verified |
| **CSV #1** | `outputs/tables/01_data_audit.csv` | `15` dòng dữ liệu $\times$ `11` cột | `1.045 B` | Script 01 | Verified |
| **CSV #2** | `outputs/tables/02_preprocessing_log.csv` | `7` dòng dữ liệu (`2.0`–`2.6`) $\times$ `5` cột | `1.232 B` | Script 01 | Verified |
| **CSV #3** | `outputs/tables/03_summary_stats.csv` | `12` dòng dữ liệu (`3` phân giải $\times$ `4` biến) $\times$ `12` cột | `1.090 B` | Script 01 | Verified |
| **CSV #4** | `outputs/tables/04_before_after_mining.csv` | `8` dòng dữ liệu (`raw`/`clean` $\times$ `4` cụm) $\times$ `10` cột | `513 B` | Script 02 | Verified |
| **CSV #5** | `outputs/tables/05_forecast_and_verify.csv` | `35` dòng dữ liệu (`3` FC + `4` KW + `24` MWU + `4` Stab) $\times$ `12` cột | `2.438 B` | Script 02 | Verified |
| **PNG #1** | `outputs/figures/01_seasonality_and_corr.png` | `4950 × 2640 px` (300 DPI, 3 khung: Heatmap, 24h, 12 tháng) | `841.006 B` | Script 01 | Verified |
| **PNG #2** | `outputs/figures/02_kmeans_before_after.png` | `4350 × 1800 px` (300 DPI, 2 khung: Raw vs Clean trên `T–wv`) | `1.233.606 B` | Script 02 | Verified |
| **PNG #3** | `outputs/figures/03_weather_anomalies.png` | `4350 × 2250 px` (300 DPI, 2 khung: `T` & `p` kèm ghi chú `wv`) | `811.543 B` | Script 02 | Verified |
| **PNG #4** | `outputs/figures/04_temporal_forecast.png` | `4650 × 1740 px` (300 DPI, 2 khung: Dự báo 14 ngày & Ổn định cụm) | `662.909 B` | Script 02 | Verified |

---

### 1.5 Core Features & Actual Implementation Status

| Mã | Tính năng cốt lõi | File triển khai / kiểm thử | Trạng thái thực tế | Ghi chú đối chiếu tài liệu cũ |
| :-: | :--- | :--- | :--- | :--- |
| **F1** | Kiểm toán toàn bộ `420.551` dòng gốc | `src/01_audit_clean_eda.py` (`audit_raw_data`) | `IMPLEMENTED & VERIFIED` | Khớp 100% `PROJECT_SPEC.md`. |
| **F2** | Tiền xử lý 6 bước + Nhật ký quyết định + `assert` tự kiểm | `src/01_audit_clean_eda.py` (`clean_and_log`) | `IMPLEMENTED & VERIFIED` | Lưu sạch `70.129 × 16` ra Parquet. |
| **F3** | So sánh 3 mức lấy mẫu (`10min` / `1h` / `1D`) & Biểu đồ EDA 3 khung | `src/01_audit_clean_eda.py` (`summarize_resolutions`, `plot_eda_figure`) | `IMPLEMENTED & VERIFIED` | Xác nhận `1h` bảo toàn phân bố, nhẹ hơn 6 lần. |
| **F4** | Phân cụm K-Means (`K=4`) đối chứng Trước vs Sau làm sạch | `src/02_mining_and_verify.py` (`run_kmeans_contrast`) | `IMPLEMENTED & VERIFIED` | Vẽ mặt phẳng `(T, wv)` thay vì `(T, p/rh)` gợi ý trong spec để lộ trực diện cụm lỗi `-9999.0`. |
| **F5** | Phát hiện thời tiết cực đoan theo 4 mùa (`Seasonal \|Z\| > 3.0`) | `src/02_mining_and_verify.py` (`detect_seasonal_anomalies`) | `IMPLEMENTED & VERIFIED` | Dùng **Seasonal Z-score** (`\|Z\| > 3.0`); phương án IQR nêu dạng tùy chọn trong spec không cài đặt. |
| **F6** | Tạo 16 đặc trưng chuỗi thời gian & Dự báo `T(t+24h)` chống rò rỉ | `src/02_mining_and_verify.py` (`build_forecast_features`, `run_forecast_24h`) | `IMPLEMENTED & VERIFIED` | Đạt yêu cầu mở rộng sau góp ý của GVHD (nâng cấp từ bản đề cương `.docx` ban đầu). |
| **F7** | Kiểm định Kruskal-Wallis (`m=4`) & Mann-Whitney U (`m=24`) + Bonferroni | `src/02_mining_and_verify.py` (`run_statistical_tests`) | `IMPLEMENTED & VERIFIED` | Gộp chung với dự báo và ổn định vào `05_forecast_and_verify.csv` (thay tên cũ `05_statistical_verification.csv` trong `.docx`). |
| **F8** | Kiểm chứng độ ổn định cụm qua 2 giai đoạn (`2009–2012 → 2013–2016`) & Hình 04 | `src/02_mining_and_verify.py` (`run_temporal_stability`, `plot_temporal_forecast`) | `IMPLEMENTED & VERIFIED` | Tránh *Rhine Paradox*; hình 04 trích đoạn `2015-04-01 → 2015-04-14`. |
| **F9** | Bộ kiểm thử độc lập theo thành viên (`3` file / `15` test cases) | `tests/test_phu_script01.py`, `test_tan_script02_p1.py`, `test_thai_script02_p2.py` | `IMPLEMENTED & VERIFIED` | `15/15 PASS` trên nhánh `feat/thai-script02-verify`. |
| **F10** | Merge hoàn tất vào nhánh `main` & đồng bộ tiến độ Excel | Git branch `feat/thai-script02-verify → main`; `docs/*.xlsx` | `PENDING MERGE / DOC SYNC` | Code & test đã hoàn thành trên `feat/thai-script02-verify`, chờ PR merge vào `main` và cập nhật bảng tiến độ trong file Excel (`4/11` cũ). |

---

### 1.6 Technical Constraints

1. **Không sử dụng Deep Learning:** Tuyệt đối cấm `tensorflow`, `torch`, `keras`, LSTM, GRU, Attention hay Transformer (được kiểm tra tự động bằng test guardrail). Chỉ dùng 3 mô hình chạy nhanh trên CPU (`Persistence`, `Ridge`, `HistGradientBoostingRegressor`).
2. **Ngân sách độ dài mã nguồn nghiêm ngặt:** Mỗi script trong `src/` phải `<= 220` dòng và tổng 2 script `< 450` dòng.
   - Thực đo hiện tại: `src/01_audit_clean_eda.py` = **210 dòng**, `src/02_mining_and_verify.py` = **215 dòng**, tổng = **425 / 450 dòng** (`PASS`).
3. **Chống over-engineering:** Mã nguồn trong `src/` viết thẳng mạch dạng hàm thuần; **cấm** định nghĩa `class`, dùng `argparse`, tự xây logging framework hay tách thêm các file helper.
4. **Cấm xáo trộn chuỗi thời gian & chống rò rỉ dữ liệu:** Cấm `train_test_split(..., shuffle=True)`; chia cứng theo trục thời gian tại `2013-01-01 00:00:00`; loại bỏ 24 giờ biên cuối năm 2012 khỏi tập Train dự báo; mọi `StandardScaler` (và `KMeans` kiểm chứng ổn định) chỉ `fit` trên `2009–2012`.
5. **Cô lập môi trường & vệ sinh Git:** Thực thi trong `.venv` từ `requirements.txt`; `.gitignore` bắt buộc chặn `.venv/`, `data/raw/*` và `data/processed/*`.

---

### 1.7 Evaluation Criteria & Runtime Verified Results

| Hạng mục đánh giá | Tiêu chí đạt chuẩn | Kết quả thực đo (Runtime Verified) | Đánh giá |
| :--- | :--- | :--- | :---: |
| **Dự báo `T(t+24h)` — Persistence Baseline** | Mốc đối chiếu (`MAE > 0`, `RMSE >= MAE`, `R² <= 1`) | `MAE = 2.5084°C`, `RMSE = 3.2753°C`, `R² = 0.8325` (`35.041` mẫu Test) | **Baseline** |
| **Dự báo `T(t+24h)` — Ridge Regression** | Vượt Baseline trên tập Test `2013–2016` | `MAE = 2.3276°C`, `RMSE = 2.9740°C`, `R² = 0.8619` (`-0.3013°C` RMSE) | **PASS** |
| **Dự báo `T(t+24h)` — HistGradientBoosting** | Mô hình tốt nhất, vượt Baseline rõ rệt | **`MAE = 2.2952°C`, `RMSE = 2.9377°C`, `R² = 0.8653`** (`-0.3376°C` RMSE) | **PASS (Best)** |
| **K-Means đối chứng (`K=4`, `Silhouette`)** | Chứng minh lỗi `-9999.0` làm méo bản thô; bản sạch tách 4 chế độ hợp lệ (`0` dòng lỗi) | `raw`: `Silhouette = 0.3477` (cao giả tạo do Cụm 1 ôm `18` dòng `-9999.0` = `0.0043%`, thêm `2` dòng lỗi ở Cụm 3) vs `clean`: `Silhouette = 0.2851`, `0` dòng lỗi (`9.82% / 13.87% / 18.91% / 57.39%`) | **PASS** |
| **Seasonal Anomaly Detection (`\|Z\| > 3.0`)** | Phát hiện cực đoan tách biệt theo từng mùa | `T (degC)`: `290` giờ (Đông `136`, Thu `61`, Hạ `60`, Xuân `33`); `p (mbar)`: `255` giờ (Thu `109`, Đông `81`, Xuân `38`, Hạ `27`); `wv (m/s)`: `1.048` giờ (Thu `339`, Đông `300`, Hạ `225`, Xuân `184`) | **PASS** |
| **Kiểm định `pass_bonferroni`** | `p_value` $\in [0, 1]$, kiểm soát sai lầm loại I tách họ (`m=4` & `m=24`) | **Kruskal-Wallis:** `4/4` PASS (`α = 0.0125`, `H` $\in [6260.98,\ 35311.40]$). **Mann-Whitney U:** `22/24` PASS (`α = 0.002083`; `2` cặp không vượt ở `p (mbar)`: `C0_vs_C2` `p = 0.007639`, `C0_vs_C3` `p = 0.810441`) | **PASS** |
| **Độ ổn định cụm (`abs_diff_pct`)** | Tổng mỗi giai đoạn $\approx 100\%$, chênh lệch thấp giữa `2009–2012` và `2013–2016` | `Cụm 0`: `9.33% vs 10.25%` (`\|Δ\| = 0.92%`); `Cụm 1`: `14.50% vs 13.11%` (`\|Δ\| = 1.39%` max); `Cụm 2`: `19.43% vs 19.81%` (`\|Δ\| = 0.38%`); `Cụm 3`: `56.74% vs 56.83%` (`\|Δ\| = 0.09%`) | **PASS** |
| **Bộ kiểm thử tự động (`pytest`)** | `100%` bài kiểm thử độc lập của cả 3 thành viên đạt `PASS` | `pytest -p no:cacheprovider tests/ -v`: **`15/15 PASS`** (`5/5` Phú + `5/5` Tân + `5/5` Thái) trong `17.65s` | **PASS** |

---

## Phần 2 — DESIGN

### 2.1 System Architecture

Kiến trúc theo mô hình **2-Stage Batch Pipeline + Independent Verification Layer**: 2 script xử lý tuần tự giao tiếp qua một file Parquet duy nhất (`jena_hourly_clean.parquet`) và được bảo vệ bởi 3 module kiểm thử độc lập theo quyền sở hữu thành viên.

```mermaid
flowchart LR
    subgraph Input["1. Raw Data Layer"]
        RAW["jena_climate_2009_2016.csv (420,551 x 15, 10min)"]
    end

    subgraph S1["2. Stage 1: src/01_audit_clean_eda.py (210 LOC)"]
        A1["audit_raw_data()"]
        A2["clean_and_log() (6 steps + asserts)"]
        A3["summarize_resolutions()"]
        A4["plot_eda_figure()"]
        A1 --> A2 --> A3
        A2 --> A4
    end

    subgraph Store["3. Processed Store"]
        PQ["jena_hourly_clean.parquet (70,129 x 16, 1h, 0 NaN)"]
    end

    subgraph S2["4. Stage 2: src/02_mining_and_verify.py (215 LOC, Agg)"]
        B1["run_kmeans_contrast() (Raw vs Clean K=4)"]
        B2["detect_seasonal_anomalies() (Seasonal |Z| > 3.0)"]
        B3["build_forecast_features() + run_forecast_24h()"]
        B4["run_statistical_tests() (KW m=4, MWU m=24)"]
        B5["run_temporal_stability() (2009-2012 -> 2013-2016)"]
        B6["plot_temporal_forecast()"]
        B1 --> B4
        B3 --> B6
        B5 --> B6
    end

    subgraph Out["5. Fixed Artifacts (5 CSV + 4 PNG 300 DPI)"]
        O1["01_data_audit.csv, 02_preprocessing_log.csv, 03_summary_stats.csv"]
        F1["01_seasonality_and_corr.png"]
        O2["04_before_after_mining.csv, 05_forecast_and_verify.csv"]
        F2["02_kmeans_before_after.png, 03_weather_anomalies.png, 04_temporal_forecast.png"]
    end

    subgraph QA["6. Independent Test Layer (pytest: 15/15 PASS)"]
        T1["test_phu_script01.py (5)"]
        T2["test_tan_script02_p1.py (5)"]
        T3["test_thai_script02_p2.py (5)"]
    end

    RAW --> A1
    RAW --> B1
    A2 --> PQ
    A1 --> O1
    A2 --> O1
    A3 --> O1
    A4 --> F1
    PQ --> B1
    PQ --> B2
    PQ --> B3
    PQ --> B4
    PQ --> B5
    B1 --> O2
    B1 --> F2
    B2 --> F2
    B3 --> O2
    B4 --> O2
    B5 --> O2
    B6 --> F2
    PQ -.-> T1
    O1 -.-> T1
    F1 -.-> T1
    O2 -.-> T2
    F2 -.-> T2
    O2 -.-> T3
    F2 -.-> T3
```

---

### 2.2 Modules Breakdown

#### 2.2.1 `src/01_audit_clean_eda.py` (210 dòng — Phụ trách: Phú)

- **Hằng số cấu hình:** `WIND_COLS` (`wv (m/s)`, `max. wv (m/s)`), `MAIN_VARS` (`T`, `p`, `rh`, `wv`), `SELECTED_FEATURES` (7 đặc trưng đại diện).

| Hàm | Input | Output | Trách nhiệm cốt lõi |
| :--- | :--- | :--- | :--- |
| `audit_raw_data(df, dt)` | `df: DataFrame` gốc (`420.551 × 15`), `dt: Series` (`datetime64`) | `tuple[DataFrame, int, int]` (`audit_df`, `dup_count`, `gap_count`) | Kiểm toán toàn bộ 15 cột (`dtype`, `count`, `nan_count`, `min`, `max`, `mean`, `median`), đếm lỗi gió âm (`18`/`20`), số mốc trùng (`327`) và số khe `> 10 phút` (`5`). |
| `clean_and_log(df_raw, dt, dup_count, gap_count)` | `df_raw`, `dt`, `dup_count`, `gap_count` | `tuple[df_10min, df_hourly, corr_orig, log_df]` | Thực hiện tuần tự 6 bước tiền xử lý (`2.1 → 2.6`), tính ma trận tương quan 14 biến gốc, ghi bảng nhật ký quyết định (`7` dòng `2.0–2.6`) và chạy `4` câu lệnh `assert` bảo toàn chất lượng dữ liệu. |
| `summarize_resolutions(df_10min, df_hourly)` | `df_10min` (sau khi đổi `-9999` sang `NaN`), `df_hourly` (`1h`) | `DataFrame` (`12 × 12`) | Tái lấy mẫu thêm mức `1D` và so sánh `Count`, `Mean`, `Median`, `Trimmed Mean (5%)`, `Std`, `P25/P50/P75/P95/P99` cho `4` biến chính ở `3` độ phân giải. |
| `plot_eda_figure(df_hourly, corr_orig, out_path)` | `df_hourly`, `corr_orig` (`14 × 14`), `out_path: Path` | File PNG `300 DPI` (`4950 × 2640 px`) | Dựng bố cục `GridSpec` 3 khung: Heatmap tương quan 14 biến gốc, chu kỳ 24 giờ (`T` & `rh` trục tung kép) và chu kỳ 12 tháng (`mean ± 1 std`). |
| `main()` | Không tham số (đọc đường dẫn cấu hình từ `ROOT_DIR`) | `1` Parquet, `3` CSV, `1` PNG | Tạo thư mục đầu ra, đọc CSV gốc, điều phối 4 hàm trên và in thông báo hoàn tất (`70129 dòng sạch`). |

#### 2.2.2 `src/02_mining_and_verify.py` (215 dòng — Phụ trách: Tân Phần 1, Thái Phần 2)

- **Hằng số & cấu hình:** Khóa `matplotlib.use("Agg")` trước khi import `pyplot`; `SPLIT_DATE = 2013-01-01 00:00:00`; `SEASON_MAP` (4 mùa tiếng Việt); `SELECTED_FEATURES` (7 biến); `ANOMALY_VARS` (`T`, `p`, `wv`); `STAT_VARS` (`T`, `p`, `rh`, `wv`); `VERIFY_COLS` (12 cột chuẩn hóa của bảng 05).

| Hàm | Phần | Input | Output | Trách nhiệm cốt lõi |
| :--- | :-: | :--- | :--- | :--- |
| `run_kmeans_contrast(df_raw, df_clean, csv_path, fig_path)` | P1 (Tân) | `df_raw`, `df_clean`, đường dẫn CSV/PNG tùy chọn | `tuple[compare_df (8×10), clean_labels (70129,)]` | Chạy `KMeans(K=4, random_state=42, n_init=10)` trên bản `raw` và bản `clean` (7 biến Z-score); tính `Silhouette` (`sample_size=10000`), đếm `err_rows`, xuất `04_before_after_mining.csv` và vẽ `02_kmeans_before_after.png` (lấy mẫu 6.000 điểm + giữ toàn bộ điểm lỗi để không bỏ sót cụm `-9999.0`). |
| `detect_seasonal_anomalies(df_clean, fig_path)` | P1 (Tân) | `df_clean`, `fig_path: Path \| None` | `flags: DataFrame` (`70.129 × 4`: `season` + 3 cột boolean) | Gán nhãn 4 mùa, tính Seasonal Z-score cho `T`, `p`, `wv`, gắn cờ `\|Z\| > 3.0`, in tổng hợp theo mùa và vẽ `03_weather_anomalies.png`. |
| `build_forecast_features(df_clean)` | P1 (Tân) | `df_clean` (`70.129 × 16`) | `feat: DataFrame` (`70.057 × 17`, `0 NaN`) | Sinh 16 đặc trưng (`7` hiện tại + `T_lag1/24/48` + `T_diff24`, `p_diff24` + `hour_sin/cos`, `doy_sin/cos`) và `target_T24h = T.shift(-24)`, sau đó `dropna()`. |
| `run_forecast_24h(df_clean)` | P1 (Tân) | `df_clean` | `tuple[metrics_df (3×6), preds_df (35041×4)]` | Chia cứng Train `(index + 24h) < 2013-01-01` (`34.992` dòng) và Test `index >= 2013-01-01` (`35.041` dòng); `fit` `StandardScaler` chỉ trên Train; huấn luyện & đánh giá `Persistence`, `Ridge(alpha=1.0)`, `HistGradientBoostingRegressor(max_iter=150, random_state=42)`. |
| `run_statistical_tests(df_clean, clean_labels)` | P2 (Thái) | `df_clean`, `clean_labels` (từ K-Means sạch) | `stats_df: DataFrame` (`28 × 6`) | Kiểm định `Kruskal-Wallis` trên 4 biến (`alpha_bonf = 0.0125`) và `Mann-Whitney U` hai phía trên 24 cặp (`alpha_bonf = 0.002083`); gắn cờ `pass_bonferroni`. |
| `run_temporal_stability(df_clean)` | P2 (Thái) | `df_clean` | `stab_df: DataFrame` (`4 × 5`) | Chia `df_p1 (< 2013-01-01)` và `df_p2 (>= 2013-01-01)`; chỉ `fit` `StandardScaler` + `KMeans(K=4)` trên `df_p1`, dự đoán nhãn sang `df_p2` và tính `pct_2009_2012`, `pct_2013_2016`, `abs_diff_pct`. |
| `plot_temporal_forecast(preds_df, metrics_df, stab_df, fig_path)` | P2 (Thái) | `preds_df`, `metrics_df`, `stab_df`, `fig_path` | File PNG `300 DPI` (`4650 × 1740 px`) | Vẽ 2 khung: thực tế vs dự báo `+24h` trong 14 ngày `2015-04-01 → 2015-04-14` (fallback `336` giờ đầu khi chạy unit test nhỏ) và biểu đồ cột so sánh tỷ lệ 4 cụm giữa 2 giai đoạn kèm `\|Δ\|`. |
| `main()` | P1 + P2 | Không tham số | `2` CSV, `3` PNG | Nạp CSV gốc & Parquet sạch, chạy nối tiếp toàn bộ hàm CV-05 → CV-10, ghép bảng tổng hợp `05_forecast_and_verify.csv` (`35` dòng) và in tóm tắt console. |

#### 2.2.3 Bộ kiểm thử độc lập (`tests/` — 15 test cases)

- `tests/test_phu_script01.py` (`5` hàm `test_*`): Guardrails Script 01 + `.gitignore`, tồn tại 5 đầu ra, độ chính xác `01_data_audit.csv`, tính hợp lệ `02_preprocessing_log.csv` + `jena_hourly_clean.parquet` (gồm $\sqrt{W_x^2 + W_y^2} = wv$), và `03_summary_stats.csv` + `01_seasonality_and_corr.png` (300 DPI).
- `tests/test_tan_script02_p1.py` (`unittest.TestCase`, `5` test): Kiểm thử đơn vị trên dữ liệu giả lập có kiểm soát (`120` dòng thô chứa `5` lỗi `-9999.0` và `480` giờ sạch quanh mốc `2013-01-01` chứa điểm rét `-35.0°C`) cho CV-05 → CV-08 (xác nhận loại đúng `24` giờ biên cuối 2012, còn `168` mẫu Train), cộng guardrail Script 02 và kiểm tra tệp thật.
- `tests/test_thai_script02_p2.py` (`5` hàm `test_*`): Guardrail tổng `< 450` dòng, unit test Kruskal-Wallis/Mann-Whitney U + Bonferroni (tạo cặp cùng phân phối `C0_vs_C3` ở `p` để chứng minh Bonferroni chặn dương tính giả), unit test ổn định cụm 2 giai đoạn + vẽ hình 04, kiểm tra `05_forecast_and_verify.csv` thật (`35` dòng) và nghiệm thu End-to-End đủ `1` Parquet + `5` CSV + `4` PNG 300 DPI.

---

### 2.3 Folder Structure

Cấu trúc cây thư mục thực tế của repository (loại trừ các thư mục/file tạm cục bộ không thuộc mã nguồn dự án như `.git/`, `.venv/`, `__pycache__/`, `.pytest_cache/` và ghi chú cá nhân chưa track):

```text
Jena_climate_project/
├── .gitignore                                 # Chặn .venv/, data/raw/*, data/processed/*, cache/IDE
├── PROJECT_SPEC.md                            # Đặc tả kỹ thuật gốc và guardrails dự án
├── README.md                                  # Hướng dẫn cài đặt, chạy pipeline, kiểm thử & tóm tắt kết quả
├── requirements.txt                           # 7 thư viện: pandas, numpy, scipy, scikit-learn, matplotlib, pyarrow, pytest
├── docs/
│   ├── Ke_Hoach_Do_An_Jena_Climate.docx       # Đề cương kế hoạch ban đầu trình GVHD
│   ├── Phan_Cong_Cong_Viec_Jena_Climate.xlsx  # Bảng phân công 11 đầu việc (CV-01 -> CV-11) & Gantt 5 ngày
│   └── jena_climate_description.md            # Đặc tả chuẩn Define -> Design (tài liệu này)
├── data/
│   ├── raw/
│   │   ├── .gitkeep
│   │   └── jena_climate_2009_2016.csv         # Local only (gitignored, 420.551 x 15, ~43,16 MB)
│   └── processed/
│       ├── .gitkeep
│       └── jena_hourly_clean.parquet          # Local only (gitignored, 70.129 x 16, ~5,08 MB)
├── src/
│   ├── 01_audit_clean_eda.py                  # Script 01: Bước 1 & 2 (210 dòng <= 220)
│   └── 02_mining_and_verify.py                # Script 02: Bước 3 & 4 (215 dòng <= 220; tổng 425 < 450)
├── tests/
│   ├── test_phu_script01.py                   # 5 test độc lập — Phú (CV-01 -> CV-04)
│   ├── test_tan_script02_p1.py                # 5 test độc lập — Tân (CV-05 -> CV-08)
│   └── test_thai_script02_p2.py               # 5 test độc lập — Thái (CV-09 -> CV-11)
└── outputs/
    ├── tables/
    │   ├── .gitkeep
    │   ├── 01_data_audit.csv                  # 15 x 11
    │   ├── 02_preprocessing_log.csv           # 7 x 5
    │   ├── 03_summary_stats.csv               # 12 x 12
    │   ├── 04_before_after_mining.csv         # 8 x 10
    │   └── 05_forecast_and_verify.csv         # 35 x 12
    └── figures/
        ├── .gitkeep
        ├── 01_seasonality_and_corr.png        # 4950 x 2640 px (300 DPI)
        ├── 02_kmeans_before_after.png         # 4350 x 1800 px (300 DPI)
        ├── 03_weather_anomalies.png           # 4350 x 2250 px (300 DPI)
        └── 04_temporal_forecast.png           # 4650 x 1740 px (300 DPI)
```

---

### 2.4 Data Flow

```mermaid
flowchart TD
    D0["data/raw/jena_climate_2009_2016.csv — 420,551 x 15 (10min, 2009-01-01 -> 2017-01-01)"]
    D0 --> S01_AUD["audit_raw_data(): Kiểm kê 15 cột, đếm lỗi & khe gián đoạn"]
    S01_AUD --> CSV1["outputs/tables/01_data_audit.csv (15 x 11)"]

    D0 --> S01_P1["Bước 2.1-2.2: Sort Date Time (2) & Đổi wv < 0 (18), max. wv < 0 (20) -> NaN"]
    S01_P1 --> D10M["df_10min (420,551 x 15, đã loại -9999.0)"]
    S01_P1 --> S01_P2["Bước 2.3: groupby('Date Time').mean() — Khử 327 mốc trùng -> 420,224 x 14"]
    S01_P2 --> S01_P3["Bước 2.4: resample('1h').mean() + interpolate('time') — 91 giờ khuyết (1,237 NaN) -> 70,129 x 14"]
    S01_P3 --> S01_P4["Bước 2.5-2.6: Tạo Wx, Wy; lọc 5 cặp |r| > 0.98; 4 assert -> 70,129 x 16"]

    S01_P4 --> CSV2["outputs/tables/02_preprocessing_log.csv (7 x 5)"]
    S01_P4 --> PQ["data/processed/jena_hourly_clean.parquet — 70,129 x 16 (Train 35,064 | Test 35,065)"]

    D10M --> RES["summarize_resolutions(): Đối chiếu 10min vs 1h vs 1D (2,923 ngày)"]
    PQ --> RES
    RES --> CSV3["outputs/tables/03_summary_stats.csv (12 x 12)"]
    PQ --> FIG1["outputs/figures/01_seasonality_and_corr.png (4950 x 2640 px, 300 DPI)"]

    D0 --> KM["run_kmeans_contrast(): K-Means K=4 (Raw vs Clean 7 biến Z-score)"]
    PQ --> KM
    KM --> CSV4["outputs/tables/04_before_after_mining.csv (8 x 10)"]
    KM --> FIG2["outputs/figures/02_kmeans_before_after.png (4350 x 1800 px, 300 DPI)"]

    PQ --> ANOM["detect_seasonal_anomalies(): Seasonal |Z| > 3.0 theo 4 mùa"]
    ANOM --> FIG3["outputs/figures/03_weather_anomalies.png (4350 x 2250 px, 300 DPI)"]

    PQ --> FEAT["build_forecast_features() (70,057 x 17) + run_forecast_24h() (Train 34,992 | Test 35,041)"]
    KM --> STAT["run_statistical_tests(): KW (4 dòng, m=4) + MWU (24 dòng, m=24)"]
    PQ --> STAT
    PQ --> STAB["run_temporal_stability(): Fit 2009-2012 -> Predict 2013-2016 (4 dòng)"]

    FEAT --> CSV5["outputs/tables/05_forecast_and_verify.csv (35 x 12 = 3 FC + 4 KW + 24 MWU + 4 Stab)"]
    STAT --> CSV5
    STAB --> CSV5
    FEAT --> FIG4["outputs/figures/04_temporal_forecast.png (4650 x 1740 px, 300 DPI)"]
    STAB --> FIG4
```

---

### 2.5 Interfaces & Key Schemas

#### 2.5.1 Giao diện trung gian: `data/processed/jena_hourly_clean.parquet`

- **Index:** `Date Time` (`datetime64[us]`, tăng dần nghiêm ngặt, duy nhất, bước đều `1h`, từ `2009-01-01 00:00:00` đến `2017-01-01 00:00:00`; tổng `70.129` dòng gồm `35.064` giờ `< 2013-01-01` và `35.065` giờ `>= 2013-01-01`).
- **16 cột (`float64`, `0 NaN`, không `inf`):** `p (mbar)`, `T (degC)`, `Tpot (K)`, `Tdew (degC)`, `rh (%)`, `VPmax (mbar)`, `VPact (mbar)`, `VPdef (mbar)`, `sh (g/kg)`, `H2OC (mmol/mol)`, `rho (g/m**3)`, `wv (m/s)`, `max. wv (m/s)`, `wd (deg)`, `Wx`, `Wy`.
- **7 đặc trưng đại diện dùng cho K-Means, Dự báo và Kiểm chứng ổn định (`SELECTED_FEATURES`):** `p (mbar)`, `T (degC)`, `rh (%)`, `VPdef (mbar)`, `wv (m/s)`, `Wx`, `Wy`.

#### 2.5.2 Lược đồ 5 bảng CSV đầu ra (`outputs/tables/`)

**1. `01_data_audit.csv` (`15` dòng $\times$ `11` cột)**

| Cột | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `column`, `dtype` | `str` | Tên cột gốc (`Date Time` + 14 biến) và kiểu dữ liệu sau khi parse. |
| `count`, `nan_count` | `int` | Số giá trị hợp lệ (`420551` trên mọi cột) và số `NaN` gốc (`0`). |
| `min`, `max`, `mean`, `median` | `str` / `float` | Thống kê biên & trung tâm (với `Date Time`: `min`/`max` dạng timestamp, `mean`/`median` để trống). |
| `neg_sensor_errors` | `int` | Số bản ghi `< 0` cho cột gió (`wv`: `18`, `max. wv`: `20`, các cột khác: `0`). |
| `duplicate_timestamps`, `time_gaps_gt_10min` | `int` | Ghi trên dòng `Date Time` (`327` mốc trùng, `5` khe `> 10 phút`; các dòng khác `0`). |

**2. `02_preprocessing_log.csv` (`7` dòng $\times$ `5` cột)**

| Cột | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `step` | `str` | Mã bước tuần tự: `2.0`, `2.1`, `2.2`, `2.3`, `2.4`, `2.5`, `2.6`. |
| `issue` | `str` | Mô tả vấn đề cụ thể phát hiện ở bước tương ứng (kèm danh sách 5 cặp `\|r\| > 0.98` ở bước `2.6`). |
| `decision` | `str` | Hành động kỹ thuật áp dụng và danh sách 7 đặc trưng giữ lại. |
| `affected_count` | `int` | Số dòng/ô/cột/cặp bị tác động (`0`, `2`, `38`, `327`, `1237`, `2`, `5`). |
| `shape_after` | `str` | Kích thước bảng sau bước (`420551 x 15` → `420224 x 14` → `70129 x 14` → `70129 x 16`). |

**3. `03_summary_stats.csv` (`12` dòng $\times$ `12` cột)**

| Cột | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `resolution` | `str` | Mức độ phân giải: `10min` (`420.551` hoặc `420.533` cho `wv`), `1h` (`70.129`), `1D` (`2.923`). |
| `variable` | `str` | 4 biến chính: `T (degC)`, `p (mbar)`, `rh (%)`, `wv (m/s)`. |
| `count` | `int` | Số quan sát hợp lệ (không `NaN`). |
| `mean`, `median`, `trimmed_mean_5pct`, `std` | `float` | Xu hướng trung tâm, trung bình cắt 5% hai đầu và độ phân tán (làm tròn 4 chữ số). |
| `p25`, `p50`, `p75`, `p95`, `p99` | `float` | Các mốc phân vị thỏa mãn bất đẳng thức không giảm `p25 <= p50 <= p75 <= p95 <= p99`. |

**4. `04_before_after_mining.csv` (`8` dòng $\times$ `10` cột)**

| Cột | Kiểu | Mô tả |
| :--- | :--- | :--- |
| `dataset` | `str` | Phiên bản thực nghiệm: `raw` (4 dòng) hoặc `clean` (4 dòng). |
| `cluster` | `int` | Nhãn cụm K-Means: `0`, `1`, `2`, `3`. |
| `count`, `pct` | `int`, `float` | Số dòng và tỷ lệ phần trăm trong từng cụm (tổng mỗi phiên bản `= 100%`). |
| `err_rows` | `int` | Số dòng chứa lỗi gió âm trong cụm (`raw`: `18` ở Cụm 1, `2` ở Cụm 3; `clean`: `0` toàn bộ). |
| `silhouette` | `float` | Chỉ số Silhouette toàn cục (`sample_size=10000`, `random_state=42`): `0.3477` (`raw`) vs `0.2851` (`clean`). |
| `T (degC)`, `p (mbar)`, `rh (%)`, `wv (m/s)` | `float` | Giá trị trung bình thực tế của từng cụm (làm tròn 2 chữ số). |

**5. `05_forecast_and_verify.csv` (`35` dòng $\times$ `12` cột — Bảng tổng hợp trung tâm)**

Bảng hợp nhất 4 phần kết quả khác nhau vào cùng một lược đồ 12 cột (`VERIFY_COLS`); các cột không thuộc `section` hiện tại để trống (`NaN` trong pandas):

| `section` | Số dòng | Giá trị cột `item` | Các cột có giá trị | Các cột để trống | Tóm tắt số liệu thực tế |
| :--- | :-: | :--- | :--- | :--- | :--- |
| `forecast` | **3** | `Persistence`, `Ridge`, `HistGradientBoosting` | `mae`, `rmse`, `r2` | `stat`..`abs_diff_pct` | `Persistence` (`2.5084 / 3.2753 / 0.8325`); `Ridge` (`2.3276 / 2.9740 / 0.8619`); `HistGradientBoosting` (`2.2952 / 2.9377 / 0.8653`). |
| `kruskal_wallis` | **4** | `T (degC)`, `p (mbar)`, `rh (%)`, `wv (m/s)` | `stat`, `p_value`, `alpha_bonf`, `pass_bonferroni` | `mae`..`r2`, `pct_*`..`abs_diff_pct` | `4/4` `True` với `alpha_bonf = 0.0125`, `p_value = 0.0`, `H` từ `6260.982` (`p`) đến `35311.4029` (`wv`). |
| `mann_whitney_u` | **24** | `<var>\|C<i>_vs_C<j>` (`4` biến $\times$ `6` cặp) | `stat`, `p_value`, `alpha_bonf`, `pass_bonferroni` | `mae`..`r2`, `pct_*`..`abs_diff_pct` | `22/24` `True` với `alpha_bonf = 0.002083`; chỉ `p (mbar)\|C0_vs_C2` (`p = 0.007639`) và `p (mbar)\|C0_vs_C3` (`p = 0.810441`) là `False`. |
| `cluster_stability` | **4** | `Cluster_0`, `Cluster_1`, `Cluster_2`, `Cluster_3` | `pct_2009_2012`, `pct_2013_2016`, `abs_diff_pct` | `mae`..`pass_bonferroni` | `C0`: `9.33 / 10.25 / 0.92`; `C1`: `14.50 / 13.11 / 1.39`; `C2`: `19.43 / 19.81 / 0.38`; `C3`: `56.74 / 56.83 / 0.09`. |

---

### 2.6 Milestones & Team Ownership (`CV-01 → CV-11`)

#### 2.6.1 Bảng phân công 11 đầu việc & Đối chiếu trạng thái

| Mã CV | Giai đoạn | Hạng mục công việc | Phụ trách | Review | Nhánh Git theo kế hoạch | Est. (h) | Trạng thái trong `.xlsx` | Trạng thái thực tế trên repo |
| :-: | :--- | :--- | :--- | :--- | :--- | :-: | :--- | :--- |
| **CV-01** | GĐ 0 (Ngày 1) | Thiết lập Repo, `.venv`, `.gitignore`, tài liệu gốc | **Phú** | Tân, Thái | `main` | `2.0` | Hoàn thành | **Done** (`main`) |
| **CV-02** | GĐ 1 (Ngày 1) | Kiểm toán `420.551` dòng (`01_data_audit.csv`) | **Phú** | Tân | `feat/phu-script01-clean-eda` | `3.5` | Hoàn thành | **Done** (`main`) |
| **CV-03** | GĐ 1 (Ngày 2) | Tiền xử lý 6 bước, `02_preprocessing_log.csv`, Parquet | **Phú** | Tân | `feat/phu-script01-clean-eda` | `5.0` | Hoàn thành | **Done** (`main`) |
| **CV-04** | GĐ 1 (Ngày 2) | `03_summary_stats.csv`, Hình 01, `test_phu_script01.py` | **Phú** | Thái | `feat/phu-script01-clean-eda` | `3.5` | Hoàn thành | **Done** (`main`, PASS 5/5) |
| **CV-05** | GĐ 2 (Ngày 3) | K-Means đối chứng (`04_before_after_mining.csv`, Hình 02) | **Tân** | Phú | `feat/tan-script02-mining` | `4.0` | Chưa bắt đầu* | **Done** (`dd1b24c`) |
| **CV-06** | GĐ 2 (Ngày 3) | Seasonal Anomaly Detection (`03_weather_anomalies.png`) | **Tân** | Thái | `feat/tan-script02-mining` | `3.0` | Chưa bắt đầu* | **Done** (`dd1b24c`) |
| **CV-07** | GĐ 2 (Ngày 3–4) | Thiết kế 16 đặc trưng & `target_T24h` (`build_forecast_features`) | **Tân** | Phú | `feat/tan-script02-mining` | `3.0` | Chưa bắt đầu* | **Done** (`dd1b24c`) |
| **CV-08** | GĐ 2 (Ngày 4) | Dự báo `+24h` (Train 09–12, Test 13–16) & `test_tan_script02_p1.py` | **Tân** | Phú, Thái | `feat/tan-script02-mining` | `4.5` | Chưa bắt đầu* | **Done** (`dd1b24c`, PASS 5/5) |
| **CV-09** | GĐ 3 (Ngày 4) | Kiểm định Kruskal-Wallis / Mann-Whitney U + Bonferroni | **Thái** | Tân | `feat/thai-script02-verify` | `4.0` | Chưa bắt đầu* | **Done** (`59e785d`) |
| **CV-10** | GĐ 3 (Ngày 4–5) | Ổn định cụm 2 giai đoạn, Bảng 05, Hình 04 & `test_thai_script02_p2.py` | **Thái** | Phú | `feat/thai-script02-verify` | `4.0` | Chưa bắt đầu* | **Done** (`75a8822`, PASS 5/5) |
| **CV-11** | GĐ 4 (Ngày 5) | Nghiệm thu E2E (`pytest tests/ -v`) & Chốt merge `main` | **Thái** | Phú, Tân | `main` | `3.5` | Chưa bắt đầu* | **Verified trên nhánh `feat/thai-script02-verify` (`15/15 PASS`); chờ PR merge vào `main`** |

*\*Lưu ý đồng bộ:* File `docs/Phan_Cong_Cong_Viec_Jena_Climate.xlsx` hiện mới dừng ở ảnh chụp tiến độ sau GĐ 1 (`4/11 CV` — `36%`), chưa được cập nhật lại sau khi Tân và Thái hoàn tất `CV-05 → CV-10` và chạy nghiệm thu E2E. Tổng công ước tính toàn đội là `40.0` giờ (Phú `14.0h` / `35.0%`, Tân `14.5h` / `36.3%`, Thái `11.5h` / `28.8%`).

#### 2.6.2 Cơ chế phối hợp Git (3 thành viên / 2 Script không xung đột)

1. **Nhánh 1 (`feat/phu-script01-clean-eda` — Phú):** Sở hữu độc quyền `src/01_audit_clean_eda.py` và `tests/test_phu_script01.py`. Hoàn thành và merge vào `main` trước (`4dfb4f2`) để tạo tập sạch `jena_hourly_clean.parquet`.
2. **Nhánh 2 (`feat/tan-script02-mining` — Tân):** Pull `main`, triển khai nửa đầu `src/02_mining_and_verify.py` (`CV-05 → CV-08`) và `tests/test_tan_script02_p1.py` (`dd1b24c`), chạy PASS 5/5 trước khi bàn giao.
3. **Nhánh 3 (`feat/thai-script02-verify` — Thái):** Dựng tiếp trên phần việc của Tân, bổ sung nửa sau `src/02_mining_and_verify.py` (`CV-09 → CV-10`: `59e785d`, `75a8822`) và `tests/test_thai_script02_p2.py`, hoàn thành kiểm thử E2E `15/15 PASS`. Nhánh remote hiện ghi nhận: `origin/main`, `origin/feat/tan-script02-mining`, `origin/feat/thai-script02-verify`.

---

### 2.7 Technical Risks & Mitigations

| # | Rủi ro kỹ thuật | Phân tích tác động & Bằng chứng thực tế | Biện pháp giảm thiểu đã/cần áp dụng |
| :-: | :--- | :--- | :--- |
| **1** | **Data Leakage quanh mốc `2013-01-01`** | Gồm 3 dạng rò rỉ: (a) xáo trộn ngẫu nhiên chuỗi thời gian; (b) `fit` `StandardScaler` hoặc `KMeans` trên cả 8 năm; (c) **rò rỉ nhãn biên** — 24 giờ ngày `2012-12-31` có $t < \text{2013-01-01}$ nhưng mục tiêu $T(t+24\text{h})$ rơi sang `2013-01-01`. | Cấm `shuffle`; chia cứng bằng điều kiện `(feat.index + 24h) < SPLIT_DATE` (loại đúng 24 giờ biên cuối 2012 → Train còn `34.992` mẫu, Test `35.041` mẫu); chỉ `fit` `StandardScaler` và `KMeans` trên `2009–2012`; khóa kiểm chứng tự động trong `test_cv08_forecast_24h_anti_leakage` và `test_cv10_temporal_stability_and_plot_synthetic`. |
| **2** | **Lỗi cảm biến `-9999.0 m/s`** | `18` dòng `wv` và `20` dòng `max. wv` âm làm méo `mean(wv)` (`2.1303 → 1.7022 m/s`) và đánh lừa K-Means tạo cụm rác `0.0043%` với `Silhouette = 0.3477` cao giả tạo. | Thay mọi giá trị gió `< 0` thành `NaN`, nội suy tuyến tính sau khi resample `1h`, cài `assert min >= 0.0` ngay cuối `clean_and_log()` và kiểm chứng lại bằng `test_cv03_preprocessing_log_and_parquet`. |
| **3** | **Rhine Paradox (Quá khớp theo thời gian)** | Quy luật khai phá trên một khung thời gian duy nhất có thể chỉ phản ánh biến động cục bộ và gãy khi sang giai đoạn mới. | Đánh giá out-of-time trọn vẹn 4 năm tương lai (`2013–2016`): (a) dự báo duy trì `R² = 0.8653` (`HistGradientBoosting`), vượt rõ `Persistence` (`0.8325`); (b) phân cụm `KMeans` fit trên `2009–2012` giữ tỷ lệ 4 cụm rất ổn định trên `2013–2016` (`max \|Δ\| = 1.39%`). |
| **4** | **`TclError` trên Matplotlib khi chạy headless / CI** | Trên máy chủ không có giao diện đồ họa hoặc môi trường Python/Tk thiếu cấu hình, gọi `pyplot` với backend mặc định (`TkAgg`) gây crash `TclError`. | `src/02_mining_and_verify.py` đã khóa `matplotlib.use("Agg")` trước khi import `pyplot`. **Lưu ý kiểm toán:** `src/01_audit_clean_eda.py` hiện **chưa** gọi tường minh `matplotlib.use("Agg")`; khi chạy Script 01 trong môi trường headless/CI cần đặt biến môi trường `MPLBACKEND=Agg` (hoặc bổ sung `matplotlib.use("Agg")` nếu refactor sau này). |
| **5** | **Nhầm lẫn *Statistical* vs *Practical Significance* với `N = 70.129`** | Với cỡ mẫu lớn `70.129` giờ, kiểm định phi tham số có lực thống kê (power) rất cao nên chênh lệch nhỏ về mặt vật lý vẫn dễ cho $p \ll 0.05$. Bằng chứng thực tế trong `05_forecast_and_verify.csv`: cặp `p (mbar)\|C2_vs_C3` chỉ chênh `0.09 mbar` (`990.18` vs `990.27 mbar`) nhưng vẫn có `p = 8.285e-05 < 0.002083` (`True`), trong khi `p (mbar)\|C0_vs_C2` chênh `0.16 mbar` có `p = 0.007639` bị Bonferroni chặn lại (`False`). | Kết hợp chặt **2 tầng đánh giá**: (1) siết ngưỡng bằng hiệu chỉnh Bonferroni tách họ (`m=4`, `m=24`) để lọc dương tính giả; (2) luôn diễn giải song song độ lớn hiệu ứng thực tế (chênh lệch tâm cụm theo `°C`, `mbar`, `%`, `m/s`) khi viết báo cáo và trả lời vấn đáp. |
| **6** | **Lệch đồng bộ tài liệu quản trị & nhánh `main`** | File `.xlsx` còn hiển thị `4/11` đầu việc, bản `.docx` còn tên bảng cũ `05_statistical_verification.csv`, và code hoàn chỉnh đang nằm trên `feat/thai-script02-verify` (chưa merge `main`). | Giữ `PROJECT_SPEC.md`, `docs/jena_climate_description.md` và `outputs/tables/*.csv` làm nguồn sự thật kỹ thuật; hoàn tất PR merge `feat/thai-script02-verify → main` và cập nhật bảng tiến độ `.xlsx` ở bước chốt `CV-11`. |
