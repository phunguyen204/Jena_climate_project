# PROJECT SPECIFICATION: JENA CLIMATE DATA MINING PIPELINE (2009–2016)

## 1. Tổng quan & Định hướng dự án

* **Môn học:** Khai thác dữ liệu (Data Mining — Đồ án Giữa kì).
* **Đề tài:** Quy trình khai thác dữ liệu chuỗi thời gian thời tiết Jena Climate (2009–2016): Làm sạch dữ liệu cảm biến, phân tích chu kỳ, phân nhóm trạng thái thời tiết, dự báo và kiểm chứng theo thời gian.
* **Bộ dữ liệu:** Jena Climate Dataset (`jena_climate_2009_2016.csv`, Kaggle: `mnassrib/jena-climate`), **420.551 dòng $\times$ 15 cột**, đo mỗi 10 phút trong 8 năm (**01/01/2009 – 31/12/2016**).
* **Môi trường thực thi:** Python 3.10+ chạy cô lập trong môi trường ảo **`.venv`**, cài đặt thư viện từ `requirements.txt` (bắt buộc loại trừ `.venv/` và `data/raw/` trong `.gitignore`).
* **Yêu cầu trọng tâm từ Giảng viên:**
  1. Xét **toàn bộ dữ liệu** 8 năm (không cắt bớt phạm vi năm).
  2. Tập trung sâu vào **Bước 4 (Bài toán đặc trưng của Time-Series)**: định nghĩa rõ một biến mục tiêu dự đoán dựa trên các thuộc tính đang xét, **huấn luyện (train) trên 4 năm quá khứ (2009–2012)** và **kiểm thử (test) trên 4 năm tương lai (2013–2016)**, tuyệt đối không xáo trộn ngẫu nhiên (*no random shuffle*).
* **Triết lý triển khai:** Tập trung vào tính chặt chẽ, minh bạch và khả năng giải trình của đường ống 4 bước (*Data Audit & Preprocessing* $\rightarrow$ *EDA & Resampling* $\rightarrow$ *Contrastive Mining* $\rightarrow$ *Time-Series Forecasting & Statistical Verification*). **KHÔNG** dùng các mô hình Học sâu nặng (LSTM, Attention, Transformer).

---

## 2. Bộ câu hỏi định hướng (5W1H)

* **What:** Khai thác dữ liệu chuỗi thời gian đa biến (*Ordered / Multivariate Time-Series*) gồm 14 biến số liên tục về khí tượng. Đầu ra gồm bảng kiểm toán lỗi cảm biến, nhật ký tiền xử lý, thống kê đa chu kỳ, phân cụm chế độ thời tiết đối chứng, phát hiện thời tiết cực đoan, mô hình dự báo nhiệt độ 24 giờ tới và bộ kiểm định thống kê.
* **Why:** Bộ dữ liệu thực tế chứa đầy đủ 5 vấn đề kinh điển của dữ liệu cảm biến ngoài trời (lỗi `-9999.0`, trùng/đứt quãng mốc giờ, đa cộng tuyến mạnh, chênh lệch thang đo hàng trăm lần, biến góc tuần hoàn $0^\circ\text{–}360^\circ$), giúp chứng minh rõ giá trị của tiền xử lý và quy trình kiểm chứng thời gian.
* **When:** Toàn bộ 8 năm từ `01/01/2009` đến `31/12/2016`. Mốc chia cứng theo trục thời gian tại `01/01/2013 00:00:00`: **Tập Huấn luyện (2009–2012)** và **Tập Kiểm thử độc lập (2013–2016)** để chống rò rỉ dữ liệu (*data leakage*) và tránh **Nghịch lý Rhine**.
* **Where:** Trạm khí tượng Viện Max Planck về Sinh địa hóa tại thành phố Jena, Đức (khí hậu ôn đới 4 mùa rõ rệt).
* **Which:**
  * *Tiền xử lý:* Thay lỗi gió âm (`-9999.0`) bằng `NaN`, khử mốc thời gian trùng, tái lấy mẫu (*Resampling*) 10 phút $\rightarrow$ 1 giờ kết hợp nội suy tuyến tính, đổi hướng gió `wd (deg)` sang vector gió ($W_x, W_y$), lọc cột đa cộng tuyến ($|r| > 0.98$), chuẩn hóa `StandardScaler` (riêng bước dự báo bắt buộc `fit` scaler chỉ trên tập train 2009–2012).
  * *EDA & Lấy mẫu:* So sánh 3 mức phân giải (`10 phút` vs `1 giờ` vs `1 ngày`) qua `Mean`, `Median`, `Trimmed Mean (5%)`, `Std`, `P25–P99`; trực quan hóa chu kỳ 24h và chu kỳ 365 ngày.
  * *Khai phá đối chứng:* Chạy **K-Means** ($K = 4$ chế độ thời tiết) trên 2 bản *(Thô chưa làm sạch/chưa chuẩn hóa vs Đã làm sạch/chuẩn hóa)*; phát hiện thời tiết cực đoan bằng Z-score / IQR theo từng mùa.
  * *Dự báo & Kiểm chứng:* Dự đoán nhiệt độ `T (degC)` sau 24 giờ ($t + 24\text{h}$) bằng mô hình cơ sở (**Persistence Baseline**), **Ridge Regression** và **HistGradientBoostingRegressor**; đo `MAE`, `RMSE`, $R^2$ trên 2013–2016. Kết hợp kiểm định **Kruskal-Wallis / Mann-Whitney U + hiệu chỉnh Bonferroni** ($\alpha_{\text{bonf}} = 0.05 / m$) và kiểm chứng độ ổn định cụm qua 2 giai đoạn.
* **How:** Cài đặt gọn nhẹ trong đúng **2 script Python** ở `src/` (tổng $< 450$ dòng code), sinh cố định **5 bảng CSV** và **4 biểu đồ PNG 300 DPI**, kèm 1 script kiểm thử nhanh `tests/smoke_test.py` để nghiệm thu tự động.

---

## 3. Cấu trúc thư mục chuẩn

```text
jena-climate-data-mining/
├── PROJECT_SPEC.md                        # Đặc tả kỹ thuật gốc (file này)
├── README.md                              # Hướng dẫn cài đặt .venv, chạy pipeline & smoke test
├── AI_usage.md                            # Nhật ký minh bạch việc sử dụng AI
├── requirements.txt                       # Danh sách thư viện Python cho .venv
├── .gitignore                             # Chặn .venv/, data/raw/ và file tạm lên GitHub
├── docs/
│   ├── Ke_Hoach_Do_An_Jena_Climate.docx
│   └── Phan_Cong_Cong_Viec_Jena_Climate-v3.xlsx
├── data/
│   ├── raw/
│   │   └── jena_climate_2009_2016.csv     # File gốc từ Kaggle (không push lên GitHub)
│   └── processed/
│       └── jena_hourly_clean.parquet      # Dữ liệu sạch theo giờ sau Script 1
├── src/
│   ├── 01_audit_clean_eda.py              # Bước 1 & 2 (<= 220 dòng)
│   └── 02_mining_and_verify.py            # Bước 3 & 4 (<= 220 dòng)
├── tests/
│   └── smoke_test.py                      # Kiểm thử nhanh đầu ra & sanity check số liệu (<= 80 dòng)
└── outputs/
    ├── tables/                            # Đúng 5 file CSV (xem Mục 5)
    └── figures/                           # Đúng 4 file PNG 300 DPI (xem Mục 5)
```

---

## 4. Đặc tả chi tiết từng giai đoạn Pipeline & Kiểm thử

### Script 1: `src/01_audit_clean_eda.py` (Tối đa \~220 dòng)

1. **Đọc & Kiểm kê toàn bộ dữ liệu gốc (*Data Audit*):**

   * Đọc `data/raw/jena_climate_2009_2016.csv` (toàn bộ 420.551 dòng).
   * Chuyển `Date Time` sang kiểu `datetime` theo định dạng `%d.%m.%Y %H:%M:%S`.
   * Thống kê cho từng cột: kiểu dữ liệu, số lượng `NaN`, giá trị `Min`, `Max`, `Mean`, `Median`, số dòng chứa lỗi cảm biến (`wv (m/s) < 0`, `max. wv (m/s) < 0`), tổng số mốc `Date Time` bị trùng lặp và số khe thời gian đứt quãng (khoảng cách giữa 2 dòng liên tiếp $> 10$ phút).
   * Xuất bảng kiểm toán ra `outputs/tables/01_data_audit.csv`.

2. **Tiền xử lý chuỗi thời gian có giải trình (*Preprocessing Log*):**

   * Thực hiện tuần tự các bước và ghi nhận chi tiết *(Bước | Vấn đề | Quyết định xử lý | Số dòng/giá trị ảnh hưởng | Kích thước sau bước)* vào `outputs/tables/02_preprocessing_log.csv`:
     * **Bước 2.1:** Sắp xếp tăng dần theo `Date Time`.
     * **Bước 2.2:** Thay toàn bộ giá trị `wv (m/s) < 0` và `max. wv (m/s) < 0` (lỗi `-9999.0`) thành `NaN`.
     * **Bước 2.3:** Khử mốc thời gian trùng lặp (`groupby('Date Time').mean()`).
     * **Bước 2.4:** Tái lấy mẫu (*Resampling*) từ 10 phút sang **1 giờ (`1h`)** bằng trung bình, sau đó áp dụng **nội suy tuyến tính (`interpolate(method='time')`)** để điền các khe khuyết ngắn mà không làm đứt gãy trục thời gian.
     * **Bước 2.5:** Biến đổi biến tuần hoàn góc `wd (deg)` thành 2 thành phần vector gió trực giao:

       $$
       W_x = wv \cdot \cos\left(wd \cdot \frac{\pi}{180}\right), \quad W_y = wv \cdot \sin\left(wd \cdot \frac{\pi}{180}\right)
       $$
     * **Bước 2.6:** Kiểm tra đa cộng tuyến bằng ma trận tương quan Pearson; ghi nhận các cặp có $|r| > 0.98$ (`Tpot (K)`, `VPact`, `sh`, `H2OC`...) và định nghĩa rõ danh sách 7 đặc trưng đại diện độc lập dùng cho khai phá: `['p (mbar)', 'T (degC)', 'rh (%)', 'VPdef (mbar)', 'wv (m/s)', 'Wx', 'Wy']`.
   * **Bắt buộc cài `assert` tự kiểm chứng:**
     * Không còn giá trị `NaN` nào trong bảng sạch.
     * `min(wv (m/s)) >= 0` và `min(max. wv (m/s)) >= 0`.
     * Chỉ mục thời gian tăng dần nghiêm ngặt (`index.is_monotonic_increasing`) và không trùng lặp (`index.is_unique`).
   * Lưu dữ liệu sạch ra `data/processed/jena_hourly_clean.parquet`.

3. **Thử nghiệm tần suất lấy mẫu & Khám phá đa chu kỳ (*EDA*):**

   * So sánh 3 mức độ phân giải thời gian: **10 phút (sau khi đổi `-9999` sang `NaN`)**, **1 giờ (`1h`)**, và **1 ngày (`1D`)** cho 4 biến chính (`T (degC)`, `p (mbar)`, `rh (%)`, `wv (m/s)`).
   * Tính các chỉ số: `Count`, `Mean`, `Median`, `Trimmed Mean (5%)`, `Std`, `P25`, `P50`, `P75`, `P95`, `P99`. Xuất ra `outputs/tables/03_summary_stats.csv`.
   * Vẽ biểu đồ `outputs/figures/01_seasonality_and_corr.png` (300 DPI) gồm 3 khung:
     * Khung 1: Bản đồ nhiệt tương quan (*Correlation Heatmap*) của 14 biến khí tượng gốc.
     * Khung 2: Chu kỳ ngày 24 giờ (nhiệt độ `T` và độ ẩm `rh` trung bình theo giờ trong ngày 0–23h).
     * Khung 3: Chu kỳ mùa 365 ngày (nhiệt độ `T` trung bình theo tháng 1–12 qua 8 năm).

---

### Script 2: `src/02_mining_and_verify.py` (Tối đa \~220 dòng)

1. **Thực nghiệm đối chứng Phân cụm chế độ thời tiết (*Before vs After Cleaning*):**

   * Chạy **K-Means** ($K = 4$, `random_state=42`, `n_init=10`) trên 2 phiên bản:
     * *(A) Dữ liệu thô chưa làm sạch & chưa chuẩn hóa:* lấy trực tiếp dữ liệu gốc (còn `-9999.0` và đơn vị gốc `p ~ 990`, `rho ~ 1300`, `wv ~ 2`).
     * *(B) Dữ liệu sạch đã chuẩn hóa Z-score:* chạy trên 7 đặc trưng đại diện của `jena_hourly_clean.parquet`.
   * So sánh `Silhouette Score` (tính trên mẫu con cố định `sample_size=10000, random_state=42` để chạy nhanh), tỷ lệ phân bố số dòng vào 4 cụm và tâm cụm trung bình của `T (degC)`, `p (mbar)`, `rh (%)`, `wv (m/s)`.
   * Xuất bảng so sánh ra `outputs/tables/04_before_after_mining.csv`.
   * Vẽ biểu đồ `outputs/figures/02_kmeans_before_after.png` (300 DPI) so sánh trực quan phân bố 4 cụm trên mặt phẳng (`T (degC)` vs `p (mbar)` hoặc `rh (%)`) giữa hai phiên bản.

2. **Phát hiện thời tiết cực đoan theo mùa (*Seasonal Anomaly Detection*):**

   * Chia dữ liệu sạch theo 4 mùa (Xuân: tháng 3–5, Hạ: 6–8, Thu: 9–11, Đông: 12–2).
   * Trong từng mùa, tính **Seasonal Z-score** cho `T (degC)`, `p (mbar)` và `wv (m/s)`; đánh dấu bất thường khi $|Z| > 3.0$ (rét đậm/nắng nóng bất thường so với chính mùa đó, hoặc áp thấp bão gió mạnh).
   * Vẽ biểu đồ `outputs/figures/03_weather_anomalies.png` (300 DPI) thể hiện chuỗi nhiệt độ và áp suất 8 năm kèm các điểm bất thường nổi bật.

3. **Bài toán Dự báo chuỗi thời gian (Trọng tâm theo góp ý Giảng viên):**

   * **Định nghĩa mục tiêu:** Dự đoán nhiệt độ không khí **24 giờ tới** ($y_t = T_{t+24\text{h}}$) từ trạng thái khí tượng tại thời điểm $t$ và quá khứ gần.
   * **Tạo đặc trưng dự báo (*Feature Engineering*):**
     * Biến hiện tại tại $t$: `p (mbar)`, `T (degC)`, `rh (%)`, `VPdef (mbar)`, `wv (m/s)`, `Wx`, `Wy`.
     * Biến trễ (*Lag features*): `T_lag1` ($t-1\text{h}$), `T_lag24` ($t-24\text{h}$), `T_lag48` ($t-48\text{h}$), `T_diff24` ($T_t - T_{t-24\text{h}}$), `p_diff24` ($p_t - p_{t-24\text{h}}$).
     * Biến chu kỳ thời gian: `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`.
   * **Chia tập nghiêm ngặt theo mốc 2013 (Cấm xáo trộn):**
     * **Train:** `2009-01-01` đến `2012-12-31 23:00:00`.
     * **Test:** `2013-01-01 00:00:00` đến `2016-12-31`.
     * *Chống Data Leakage:* `StandardScaler` chỉ được `fit` trên tập Train (2009–2012), sau đó `transform` sang tập Test (2013–2016).
   * **Huấn luyện & Đánh giá 3 mô hình gọn nhẹ trên tập Test (2013–2016):**
     1. **Persistence Baseline:** $\hat{T}_{t+24\text{h}} = T_t$ (giả sử nhiệt độ ngày mai bằng hôm nay).
     2. **Ridge Regression** (`alpha=1.0`): mô hình tuyến tính chuẩn hóa.
     3. **HistGradientBoostingRegressor** (`max_iter=150, random_state=42`): mô hình cây tăng cường tốc độ cao, phi tuyến.
   * Tính các chỉ số trên tập Test 2013–2016: `MAE (°C)`, `RMSE (°C)`, và $R^2$.

4. **Kiểm định ý nghĩa thống kê & Độ ổn định 2 giai đoạn (*Verification*):**

   * **Kiểm định sự khác biệt giữa 4 chế độ thời tiết:** Chạy **Kruskal-Wallis H-test** trên 4 biến (`T`, `p`, `rh`, `wv`) và kiểm định cặp **Mann-Whitney U** kèm **hiệu chỉnh Bonferroni** ($\alpha_{\text{bonf}} = 0.05 / m$).
   * **Kiểm chứng độ ổn định cụm (Tránh *Rhine Paradox*):** Huấn luyện K-Means ($K=4$) trên tập 2009–2012, sau đó gán nhãn cho tập 2013–2016; so sánh tỷ lệ phần trăm từng cụm giữa 2 giai đoạn.
   * Tổng hợp toàn bộ kết quả Dự báo (`MAE`, `RMSE`, $R^2$), Kiểm định thống kê (`stat`, `p_value`, `pass_bonferroni`) và Độ ổn định cụm vào `outputs/tables/05_forecast_and_verify.csv`.
   * Vẽ biểu đồ `outputs/figures/04_temporal_forecast.png` (300 DPI) gồm 2 khung:
     * Khung 1: So sánh nhiệt độ thực tế vs nhiệt độ dự báo (trích đoạn 14 ngày hoặc 1 tháng trong tập Test 2013–2016) kèm giá trị `MAE`/`RMSE`.
     * Khung 2: Biểu đồ cột so sánh tỷ lệ phân bố 4 chế độ thời tiết giữa giai đoạn 2009–2012 và 2013–2016.

---

### Smoke Test: `tests/smoke_test.py` (Tối đa \~80 dòng, chạy ở Giai đoạn 4)

Chạy độc lập bằng lệnh `python tests/smoke_test.py` sau khi hoàn tất 2 script trong `src/` để kiểm tra nhanh toàn bộ đầu ra và chất lượng số liệu:

1. **Kiểm tra sự tồn tại & dung lượng tệp:** Xác nhận tồn tại đầy đủ `data/processed/jena_hourly_clean.parquet`, 5 tệp CSV trong `outputs/tables/` và 4 tệp PNG trong `outputs/figures/`, tất cả đều có kích thước $> 0$ byte.
2. **Kiểm tra chất lượng tập dữ liệu sạch:** Đọc `jena_hourly_clean.parquet` và kiểm tra:
   * Không còn bất kỳ giá trị `NaN` hoặc `inf` nào.
   * `wv (m/s) >= 0` và `max. wv (m/s) >= 0`.
   * Chỉ mục thời gian tăng dần nghiêm ngặt, không trùng lặp, bao phủ đủ 2 giai đoạn `2009–2012` và `2013–2016`.
3. **Sanity check số liệu kết quả:**
   * Tất cả 5 bảng CSV đều không rỗng và không chứa lỗi `inf`.
   * Trong `05_forecast_and_verify.csv`: `MAE > 0`, `RMSE >= MAE`, $R^2 \le 1$, và toàn bộ $p\text{-value} \in [0, 1]$.
   * In tóm tắt trạng thái `PASS` / `FAIL` rõ ràng ra màn hình console.

---

## 5. Danh mục đầu ra cố định (Không tự tạo thêm)

* **5 bảng CSV (`outputs/tables/`):**
  1. `01_data_audit.csv`
  2. `02_preprocessing_log.csv`
  3. `03_summary_stats.csv`
  4. `04_before_after_mining.csv`
  5. `05_forecast_and_verify.csv`
* **4 biểu đồ PNG 300 DPI (`outputs/figures/`):**
  1. `01_seasonality_and_corr.png`
  2. `02_kmeans_before_after.png`
  3. `03_weather_anomalies.png`
  4. `04_temporal_forecast.png`

---

## 6. CÁC QUY TẮC CỨNG CHỐNG OVER-ENGINEERING (AGENT GUARDRAILS)

1. **GIỚI HẠN ĐỘ DÀI CODE:** Mỗi file trong `src/` **KHÔNG vượt quá 220 dòng code** (tổng 2 file trong `src/` **dưới 450 dòng**). Tệp `tests/smoke_test.py` tách riêng và giữ gọn **dưới 80 dòng**. Viết code thẳng mạch bằng `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`; **CẤM** tạo class, custom logging framework, argparse cầu kỳ hay tách nhiều file helper.
2. **CẤM xáo trộn thời gian & rò rỉ dữ liệu:** Tuyệt đối không dùng `train_test_split(..., shuffle=True)` trên chuỗi thời gian; bắt buộc chia cứng tại mốc `2013-01-01` và chỉ `fit` scaler trên tập 2009–2012.
3. **CẤM dùng Deep Learning:** Không cài đặt TensorFlow, PyTorch, LSTM, GRU hay Transformer. Giữ đúng 3 mô hình dự báo gọn nhẹ (`Persistence Baseline`, `Ridge Regression`, `HistGradientBoostingRegressor`) để chạy nhanh trên CPU trong vài giây và dễ giải trình khi vấn đáp.
4. **CHẠY THẬT & XÁC MINH THẬT:** Sau khi viết code, bắt buộc chạy thực tế cả 2 script trong `src/` rồi chạy `python tests/smoke_test.py` để xác nhận toàn bộ đầu ra đạt `PASS` và không có lỗi font tiếng Việt/chồng chữ trên biểu đồ.
5. **TÀI LIỆU ĐỒNG BỘ:** Cập nhật `requirements.txt`, `README.md` và `AI_usage.md` bằng số liệu thật trích xuất từ `outputs/tables/`.