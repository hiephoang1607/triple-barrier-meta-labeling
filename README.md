# Triple-Barrier Labeling, Meta-Labeling & kiểm định overfitting

Pipeline machine learning cho giao dịch cổ phiếu theo sách *Advances in Financial Machine Learning* (López de Prado): gán nhãn triple-barrier, meta-labeling, rồi kiểm tra xem kết quả backtest có đáng tin không bằng purged CV, CPCV và PBO. Làm trên AAPL, sau đó mở rộng sang 30 mã Dow Jones.

**Kết luận: chiến lược không thắng mua và giữ.** Giá trị chính của dự án là quy trình kiểm định cho thấy một backtest đẹp (Sharpe 0,63 khi phát triển) không giữ được trên dữ liệu mới (0,29).

![Sharpe của 36 path CPCV](figures/step19/01_phan_phoi_sharpe.png)

## Kết quả chính

### AAPL, sau phí 5 bps mỗi chiều

| | Sharpe chiến lược | Sharpe mua và giữ | Max drawdown chiến lược |
| --- | ---: | ---: | ---: |
| Phát triển 2012–2022, một path | 0,63 | 0,88 | 17,6% |
| Phát triển 2012–2022, trung vị 36 path CPCV | 0,47 | 0,88 | 18,3% |
| **Out-of-sample 2023–2025** | **0,29** | **1,11** | **14,4%** |

- Out-of-sample: lợi nhuận +5,7% với 214 lệnh, mua và giữ +112,7%. Khoảng tin cậy 95% của Sharpe là [−0,85; 1,43].
- Không path nào trong 36 path CPCV có Sharpe bằng hoặc cao hơn mua và giữ.
- **PBO trung vị 50,8%** (mục tiêu dưới 5%): chọn cấu hình tốt nhất trên train gần như không giúp gì trên test.

### Meta-labeling

| | Precision | Accuracy | ROC-AUC |
| --- | ---: | ---: | ---: |
| Phát triển (OOF), chỉ primary | 37,9% | 37,9% | 0,486 |
| Phát triển (OOF), thêm meta | 40,5% | 48,0% | 0,546 |
| Out-of-sample, chỉ primary | 37,2% | 37,2% | 0,575 |
| Out-of-sample, thêm meta | 39,7% | 46,0% | 0,608 |

Meta-model loại 28,6% lệnh sai trên tập phát triển và 21,3% trên dữ liệu out-of-sample.

### Mở rộng sang 30 mã Dow Jones (2012–2022)

- Chạy riêng từng mã: 9/30 mã có Sharpe trung vị dương, chỉ IBM thắng mua và giữ.
- Danh mục 30 mã: Sharpe tăng từ −0,58 lên 0,13 sau các bước cải tiến, vẫn thấp hơn mua và giữ (0,84).
- Đặt size lệnh: không cách nào trong 6 cách đạt mục tiêu tăng PnL 25–40% so với size cố định 1% ở cùng mức rủi ro.

![Hành trình cải tiến danh mục 30 mã](figures/step39/01_hanh_trinh_cai_tien.png)

<details>
<summary>Đường vốn out-of-sample và PBO theo path</summary>

![Đường vốn 2023-2025](figures/step11/01_duong_von.png)

![PBO theo path](figures/step19/04_pbo_theo_path.png)

</details>

## Phương pháp

```mermaid
flowchart LR
    A[Giá ngày] --> B[Volatility Yang-Zhang]
    B --> C[Sự kiện CUSUM]
    C --> D[Nhãn triple-barrier]
    D --> E[Trọng số mẫu]
    E --> F[564 đặc trưng, chọn 40]
    F --> G[Primary model: RF + XGBoost]
    G --> H[Meta-model: XGBoost]
    H --> I[Backtest có phí]
    I --> J[CPCV, PBO, DSR]
```

| Thành phần | Thiết lập |
| --- | --- |
| Rào | Chốt lời 2σ, cắt lỗ 1σ, tối đa 20 phiên; σ là volatility Yang-Zhang |
| Nhãn | 1.324 sự kiện CUSUM trên AAPL, 2012–2025 |
| Đặc trưng | Chỉ báo kỹ thuật, fractional differentiation, SADF, bối cảnh SPY và VIX |
| Chọn đặc trưng | Phân cụm ONC, MDI, MDA và SFI; lặp lại trong từng fold |
| Kiểm định chéo | Purged K-Fold 5 fold, embargo 20 phiên |
| CPCV | 120 lần chia, 36 path, có purge và embargo 1 phiên |
| PBO | CSCV với 24 cấu hình |
| Chi phí | Phí 2 bps và trượt giá 3 bps mỗi chiều |

**Chống rò rỉ dữ liệu:** Bước 12 chạy 5 bài kiểm tra (hoán vị nhãn, trễ đặc trưng 1 phiên, bỏ đặc trưng mạnh nhất, chồng lấn train/test, scaler chỉ fit trên train) và qua cả 5.

## Cài đặt

Cần Python 3.11 trở lên (đã chạy thử trên 3.13).

```bash
git clone https://github.com/hiephoang1607/triple-barrier-meta-labeling.git
cd triple-barrier-meta-labeling
pip install -r requirements.txt
```

## Cách chạy

**Xem dashboard** (đọc kết quả đã lưu, không huấn luyện lại):

```bash
streamlit run app/streamlit_app.py
```

Repo không kèm dữ liệu giá, cần chạy pipeline để tự tải trước.
Dashboard có 5 trang: tổng quan, triple barrier và meta-labeling, CPCV và PBO, 30 mã Dow Jones, đặt size. Mọi biểu đồ dừng ở cuối năm 2022.

**Chạy một bước:**

```bash
python steps/step04_label_triple_barrier.py
python steps/step04_label_triple_barrier.py --plots-only   # chỉ vẽ lại biểu đồ (Bước 1 đến 12)
```

**Chạy test:**

```bash
python -m pytest tests
```

Lưu ý trước khi chạy lại:

- Kết quả đã lưu sẵn, không cần chạy lại từ Bước 1.
- Repo không chứa bảng đặc trưng của 30 mã vì quá nặng. Chạy `step21_build_dow30_datasets.py` một lần trước Bước 22, 23 và 35 đến 38.
- Chạy lại Bước 1 đến 6 làm đặc trưng AAPL đổi nhẹ, khi đó Bước 14 và 15 sẽ huấn luyện lại từ đầu.
- Bước 9 đến 12 dùng dữ liệu 2023–2025 đang khóa; không chạy lại khi chưa có chủ đích.

## Cấu trúc thư mục

```
├── app/       Dashboard Streamlit
├── configs/   Mọi tham số, trong config.yaml
├── data/      Giá gốc và kết quả đã lưu
├── figures/   Biểu đồ theo từng bước (figures/stepNN)
├── models/    Primary model và meta-model đã huấn luyện
├── src/       Code dùng chung, không chạy trực tiếp
├── steps/     39 bước, mỗi bước một file
└── tests/     Test
```

## Danh sách 39 bước

<details>
<summary><b>Bước 1–12: dữ liệu và mô hình gốc trên AAPL</b></summary>

| Bước | File | Việc làm |
| --- | --- | --- |
| 1 | `step01_download_data.py` | Tải giá AAPL và làm sạch |
| 2 | `step02_compute_volatility.py` | Tính volatility Yang-Zhang |
| 3 | `step03_sample_cusum_events.py` | Lấy sự kiện bằng bộ lọc CUSUM |
| 4 | `step04_label_triple_barrier.py` | Gán nhãn triple-barrier |
| 5 | `step05_compute_sample_weights.py` | Tính độ trùng lặp và trọng số mẫu |
| 6 | `step06_build_features.py` | Tạo hơn 500 đặc trưng |
| 7 | `step07_select_features.py` | Chọn đặc trưng |
| 8 | `step08_train_primary_model.py` | Huấn luyện primary model |
| 9 | `step09_purged_cv_lock_oos.py` | Purged K-Fold, khóa dữ liệu 2023–2025 |
| 10 | `step10_meta_labeling_bet_sizing.py` | Meta-labeling và bet sizing |
| 11 | `step11_backtest_oos.py` | Backtest trên 2023–2025 |
| 12 | `step12_audit_leakage.py` | Kiểm tra rò rỉ dữ liệu |

</details>

<details>
<summary><b>Bước 13–19 và 33: kiểm định bằng CPCV và CSCV</b></summary>

| Bước | File | Việc làm |
| --- | --- | --- |
| 13 | `step13_check_cpcv_splits.py` | Kiểm tra bộ chia CPCV |
| 14 | `step14_run_cpcv_pilot.py` | CPCV chạy thử: 15 lần chia, 5 path |
| 15 | `step15_run_cpcv_36_paths.py` | CPCV 120 lần chia, 36 path |
| 16 | `step16_backtest_cpcv_paths.py` | Backtest từng path |
| 17 | `step17_measure_pbo_cscv.py` | Đo overfitting bằng CSCV và PBO |
| 18 | `step18_compare_embargo.py` | So embargo 1 phiên với 20 phiên |
| 19 | `step19_report_cpcv.py` | Biểu đồ và số liệu tổng hợp |
| 33 | `step33_check_pbo_win_rate.py` | Đo lại PBO với một tỷ lệ thắng chung (bổ sung cho Bước 17) |

</details>

<details>
<summary><b>Bước 20–24: mở rộng sang 30 mã Dow Jones</b></summary>

| Bước | File | Việc làm |
| --- | --- | --- |
| 20 | `step20_import_dow30_prices.py` | Đưa giá 30 mã về định dạng của dự án |
| 21 | `step21_build_dow30_datasets.py` | Tạo nhãn và đặc trưng cho từng mã |
| 22 | `step22_run_dow30_cpcv_pilot.py` | CPCV chạy thử trên 3 mã |
| 23 | `step23_run_dow30_cpcv.py` | CPCV trên cả 30 mã |
| 24 | `step24_report_dow30.py` | Biểu đồ và số liệu tổng hợp |

</details>

<details>
<summary><b>Bước 25–32: đặt size lệnh</b></summary>

| Bước | File | Việc làm |
| --- | --- | --- |
| 25 | `step25_size_fixed_baseline.py` | Mốc so sánh: size cố định 1% |
| 26 | `step26_size_by_probability.py` | Size theo xác suất meta |
| 27 | `step27_size_budget_ef3m.py` | Size theo budgeting và EF3M |
| 28 | `step28_size_dynamic.py` | Size động theo giá dự báo |
| 29 | `step29_control_sizing_risk.py` | Kiểm soát turnover và drawdown |
| 30 | `step30_compare_sizing_methods.py` | So các cách đặt size với mốc 1% |
| 31 | `step31_size_dow30_tickers.py` | Các cách đặt size trên 30 mã |
| 32 | `step32_report_sizing.py` | Kiểm tra cuối và tổng hợp |

</details>

<details>
<summary><b>Bước 34–39: cải tiến tín hiệu và chiến lược</b></summary>

| Bước | File | Việc làm |
| --- | --- | --- |
| 34 | `step34_check_trend_effect.py` | Tách ảnh hưởng của xu hướng tăng |
| 35 | `step35_train_side_labels.py` | Nhãn riêng cho lệnh mua và bán, nới rào |
| 36 | `step36_train_pooled_dow30.py` | Một mô hình học chung 30 mã |
| 37 | `step37_calibrate_meta_probability.py` | Ngưỡng và hiệu chỉnh xác suất meta |
| 38 | `step38_size_dow30_portfolio.py` | Đặt size cấp danh mục 30 mã |
| 39 | `step39_report_improvements.py` | Tổng hợp, PBO và DSR |

</details>

## Hạn chế

- **Out-of-sample không hoàn toàn "sạch":** kết quả 2023–2025 đã được xem qua 4 phiên bản pipeline trước đó. Các lần thử này được tính vào Deflated Sharpe Ratio (0,015).
- **Out-of-sample ngắn:** chỉ khoảng 3 năm và một mã, nên khoảng tin cậy rất rộng.
- **Kết quả phát triển vẫn có thể lạc quan:** siêu tham số được tune trên toàn bộ giai đoạn 2012–2022, và các path CPCV dùng chung dữ liệu nên không độc lập.
- **Survivorship bias:** 30 mã là danh sách Dow Jones hiện tại.
- **Cải tiến ở Bước 34–39 chưa được kiểm chứng out-of-sample:** chỉ dùng dữ liệu trước 2023.

## Dữ liệu

Giá ngày của AAPL, SPY, VIX và 30 mã Dow Jones lấy từ Yahoo Finance qua [`yfinance`](https://github.com/ranaroussi/yfinance), một thư viện không thuộc Yahoo. Giá 30 mã dùng chung với dự án [dow30-fractal-regime](https://github.com/hiephoang1607/dow30-fractal-regime). Dữ liệu chỉ dùng cho nghiên cứu và học tập cá nhân.

## Tài liệu tham khảo

- Marcos López de Prado, *Advances in Financial Machine Learning*, Wiley, 2018.
- Marcos López de Prado, *Machine Learning for Asset Managers*, Cambridge University Press, 2020.
