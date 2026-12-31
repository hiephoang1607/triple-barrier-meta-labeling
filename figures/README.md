# Biểu đồ kết quả theo từng bước

Mỗi thư mục stepNN chứa biểu đồ của mục 3.N (Phần 3: Dữ liệu, kết quả và phân tích) trong báo cáo tổng hợp.
Biểu đồ được vẽ bởi hàm `plot_step_N()` ở cuối file `steps/stepNN_*.py` (Bước 1 đến 12), chỉ đọc file đầu ra đã lưu trong `data/processed/`.

- Chạy `python steps/stepNN_*.py` : chạy Bước N, xong tự vẽ biểu đồ.
- Chạy `python steps/stepNN_*.py --plots-only` : chỉ vẽ lại biểu đồ, không chạy lại bước.

| Thư mục | Mục báo cáo | Biểu đồ |
|---|---|---|
| step01 | 3.1 Dữ liệu sau làm sạch | giá đóng cửa (log), thay đổi giá theo năm |
| step02 | 3.2 Độ biến động | Yang-Zhang và EWM theo thời gian, đối chiếu từng phiên |
| step03 | 3.3 Sự kiện CUSUM | số sự kiện theo năm và hướng, minh họa năm 2020 |
| step04 | 3.4 Nhãn Triple-Barrier | nhãn theo năm, thời gian giữ lệnh |
| step05 | 3.5 Concurrency và trọng số | số nhãn đồng thời và độ duy nhất, trọng số theo thời gian |
| step06 | 3.6 Đặc trưng | dò bậc d của FFD (ADF và tương quan) |
| step07 | 3.7 Chọn đặc trưng | cơ cấu nhóm trước/sau chọn, độ ổn định theo fold |
| step08 | 3.8 Mô hình sơ cấp | xác suất OOF lớp +1 theo nhãn thật |
| step09 | 3.9 Purged K-Fold và khóa OOS | sơ đồ train/test/purge/embargo, K-Fold thường so với purged |
| step10 | 3.10 Meta-labeling | ảnh hưởng ngưỡng τ, xác suất meta phát triển và OOS |
| step11 | 3.11 Backtest | đường vốn, drawdown, lợi nhuận theo năm, lợi suất lệnh theo chiều |
| step12 | 3.12 Kiểm toán rò rỉ | Sharpe sau từng can thiệp và kết quả 5 bài |
| step19 | Project 14: CPCV và CSCV | phân phối Sharpe và IR của 36 path, hạng trên test của cấu hình tốt nhất trên train (CSCV), PBO theo path |
| step24 | Project 14: Dow 30 | boxplot Sharpe theo mã, chiến lược so với mua và giữ từng mã |
| step30 | Project 13: Bet sizing | mức tăng PnL so với baseline 1% ở cùng lượng vốn và cùng mức rủi ro, chênh lệch Sharpe từng path |
| step31 | Project 13: Dow 30 | chênh lệch Sharpe so với baseline 1% của từng mã, theo cách đặt size |
| step32 | Project 13: Tổng hợp | Sharpe từng path theo cách đặt size, lãi lũy kế cùng mức rủi ro, size và kết quả lệnh, PBO của việc chọn cách đặt size |
| step33 | Project 14: CSCV, phép thử bổ sung | PBO khi mọi lần chia dùng chung một tỷ lệ thắng, so với Bước 17 và với các lượt xáo trộn |
| step34 | Cải tiến TBL: xu hướng | Sharpe của TBL cũ so với chọn ngẫu nhiên |
| step35 | Cải tiến TBL: nhãn và rào | Sharpe và appraisal ratio của 4 cấu hình nhãn riêng từng chiều |
| step36 | Cải tiến TBL: học chung | mô hình học chung 30 mã so với từng mã học riêng |
| step37 | Cải tiến TBL: ngưỡng và xác suất | bốn cách đặt ngưỡng, hiệu chỉnh xác suất meta |
| step38 | Cải tiến TBL: danh mục | đường vốn và drawdown của bốn cách đặt size |
| step39 | Cải tiến TBL: tổng hợp | Sharpe và khoảng tin cậy qua từng bước |

Riêng step19 được vẽ bởi `steps/step19_report_cpcv.py` (mở file rồi bấm Run). Bước này chỉ đọc kết quả đã lưu của Bước 11 và 16-18.
Tương tự, step24 được vẽ bởi `steps/step24_report_dow30.py` và chỉ đọc kết quả đã lưu của Bước 23.
Step30 được vẽ bởi `steps/step30_compare_sizing_methods.py`, chỉ đọc kết quả đã lưu của Bước 15 và 29.
Step31 được vẽ bởi `steps/step31_size_dow30_tickers.py`, dùng các path đã lưu của Bước 23.
Step32 được vẽ bởi `steps/step32_report_sizing.py`, chỉ đọc kết quả đã lưu của Bước 15, 23 và 25-31.
Step33 được vẽ bởi `steps/step33_check_pbo_win_rate.py`, chỉ đọc kết quả đã lưu của Bước 17.
Step34 đến step39 được vẽ bởi `steps/step34_check_trend_effect.py` đến `steps/step39_report_improvements.py`.
