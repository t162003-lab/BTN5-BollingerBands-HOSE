# BTN5 — Backtest & Tối ưu chiến lược Bollinger Bands (HOSE 2020–2023)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t162003-lab/BTN5-BollingerBands-HOSE/blob/main/BTN5_BollingerBands.ipynb)

Notebook phân tích định lượng (Quant Research) thay thế chiến lược SMA giao cắt bằng **Bollinger Bands (BB)** trên dữ liệu lịch sử cổ phiếu HOSE giai đoạn 2020–2023. Bám sát 12 bước thiết kế thực nghiệm, **tự động tải dữ liệu nén từ repository này** (chỉ cần gửi duy nhất 1 file `.ipynb`, không bắt buộc upload kèm file CSV khi chạy trên Google Colab).

## Thành phần repository
- `BTN5_BollingerBands.ipynb`: Notebook hoàn chỉnh 12 bước đã chạy sẵn output & biểu đồ (tự tải dữ liệu từ GitHub, kiểm thử chống look-ahead bias, tối ưu Hyperopt TPE, Walk-Forward Optimization, đối chứng 5 mã HOSE, xuất 10 biểu đồ PNG & file Excel 17 sheet).
- `data/HOSE_2020_2023.csv.gz`: Dữ liệu lịch sử giá HOSE 2020–2023 nén lossless (`2.35 MB` / `7.95 MB` gốc, `99` cổ phiếu + chỉ số `VNINDEX` tách riêng, `1000` phiên/mã).

## Cách chạy nhanh (Zero-Upload)
1. Bấm nút **Open In Colab** ở trên (hoặc tải duy nhất file `BTN5_BollingerBands.ipynb` mở trên Google Colab).
2. Chọn `Runtime → Run all`. Notebook sẽ tự động tải `data/HOSE_2020_2023.csv.gz` từ GitHub (có fallback sang upload thủ công nếu mất mạng).
3. Muốn đổi mã cổ phiếu chính: sửa biến `TICKER` ở **Bước 2.3**.

## Các nâng cấp chính so với bản đầu
1. **Khắc phục lỗi Warm-up Alignment Bias (COVID-19):** Chừa 60 phiên đầu năm 2020 làm vùng warm-up chung (`TRAIN_PERIOD = 2020-04-03 → 2021-12-31`), đảm bảo cả 3 kỳ (`Training`, `Validation`, `Testing`) đều đủ 60 phiên warm-up thay vì để `bb_window = 58` vô tình "ngủ đông" né đáy COVID-19 (`2020-03-31`).
2. **Nâng ý nghĩa thống kê & cải tiến chọn vùng ổn định (*plateau*):** Tăng `MIN_TRADES = 6`, `MIN_TRADES_VALID = 2`, `WFO_MIN_TRADES = 3`, `WFO_TEST_BARS = 126` (~6 tháng); chọn tham số trên Validation theo điểm ổn định `0.5 × Validation + 0.5 × TB lân cận ±1 bước` để né đỉnh nhọn đơn lẻ (*isolated spike*).
3. **Vá lỗi kỹ thuật:** Tách `VNINDEX` khỏi danh sách cổ phiếu, đồng bộ công thức Drawdown trên biểu đồ với bảng thống kê, truyền tường minh `cash`, `commission`, `finalize_trades`, `strat` qua tham số hàm.
4. **Nâng cấp Visualization & Kiểm chứng đa mã:** Thêm đường `BB mặc định (20/2)` vào Hình 03 (`03_equity_drawdown.png`), thêm biểu đồ ổn định tham số WFO (`06b_wfo_param_stability.png`), nhận xét Quant động dưới từng hình, và đối chứng 5 mã HOSE đại diện (`ACB, FPT, VNM, HPG, SSI` — Hình 09).

## Tóm tắt kết quả thực tế (`ACB`, phí `0.15%/chiều`, khớp mở cửa `t+1`)
- Tham số tốt nhất Training: `{'bb_window': 10, 'bb_std': 2.0}`
- Tham số chọn qua Validation (ưu tiên vùng ổn định *plateau*): **`{'bb_window': 24, 'bb_std': 1.25}`**

| Kỳ đánh giá | BB tối ưu (`24/1.25`) Return | BB tối ưu Sharpe | BB tối ưu MaxDD | BB mặc định (`20/2`) Return | Buy & Hold Return | Buy & Hold MaxDD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Training (`2020-04-03 → 2021-12-31`) | `+77.03%` | `2.319` | `-4.60%` | `+37.58%` | `+192.38%` | `-18.30%` |
| Validation (`2022`) | `+0.62%` | `0.158` | `-28.99%` | `-8.46%` | `-20.68%` | `-38.80%` |
| Testing (`2023`, 4 lệnh) | **`+15.94%`** | **`1.761`** | **`-5.88%`** | `+6.33%` | `+25.68%` | `-13.52%` |
| WFO ngoài mẫu (`2021-04 → 2023-12`, 6 fold) | **`+16.53%`** | `0.394` | **`-21.09%`** | — | `+31.65%` | `-42.35%` |

## Đối chứng đa mã trên HOSE (Validation 2022 & Testing 2023)
| Mã | Tham số chọn | Valid 2022 BB Opt | Valid 2022 B&H | Test 2023 BB Opt | Test 2023 BB(`20/2`) | Test 2023 B&H | Test 2023 MaxDD (BB / B&H) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ACB` | `24/1.25` | `+0.62%` | `-20.68%` | `+15.94%` | `+6.33%` | `+25.68%` | `-5.88%` / `-13.52%` |
| `FPT` | `20/1.75` | `+3.26%` | `+0.45%` | `+6.79%` | `+9.68%` | `+40.98%` | `-14.43%` / `-16.16%` |
| `VNM` | `10/1.5` | `+14.47%` | `-6.30%` | `-11.22%` | `-14.30%` | `-10.63%` | `-17.48%` / `-19.44%` |
| `HPG` | `14/2` | `-37.16%` | `-49.28%` | `+14.68%` | `+13.39%` | `+44.76%` | `-14.28%` / `-21.38%` |
| `SSI` | `16/1.5` | `-42.75%` | `-63.15%` | `+10.52%` | `+3.63%` | `+79.88%` | `-24.26%` / `-29.36%` |

- **Testing 2023 (ngoài mẫu thật):** **Buy & Hold thắng BB tối ưu về lợi nhuận ở cả 5/5 mã** (TB B&H `+36.13%` vs BB tối ưu `+7.34%` vs BB mặc định `+3.74%`). Tuy nhiên, BB tối ưu vượt BB mặc định `(20/2)` ở **4/5 mã** và **giảm Max Drawdown so với Buy & Hold ở cả 5/5 mã**.
- **Validation 2022 (kỳ chọn tham số, không phải ngoài mẫu thuần):** BB tối ưu ít lỗ hơn B&H ở `5/5` mã chủ yếu nhờ tỷ lệ nắm giữ tiền mặt cao trong thị trường giảm; ngay trên năm này, BB mặc định `(20/2)` vẫn có lợi nhuận cao hơn BB tối ưu ở `3/5` mã (`FPT, VNM, HPG`).
