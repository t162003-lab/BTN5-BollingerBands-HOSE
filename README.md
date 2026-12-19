# BTN5 — Backtest & Tối ưu chiến lược Bollinger Bands (HOSE 2020–2023)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/t162003-lab/BTN5-BollingerBands-HOSE/blob/main/BTN5_BollingerBands.ipynb)

Notebook phân tích định lượng (Quant Research) thay thế chiến lược SMA giao cắt bằng **Bollinger Bands** trên dữ liệu cổ phiếu HOSE giai đoạn 2020–2023. Bám sát 12 bước thiết kế thực nghiệm, tự động tải dữ liệu nén từ repository này (không cần upload file CSV thủ công khi chạy trên Google Colab).

## Thành phần repository
- `BTN5_BollingerBands.ipynb`: Notebook hoàn chỉnh 12 bước (cấu hình tập trung, kiểm thử chống look-ahead bias, tối ưu Hyperopt TPE, Walk-Forward Optimization, kiểm chứng chéo 5 mã HOSE, xuất biểu đồ PNG & Excel).
- `data/HOSE_2020_2023.csv.gz`: Dữ liệu lịch sử giá HOSE 2020–2023 nén lossless (99 cổ phiếu + chỉ số `VNINDEX`, 1000 phiên/mã).

## Cách chạy nhanh
1. Bấm nút **Open In Colab** ở trên (hoặc tải duy nhất file `BTN5_BollingerBands.ipynb` mở trên Google Colab).
2. Chọn `Runtime → Run all`. Notebook sẽ tự động tải `data/HOSE_2020_2023.csv.gz` từ GitHub.
3. Muốn đổi mã cổ phiếu chính: sửa biến `TICKER` ở **Bước 2.3**.
