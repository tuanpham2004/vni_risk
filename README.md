# VNI Risk — VN-Index Volatility & Risk Dashboard

Ứng dụng Python + Streamlit được dựng từ artifacts của notebook `KLTN_PHMT.ipynb` và source project VN-Index đã cung cấp.

## 1. Project làm gì?

- Hiển thị dữ liệu VN-Index và biểu đồ OHLCV.
- Đọc 8 mô hình: GARCH, APARCH, FIAPARCH, LSTM, GRU, GRU-APARCH, GRU-GARCH, GRU-FIAPARCH.
- Dự báo daily sigma T+1 bằng các artifacts đã huấn luyện.
- Hiển thị lịch sử dự báo trên tập Test và kết quả MSE/MAE, VaR backtesting, Diebold-Mariano.
- Cập nhật phiên VN-Index mới qua VNDirect DChart API; kiểm tra dữ liệu trùng/overlap trước khi lưu.

**Không huấn luyện lại model khi chạy app hoặc cập nhật giá.** Ứng dụng chỉ inference bằng model và scaler đã lưu.

## 2. Yêu cầu

Bộ dữ liệu trong bản project được đóng gói có dữ liệu gốc đến 31/12/2025 và file cập nhật đi kèm đến 27/11/2026. Đây là dữ liệu có sẵn trong ZIP nguồn, không phải kết quả gọi API live trong lúc tạo project.

- Windows 10/11 64-bit.
- Python 3.13 64-bit (khuyến nghị để khớp môi trường source project).
- VS Code.
- Kết nối Internet khi cài thư viện và khi cập nhật dữ liệu.

## 3. Chạy lần đầu trong VS Code

1. Giải nén folder project.
2. Mở VS Code → File → Open Folder → chọn `VNI_Risk`.
3. Mở Terminal trong VS Code và chạy:

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Khởi động Streamlit:

   ```powershell
   streamlit run app.py
   ```

5. Trình duyệt mở `http://localhost:8501`.

Nếu PowerShell chặn activate script, không cần activate; có thể chạy trực tiếp:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 4. Cập nhật giá thủ công

- Mở ứng dụng Streamlit.
- Nhấn `Cập nhật giá VN-Index` ở sidebar.
- Ứng dụng gọi VNDirect DChart API, lấy dữ liệu ngày, bỏ phiên chưa kết thúc trước 15:30 giờ Việt Nam, kiểm tra overlap Close với dữ liệu đã có, chuẩn hóa OHLCV.
- Dữ liệu mới được lưu tại `data/updates/vnindex_updates.csv`.
- `data/market_data.csv` không bị ghi đè.
- Trước khi lưu, ứng dụng chạy forecast sanity check bằng các model đã lưu.

Có thể chạy cập nhật từ Terminal:

```powershell
.\.venv\Scripts\python.exe scripts\update_prices.py
```

Không khuyến nghị dùng `--no-forecast-check` trong vận hành bình thường.

## 5. Cập nhật tự động theo lịch Windows

Sau khi cài thư viện, mở PowerShell tại thư mục project và chạy:

```powershell
.\scripts\register_task.ps1
```

Task Scheduler sẽ tạo tác vụ 16:45 từ thứ Hai đến thứ Sáu (giờ Việt Nam). Máy tính cần bật, có mạng và tài khoản Windows có quyền chạy task. Nếu máy tắt tại giờ đó, `StartWhenAvailable` cho phép Windows chạy bù khi có thể.

Xóa lịch tự động:

```powershell
.\scripts\remove_task.ps1
```

Lịch này chạy độc lập với cửa sổ Streamlit. Khi file CSV thay đổi, mở lại trang hoặc tải lại ứng dụng để đọc dữ liệu mới.

## 6. Cấu trúc thư mục

```text
VNI_Risk/
├── app.py                     # Entry point Streamlit và điều hướng
├── config.py                  # Đường dẫn project
├── requirements.txt           # Thư viện Python
├── data/
│   ├── market_data.csv        # Dataset nghiên cứu gốc, không chỉnh sửa
│   └── updates/
│       └── vnindex_updates.csv# Các phiên mới nối tiếp
├── models/                    # Keras weights, scaler và tham số
├── results/                   # Kết quả đã xuất từ notebook
├── src/
│   ├── prediction.py          # Inference engine copy từ source project
│   ├── market_updates.py      # Fetch, harmonize, validate, append
│   ├── data_loader.py         # Đọc và ghép dữ liệu
│   ├── evaluation.py          # Đọc các artifacts đánh giá
│   ├── risk.py                # Tính VaR dự báo
│   ├── assistant.py           # Router và điều phối chatbot Offline
│   ├── assistant_knowledge.py # Kho kiến thức từ luận văn
│   ├── assistant_tools.py     # Công cụ đọc dữ liệu, inference và VaR
│   └── ui.py                  # Cache, load model, sidebar update
├── pages/                    # 8 trang Streamlit, gồm 8_Assistant.py
└── scripts/                  # CLI update và Windows Task Scheduler
```

## 7. Artifacts và nguyên lý nghiên cứu được giữ lại

`models/model_config.json` khai báo 8 đặc trưng, lookback 60, Fiszeder scale, target numeric scale, min sigma, các mốc split và tên mô hình. `feature_scaler.pkl`, `econometric_params.csv`, `residual_params.csv`, `lambda_params.csv` và 5 file `.keras` được sao chép từ project ZIP đã cung cấp.

Ba mô hình kinh tế lượng GARCH/APARCH/FIAPARCH không có file `.keras`; chúng được tính từ tham số đã lưu. Hai mô hình DL cơ sở và ba GRU-Hybrid có file Keras.

Các điểm được giữ theo notebook/source:

- `sigma_target = fiszeder_scale * sigma_gk`.
- Tám features và lookback 60.
- StandardScaler đã fit trên Train, không fit lại trong app.
- GARCH/APARCH/FIAPARCH dùng tham số đã lưu.
- LSTM/GRU/Hybrid dùng file `.keras` đã lưu.
- Hybrid = baseline sigma + lambda × residual GRU, sau đó chặn tại min_sigma.
- VaR dùng rolling mean 60 phiên và quantile phân phối chuẩn.

## 8. Nguồn cập nhật giá và giới hạn

`feature_scaler.pkl` được lưu theo scikit-learn 1.6.1; vì vậy requirements cố định đúng phiên bản này để tránh cảnh báo/khác biệt khi giải nén scaler.

Code dùng endpoint công khai không chính thức của VNDirect:

`https://dchart-api.vndirect.com.vn/dchart/history`

Tham số: `resolution=D`, `symbol=VNINDEX`, `from`, `to` (Unix timestamp). Không có API key trong source code hiện tại. Endpoint không được xem là API chính thức có cam kết ổn định; nếu nhà cung cấp thay đổi, cập nhật sẽ báo lỗi và không ghi dữ liệu mới.

Cách harmonize đi theo project nguồn: Open = previous Close; High/Low được điều chỉnh để bao phủ Open/Close; Volume làm tròn bội số 10.000. Đây là quy ước dataset của project, không phải Open lấy trực tiếp từ trường Open của VNDirect.

## 9. Điều chưa làm

- Không train lại model.
- Không thay đổi train/validation/test split.
- Không triển khai public hosting.
- Không xác minh dữ liệu API live trong lúc tạo project.

Đây là ứng dụng chạy local trên VS Code; khi cần public web có thể triển khai Streamlit Community Cloud hoặc máy chủ riêng ở một giai đoạn sau.

## 10. Bản giao diện tổng hợp theo `vnindex-main`

Bản Streamlit này đã được cập nhật lớp trình bày để gần hơn với cấu trúc và ngôn ngữ thiết kế của project `vnindex-main`: sidebar charcoal, nền paper/cream, card viền mảnh và biểu đồ tối giản.

- **Tổng quan:** KPI riêng cho Low/High để tránh cắt số; biểu đồ chỉ hiển thị VN-Index; có khung 1T/3T/6T/1N/Tất cả.
- **Thị trường:** các biểu đồ Close, Volume, Log Return và Sigma_Target dùng chung bộ lọc thời gian và đồng bộ crosshair/khung nhìn.
- **Dự báo T+1:** so sánh 8 mô hình bằng ECharts và có biểu đồ lịch sử dự báo 60 cutoff gần nhất bằng Lightweight Charts.
- **Dự báo lịch sử:** toàn bộ tập Test được nạp vào biểu đồ Sigma_Target và các mô hình; bộ lọc bảng không cắt dữ liệu chart.
- **Quản trị rủi ro:** biểu đồ lợi suất thực tế/ngưỡng VaR và chuỗi Hybrid dùng Lightweight Charts; tỷ lệ vi phạm dùng ECharts; Confidence hiển thị 95%/99%.
- **Đánh giá mô hình:** MSE/MAE dùng ECharts; bảng DM vẫn đọc trực tiếp artifact của Notebook.

Các thay đổi này chỉ tác động phần UI/hiển thị. Dữ liệu, scaler, mô hình và nguyên lý inference/cập nhật giá được giữ nguyên. Xem `FINAL_VERSION.txt` để có lệnh cài đặt và chạy nhanh.

## UI refresh integrated in this build

This complete `VNI_Risk` build already includes the refreshed Streamlit UI files.
Do not apply a separate UI patch on top of this version. The Overview page renders
only the VN-Index close series with selectable periods; its volatility KPIs are
calculated separately through `make_features`. The Market page shows synchronized
close, volume, log-return and `Sigma_Target` charts. The Risk page displays VaR
confidence as 95% and 99% while preserving fractional values in the exported CSV.


## Biểu đồ và tương tác

- Các biểu đồ chuỗi thời gian sử dụng **TradingView Lightweight Charts** cùng thư viện `tvchart.js` được đóng gói từ project `vnindex-main`.
- Cuộn chuột để zoom, kéo trong vùng biểu đồ để pan, kéo trục giá để thay đổi tỷ lệ, nhấp đúp để khôi phục vùng nhìn; có nút đặt lại và tải PNG.
- Trang Tổng quan nạp toàn bộ lịch sử 2010–nay và fit toàn bộ dữ liệu khi mở trang; toolbar có 1T/3T/6T/1N/Tất cả.
- Trang Thị trường gửi toàn bộ lịch sử vào cả bốn biểu đồ (Close, Volume, Log Return, Sigma_Target). Bộ chọn 3T/6T/1N/3N/Tất cả chỉ thay đổi vùng nhìn và KPI, không loại bỏ dữ liệu cũ khỏi chart. Mặc định 1N giống project gốc; chọn **Tất cả** để fit 2010–nay.
- Các biểu đồ so sánh dạng cột dùng Apache ECharts với palette và theme trung tính theo `vnindex-main`.
- Confidence trên bảng VaR hiển thị bằng chuỗi `95%` và `99%`; bảng CSV gốc vẫn giữ tỷ lệ số 0.95 và 0.99.
- Chữ tiếng Việt được chuẩn hóa Unicode NFC; tiêu đề và KPI dùng font sans-serif có chữ số tabular để tránh lỗi dấu và lệch cột.


## Tương thích Streamlit Components

Project dùng `streamlit.components.v1.html()` để nhúng Lightweight Charts và ECharts. API HTML component tích hợp sẵn của Streamlit không nhận tham số `key`; vì vậy các wrapper biểu đồ giữ tham số `key` ở cấp project để không phải sửa mọi trang gọi hàm, nhưng không truyền tham số này xuống `components.html()`. Điều này tránh lỗi `IframeMixin._html() got an unexpected keyword argument 'key'` trên các trang có biểu đồ.

## 11. Trợ lý nghiên cứu Offline

Project tích hợp trang **Trợ lý nghiên cứu** (`pages/8_Assistant.py`). Chatbot không dùng LLM, không gọi OpenAI và không cần API key. Nó kết hợp ba phần:

- `src/assistant_knowledge.py`: kho kiến thức được biên soạn từ luận văn, gồm GK/Fiszeder, feature/lookback, GARCH/APARCH/FIAPARCH, LSTM/GRU, Hybrid/λ, MSE/MAE, DM, VaR và các kết quả/hạn chế nghiên cứu.
- `src/assistant.py`: chuẩn hóa câu hỏi tiếng Việt, nhận diện intent, truy xuất nội dung phù hợp và tạo câu trả lời kèm nguồn.
- `src/assistant_tools.py`: đọc `results/*.csv`, đọc dữ liệu thị trường đã ghép, gọi `PredictionEngine` khi được hỏi dự báo và dùng `forecast_var_table()` để tính VaR. Model được nạp lazy khi người dùng hỏi forecast/VaR; không train lại.

Trang chat lưu lịch sử trong `st.session_state` của phiên Streamlit. Chatbot chỉ trả lời những chủ đề đã có trong kho kiến thức hoặc công cụ đã lập trình; khi không tìm thấy nội dung phù hợp, nó sẽ nói rõ thay vì tự suy diễn. Các câu hỏi về giá mới nhất dùng dữ liệu cục bộ đã lưu, không phải dữ liệu realtime. Cập nhật VN-Index vẫn cần Internet, nhưng phần hỏi đáp Offline không cần Internet.

Các câu hỏi thử: “Giải thích Fiszeder”, “Mô hình nào có MSE thấp nhất trên Test?”, “DM test kết luận gì về Hybrid và GRU?”, “Sigma T+1 của GRU là bao nhiêu?”, “Tính VaR 99% của GRU-FIAPARCH với vốn 500 triệu”.
