# VNI_Risk --- VN-Index Volatility & Risk Analytics

Ứng dụng phân tích biến động (volatility) và quản trị rủi ro cho
VN-Index, xây dựng bằng **Python + Streamlit**. Ứng dụng sử dụng dữ liệu
OHLCV, các mô hình kinh tế lượng và Deep Learning đã được huấn luyện,
các artifacts nghiên cứu đã lưu, cùng trợ lý nghiên cứu ở hai chế độ
Offline và AI Beta.

> **Phạm vi:** ứng dụng thực hiện inference từ model artifacts có sẵn;
> không huấn luyện lại mô hình khi khởi chạy hoặc cập nhật dữ liệu. Kết
> quả là công cụ nghiên cứu/tham khảo, không phải khuyến nghị đầu tư.

## Mục lục

-   [Tính năng](#tính-năng)
-   [Các trang trong ứng dụng](#các-trang-trong-ứng-dụng)
-   [Kiến trúc project](#kiến-trúc-project)
-   [Mô hình và artifacts](#mô-hình-và-artifacts)
-   [Yêu cầu môi trường](#yêu-cầu-môi-trường)
-   [Cài đặt và chạy local trên
    Windows](#cài-đặt-và-chạy-local-trên-windows)
-   [Cấu hình AI Assistant](#cấu-hình-ai-assistant)
-   [Triển khai Streamlit Community
    Cloud](#triển-khai-streamlit-community-cloud)
-   [Cập nhật dữ liệu VN-Index](#cập-nhật-dữ-liệu-vn-index)
-   [Kiểm thử](#kiểm-thử)
-   [Quy trình cập nhật website](#quy-trình-cập-nhật-website)
-   [Lưu ý bảo mật và giới hạn](#lưu-ý-bảo-mật-và-giới-hạn)

## Tính năng

-   Hiển thị dữ liệu VN-Index và các chuỗi OHLCV/đặc trưng thị trường.
-   So sánh dự báo daily volatility (sigma) T+1 từ 8 mô hình.
-   Hiển thị dự báo lịch sử trên tập Test và kết quả đánh giá mô hình.
-   Trình bày kết quả kiểm định Diebold--Mariano (DM) và backtesting VaR
    từ artifacts.
-   Tính toán và hiển thị VaR theo các mức tin cậy được hỗ trợ.
-   Cập nhật các phiên VN-Index mới vào file cập nhật riêng, không ghi
    đè dataset nghiên cứu gốc.
-   Trợ lý nghiên cứu có chế độ Offline và AI Beta dùng Cloudflare
    Workers AI.
-   Biểu đồ tương tác sử dụng Apache ECharts và TradingView Lightweight
    Charts.

## Các trang trong ứng dụng

Điều hướng được khai báo tại `app.py`; các trang được đặt trong
`pages/`.

  -------------------------------------------------------------------------------
  File                            Trang                   Nội dung chính
  ------------------------------- ----------------------- -----------------------
  `pages/1_Overview.py`           Tổng quan               Các chỉ số tổng quan và
                                                          diễn biến VN-Index

  `pages/2_Market.py`             Thị trường              Close, Volume, Log
                                                          Return và
                                                          Sigma/volatility

  `pages/3_Methodology.py`        Phương pháp             Mô tả dữ liệu, đặc
                                                          trưng và phương pháp
                                                          nghiên cứu

  `pages/4_Forecast.py`           Dự báo T+1              So sánh dự báo sigma
                                                          của 8 mô hình

  `pages/5_Historical.py`         Dự báo lịch sử          Đối chiếu chuỗi dự báo
                                                          trên tập Test

  `pages/6_Risk_Management.py`    Quản trị rủi ro         VaR, ngưỡng rủi ro và
                                                          kết quả backtesting

  `pages/7_Model_Evaluation.py`   Đánh giá mô hình        MSE/MAE và kết quả DM

  `pages/8_Assistant.py`          Trợ lý nghiên cứu       Hỏi đáp Offline hoặc AI
                                                          Beta
  -------------------------------------------------------------------------------

## Kiến trúc project

``` text
VNI_Risk/
├── .devcontainer/
│   └── devcontainer.json       # Cấu hình môi trường VS Code Dev Containers
├── .streamlit/
│   └── config.toml             # Cấu hình giao diện/hành vi Streamlit
├── assets/
│   ├── echarts.min.js          # Apache ECharts bundle
│   ├── lightweight-charts.js   # TradingView Lightweight Charts bundle
│   ├── vnindex_tvchart.js      # Lớp tích hợp/tùy chỉnh biểu đồ VN-Index
│   └── licenses/               # Giấy phép các thư viện JavaScript đi kèm
├── data/
│   ├── market_data.csv         # Dataset nghiên cứu gốc
│   └── updates/
│       └── vnindex_updates.csv # Các phiên mới được nối thêm
├── models/
│   ├── *.keras                 # Các mạng LSTM/GRU và GRU-Hybrid
│   ├── feature_scaler.pkl      # Scaler đã fit trên tập Train
│   ├── econometric_params.csv  # Tham số GARCH/APARCH/FIAPARCH
│   ├── residual_params.csv     # Thống kê residual cho Hybrid
│   ├── lambda_params.csv       # Hệ số lambda cho Hybrid
│   └── model_config.json       # Features, lookback và cấu hình inference
├── pages/                      # Tám trang Streamlit
├── results/
│   ├── model_scores.csv        # Bảng điểm mô hình
│   ├── dm_results.csv          # Kết quả DM/Holm đã xuất
│   ├── test_predictions.csv    # Dự báo và giá trị thực trên Test
│   └── var_backtest.csv        # Kết quả backtesting VaR
├── scripts/
│   ├── update_prices.py        # Chạy cập nhật giá từ terminal
│   ├── scheduled_update.py     # Entry point cho tác vụ cập nhật theo lịch
│   ├── register_task.ps1       # Đăng ký Windows Task Scheduler
│   ├── remove_task.ps1         # Gỡ Windows Task Scheduler
│   └── test_cloudflare_worker.py # Kiểm tra kết nối Worker
├── src/
│   ├── assistant.py            # Trợ lý Offline: nhận diện intent và truy xuất kiến thức
│   ├── assistant_cloudflare.py  # Chuẩn bị context và gọi Cloudflare Worker
│   ├── assistant_knowledge.py   # Kho kiến thức nghiên cứu được biên soạn
│   ├── assistant_tools.py       # Công cụ đọc dữ liệu, artifacts, forecast và VaR
│   ├── chart_components.py      # Tạo/nhúng biểu đồ tương tác
│   ├── data_loader.py           # Đọc và ghép lịch sử dữ liệu
│   ├── evaluation.py            # Đọc kết quả đánh giá
│   ├── forecast_history.py      # Xử lý lịch sử dự báo
│   ├── market_updates.py        # Tải, chuẩn hóa, kiểm tra và lưu phiên mới
│   ├── prediction.py             # Feature engineering và PredictionEngine
│   ├── risk.py                   # Hàm tính toán/chuẩn hóa bảng VaR
│   ├── ui.py                     # Sidebar, cache và tiện ích UI
│   └── ui_components.py          # Style và thành phần giao diện dùng chung
├── tests/                       # Regression/unit tests
├── .gitignore                   # Loại trừ secrets, virtualenv, cache...
├── app.py                       # Entry point và điều hướng Streamlit
├── config.py                    # Đường dẫn và cấu hình môi trường/Secrets
├── requirements.txt             # Dependencies Python
├── run_vni_risk.ps1             # Chạy ứng dụng local trên Windows
├── FINAL_VERSION.txt            # Ghi chú build/phiên bản
└── README.md                    # Tài liệu project
```

### Vai trò các module quan trọng

-   `app.py`: cấu hình trang Streamlit, nạp style/sidebar và đăng ký các
    trang.
-   `config.py`: xác định đường dẫn dữ liệu/model/results; đọc biến cấu
    hình từ environment hoặc Streamlit Secrets. File `.env` chỉ dùng cho
    local.
-   `src/data_loader.py`: đọc dữ liệu gốc và dữ liệu cập nhật để tạo
    lịch sử hợp nhất.
-   `src/prediction.py`: chuẩn hóa dữ liệu, tạo features, chạy các mô
    hình kinh tế lượng/DL và trả dự báo sigma.
-   `src/market_updates.py`: lấy dữ liệu từ nguồn bên ngoài, loại bỏ
    phiên chưa hoàn tất, đối chiếu dữ liệu overlap, chuẩn hóa rồi nối
    vào file updates.
-   `src/risk.py`: tạo bảng VaR và chuỗi VaR lịch sử.
-   `src/evaluation.py`, `src/forecast_history.py`: đọc/chuẩn bị
    artifacts đánh giá và lịch sử dự báo.
-   `src/chart_components.py`, `src/ui.py`, `src/ui_components.py`:
    thành phần biểu đồ, sidebar, cache và giao diện dùng chung.
-   `src/assistant.py`: chế độ Offline dạng deterministic/rule-based
    retrieval và Python tools; không phải LLM.
-   `src/assistant_cloudflare.py`: chọn dữ liệu/ngữ cảnh nghiên cứu từ
    Python rồi gửi đến Worker để Cloudflare Workers AI diễn giải ở chế
    độ AI Beta.
-   `src/assistant_knowledge.py`: các mục kiến thức được biên soạn từ
    nội dung nghiên cứu.
-   `src/assistant_tools.py`: các thao tác đọc dữ liệu, kết quả mô hình,
    chạy inference và tính VaR phục vụ Assistant.

## Mô hình và artifacts

Ứng dụng cung cấp 8 mô hình trong cấu hình dự báo:

1.  GARCH
2.  APARCH
3.  FIAPARCH
4.  LSTM
5.  GRU
6.  GRU-APARCH
7.  GRU-GARCH
8.  GRU-FIAPARCH

Trong repository có 5 file mạng Keras: `LSTM.keras`, `GRU.keras`,
`GRU_APARCH.keras`, `GRU_GARCH.keras`, `GRU_FIAPARCH.keras`. Các mô hình
GARCH/APARCH/FIAPARCH được tính từ tham số đã lưu trong
`models/econometric_params.csv`, không phải mỗi mô hình đều có file
`.keras`.

Các artifacts khác: - `feature_scaler.pkl`: scaler đặc trưng đã fit;
không fit lại khi chạy ứng dụng. - `model_config.json`: cấu hình
features, lookback, scale và các tham số inference. -
`residual_params.csv`, `lambda_params.csv`: thông tin hiệu chỉnh
residual và lambda cho các mô hình Hybrid.

Prediction engine nạp các artifacts này để inference. Ứng dụng không
thực hiện training.

## Yêu cầu môi trường

-   Windows 10/11 64-bit nếu chạy local theo hướng dẫn PowerShell.
-   Python 3.13 64-bit là phiên bản đã dùng trong môi trường phát triển
    local của project.
-   VS Code (khuyến nghị).
-   Kết nối Internet để cài package, gọi AI Beta hoặc cập nhật dữ liệu
    thị trường.

Streamlit Community Cloud được cấu hình riêng phiên bản Python 3.12
trong lần triển khai hiện tại. Khi thay đổi phiên bản Python trên Cloud,
cần bảo đảm các package trong `requirements.txt` cài đặt được ở phiên
bản đó.

## Cài đặt và chạy local trên Windows

Mở PowerShell tại thư mục project:

``` powershell
cd C:\VNI_Risk
```

Tạo virtual environment (nếu chưa có):

``` powershell
py -3.13 -m venv .venv
```

Cài dependencies:

``` powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Chạy ứng dụng:

``` powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Mở địa chỉ local mà Streamlit hiển thị, mặc định là
`http://localhost:8501`.

Có thể dùng script:

``` powershell
.\run_vni_risk.ps1
```

Script trên yêu cầu virtual environment `.venv` đã được tạo và cài
dependencies. Nếu PowerShell không cho chạy script, dùng trực tiếp lệnh
`python.exe -m streamlit` ở trên.

## Cấu hình AI Assistant

Trang `8_Assistant.py` có hai chế độ:

### Offline

-   Chạy bằng Python và artifacts local.
-   Dùng `assistant_knowledge.py`, `assistant.py` và
    `assistant_tools.py`.
-   Không gọi LLM bên ngoài và không cần Cloudflare token.
-   Nội dung trả lời bị giới hạn bởi kho kiến thức và các công cụ đã lập
    trình; không phải chatbot có khả năng tự học.

### AI Beta --- Cloudflare Workers AI

-   Python chuẩn bị context nghiên cứu và bằng chứng liên quan.
-   `assistant_cloudflare.py` gửi câu hỏi/context tới Cloudflare Worker;
    Worker chuyển tiếp tới Cloudflare Workers AI.
-   Người dùng phải đánh dấu đồng ý gửi câu hỏi, lịch sử hội thoại và
    context liên quan trước khi gửi yêu cầu AI Beta.
-   Cần cấu hình hai biến:

``` text
CLOUDFLARE_WORKER_URL
CLOUDFLARE_WORKER_TOKEN
```

Local: tạo file `.env` ở thư mục gốc (không commit file này):

``` dotenv
CLOUDFLARE_WORKER_URL=https://YOUR-WORKER.workers.dev
CLOUDFLARE_WORKER_TOKEN=YOUR_SECRET_TOKEN
```

Cloud: vào Streamlit Community Cloud → app → Settings → Secrets và khai
báo theo TOML:

``` toml
CLOUDFLARE_WORKER_URL = "https://YOUR-WORKER.workers.dev"
CLOUDFLARE_WORKER_TOKEN = "YOUR_SECRET_TOKEN"
```

Thay placeholder bằng URL/token thực tế của Worker đang sử dụng. Không
đưa token thật vào README, source code, ảnh chụp công khai hoặc GitHub.
Không gửi token trong issue/log công khai.

## Triển khai Streamlit Community Cloud

Repository GitHub hiện dùng branch `main`, entry point `app.py`.

1.  Đẩy project lên GitHub.
2.  Đăng nhập [Streamlit Community Cloud](https://share.streamlit.io/)
    bằng GitHub.
3.  Chọn **Create app**.
4.  Chọn repository `tuanpham2004/vni_risk`, branch `main`, main file
    path `app.py`.
5.  Trong Advanced settings, chọn Python 3.12 như cấu hình deploy hiện
    tại.
6.  Thêm hai biến Cloudflare vào mục Secrets theo TOML ở phần [Cấu hình
    AI Assistant](#cấu-hình-ai-assistant).
7.  Nhấn Deploy và theo dõi App logs nếu quá trình build/startup thất
    bại.

Ứng dụng hiện được cấu hình với địa chỉ:

`https://tuanpham2004vnindex.streamlit.app`

Nếu đổi App URL trên Streamlit Cloud, cập nhật lại địa chỉ này trong tài
liệu.

Khi có commit mới trên branch `main`, Streamlit Community Cloud sẽ phát
hiện thay đổi và triển khai lại ứng dụng. Thay đổi Secrets được quản lý
trong Settings → Secrets, không commit vào Git.

## Cập nhật dữ liệu VN-Index

Ứng dụng giữ hai nguồn dữ liệu local:

-   `data/market_data.csv`: dữ liệu nghiên cứu gốc.
-   `data/updates/vnindex_updates.csv`: các phiên mới được nối thêm.

Chức năng cập nhật dùng endpoint VNDirect DChart công khai:

`https://dchart-api.vndirect.com.vn/dchart/history`

Đây là endpoint công khai không chính thức; tính sẵn sàng/định dạng phản
hồi có thể thay đổi. Code hiện tại: - Yêu cầu dữ liệu daily của mã
`VNINDEX`. - Loại bỏ bar của ngày hiện tại trước 15:30 giờ Việt Nam. -
Đối chiếu giá Close của các ngày overlap với lịch sử hiện có. - Chuẩn
hóa OHLCV theo quy ước của project. - Chỉ ghi các phiên mới vào
`vnindex_updates.csv`; không ghi đè `market_data.csv`. - Có thể chạy
forecast sanity check trước khi lưu khi được gọi từ luồng ứng dụng.

### Cập nhật từ giao diện

Mở sidebar và chọn nút **Cập nhật giá VN-Index** (nếu chức năng này được
bật trong phiên chạy).

### Cập nhật từ PowerShell

``` powershell
.\.venv\Scripts\python.exe scripts\update_prices.py
```

Không dùng tùy chọn bỏ qua forecast check trong vận hành bình thường nếu
không hiểu rõ tác động.

### Lên lịch trên Windows

Đăng ký tác vụ:

``` powershell
.\scripts\register_task.ps1
```

Gỡ tác vụ:

``` powershell
.\scripts\remove_task.ps1
```

Tác vụ Windows chỉ chạy khi máy Windows và Task Scheduler đáp ứng điều
kiện chạy; nó không phải lịch chạy trên Streamlit Community Cloud. Muốn
cập nhật tự động khi deploy cloud cần thiết kế một scheduler/cloud job
riêng.

## Kiểm thử

Cài dependencies trước, sau đó tại thư mục gốc chạy:

``` powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Chạy riêng một nhóm test:

``` powershell
.\.venv\Scripts\python.exe -m pytest tests\test_chart_history.py -q
```

Test giúp phát hiện hồi quy khi sửa logic, giao diện hoặc artifacts. Nên
chạy test local trước khi push lên GitHub.

## Quy trình cập nhật website

Sau khi chỉnh sửa code tại local:

``` powershell
cd C:\VNI_Risk
.\.venv\Scripts\python.exe -m pytest -q
git status
git add .
git commit -m "Describe your changes"
git push origin main
```

-   Chạy test và kiểm tra `git status` trước khi commit.
-   Đọc danh sách file được stage; không commit `.env`, token, `.venv`
    hoặc file secrets.
-   Push lên `main` sẽ kích hoạt Streamlit Cloud deploy lại.
-   Nếu thay đổi dependencies, cập nhật `requirements.txt`; Cloud sẽ cài
    lại môi trường.
-   Nếu thay đổi cấu hình Cloudflare, sửa Secrets trong Streamlit Cloud
    thay vì sửa token trong source.

## Lưu ý bảo mật và giới hạn

-   Không commit `.env`, `.streamlit/secrets.toml`, token hoặc thông tin
    xác thực.
-   `.gitignore` đã được dùng để loại trừ môi trường ảo, cache và
    secrets; tuy nhiên nếu một secret từng được commit trước đó, cần xóa
    khỏi Git history và rotate token, không chỉ thêm vào `.gitignore`.
-   Không đưa thông tin tài khoản/portfolio nhạy cảm vào AI Beta nếu
    không muốn gửi context đó tới dịch vụ bên ngoài.
-   AI Beta gửi câu hỏi, lịch sử hội thoại và context nghiên cứu liên
    quan tới Cloudflare Workers AI sau khi người dùng đồng ý.
-   Dữ liệu VNDirect có thể thay đổi hoặc endpoint có thể ngừng hoạt
    động; cần kiểm tra dữ liệu mới trước khi sử dụng trong phân tích.
-   Forecast và VaR phụ thuộc dữ liệu, artifacts, giả định phân phối và
    cấu hình mô hình đã lưu. Không diễn giải VaR là mức lỗ tối đa được
    bảo đảm.
-   Ứng dụng không phải hệ thống giao dịch, không tự đặt lệnh và không
    đưa ra khuyến nghị mua/bán.
-   File `.keras`, `.pkl`, CSV và JSON trong `models/`, `data/`,
    `results/` là artifacts đầu vào quan trọng; không xóa nếu chưa xác
    nhận mọi nơi sử dụng đã được thay thế.

## License và acknowledgements

Các thư viện JavaScript được đóng gói trong `assets/` có file giấy phép
tương ứng trong `assets/licenses/`. Khi phân phối project, giữ lại các
file license này và tuân thủ điều khoản của từng thư viện.

------------------------------------------------------------------------

**Repository:**
[tuanpham2004/vni_risk](https://github.com/tuanpham2004/vni_risk)\
**Live app:**
[tuanpham2004vnindex.streamlit.app](https://tuanpham2004vnindex.streamlit.app)
