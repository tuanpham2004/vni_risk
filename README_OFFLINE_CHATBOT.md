# VNI_Risk – Offline Research Assistant

## Các file cần thêm

Copy các file/folder trong patch vào thư mục `VNI_Risk` hiện tại:

- `src/assistant_knowledge.py`: kho kiến thức được biên soạn từ luận văn, có trích dẫn mục/trang.
- `src/assistant_tools.py`: công cụ đọc market data, model scores, DM results, VaR backtests và chạy inference/VaR bằng hàm sẵn có của project.
- `src/assistant.py`: chuẩn hóa câu hỏi, định tuyến ý định, tìm kiến thức và gọi công cụ.
- `pages/8_Assistant.py`: giao diện Streamlit Chat UI, lưu lịch sử trong `st.session_state`.
- `tests/test_assistant_offline.py`: kiểm thử logic offline và đọc artifacts.

## Tích hợp menu

Mở `app.py`, thêm dòng này vào `pages = [...]`:

```python
st.Page("pages/8_Assistant.py", title="Trợ lý nghiên cứu", icon=":material/chat:"),
```

Không cần thêm thư viện mới ngoài các package hiện có trong `requirements.txt`.

## Chạy

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Test

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_assistant_offline.py -q
```

## Chức năng

- Hỏi đáp về luận văn: GK, Fiszeder, GARCH/APARCH/FIAPARCH, LSTM/GRU, Hybrid, lambda, MSE/MAE, DM, VaR, Kupiec, Christoffersen, kết luận, hạn chế và hướng nghiên cứu.
- Truy xuất kết quả thật từ `results/model_scores.csv`, `results/dm_results.csv`, `results/var_backtest.csv`.
- Truy xuất dữ liệu thị trường local từ `data/market_data.csv` + `data/updates/vnindex_updates.csv`.
- Có thể gọi `PredictionEngine` và `forecast_var_table` để trả lời câu hỏi dự báo T+1/VaR hiện tại. Model chỉ load khi người dùng hỏi, không load nặng khi mở trang chat.

## Giới hạn cần biết

Đây là chatbot offline dạng rule-based/knowledge retrieval + Python tools, không phải LLM, không phải RAG vector search và không tự học từ hội thoại. Nội dung kiến thức được biên soạn từ luận văn `K224141704_Pham_Huynh_Minh_Tuan.docx`; các bảng kết quả được đọc động từ artifacts hiện có. Nếu luận văn hoặc CSV thay đổi, cần cập nhật knowledge entries hoặc artifacts tương ứng.

Chatbot không gọi Internet, không cần OpenAI API key và không phải công cụ khuyến nghị mua/bán cổ phiếu.
