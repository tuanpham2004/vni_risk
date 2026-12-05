VNI_Risk — HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY

1. Giải nén folder VNI_Risk.
2. Mở VS Code → File → Open Folder → chọn folder VNI_Risk.
3. Mở Terminal tại thư mục gốc và tạo môi trường:

   py -3.13 -m venv .venv

4. Cài thư viện:

   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt

5. Khởi động ứng dụng:

   .\.venv\Scripts\python.exe -m streamlit run app.py

6. Mở trình duyệt tại http://localhost:8501.

Cập nhật giá thủ công: nhấn “Cập nhật giá VN-Index” trong sidebar.
Cập nhật tự động: sau khi cài thư viện, chạy scripts\register_task.ps1 trong PowerShell.
Gỡ lịch tự động: chạy scripts\remove_task.ps1.

Lưu ý: dữ liệu nghiên cứu gốc trong data\market_data.csv được giữ nguyên;
những phiên mới được lưu riêng trong data\updates\vnindex_updates.csv.

TRỢ LÝ NGHIÊN CỨU OFFLINE

Sau khi chạy ứng dụng, chọn trang “Trợ lý nghiên cứu” ở sidebar. Chatbot tra cứu kho kiến thức luận văn và artifacts cục bộ; không cần OpenAI API key hoặc Internet để hỏi đáp dữ liệu/kiến thức đã lưu. Khi hỏi dự báo hoặc VaR, chatbot sẽ nạp model artifacts để inference; không huấn luyện lại model.

Ví dụ câu hỏi:
- Giải thích Garman-Klass và Fiszeder.
- Tại sao nghiên cứu dùng Hybrid residual learning?
- Mô hình nào có MSE thấp nhất trên Test?
- Kết quả VaR 95% và 99% như thế nào?
- DM test kết luận gì về Hybrid và GRU?
- Tính VaR 99% của GRU-FIAPARCH với vốn 500 triệu.
