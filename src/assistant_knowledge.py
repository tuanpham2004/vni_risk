"""Curated offline knowledge base based on the user's graduation thesis.

This is a deterministic FAQ/knowledge retrieval layer, not an LLM and not a
vector database. Every entry includes a thesis page/section reference.
"""
from __future__ import annotations

KNOWLEDGE = [
    {
        "id": "overview",
        "title": "Tổng quan đề tài",
        "keywords": ["de tai", "nghien cuu", "luan van", "muc tieu", "noi dung", "tom tat", "abstract", "dong gop"],
        "answer": (
            "Đề tài **Comparing econometric, deep learning, and hybrid models for financial volatility forecasting: "
            "An empirical study of the Vietnamese stock market** so sánh ba nhóm mô hình dự báo volatility của VN-Index: "
            "(1) kinh tế lượng GARCH, APARCH, FIAPARCH; (2) Deep Learning LSTM, GRU; và (3) Hybrid residual-correction. "
            "Ngoài sai số dự báo, nghiên cứu đánh giá khả năng đo lường rủi ro thông qua VaR backtesting ở hai mức đuôi 5% và 1%."
        ),
        "sources": ["Luận văn, Abstract, trang 1", "Mục 1.2, trang 3"],
    },
    {
        "id": "objectives",
        "title": "Mục tiêu và câu hỏi nghiên cứu",
        "keywords": ["cau hoi nghien cuu", "research question", "muc tieu nghien cuu", "objective", "ba cau hoi"],
        "answer": (
            "Nghiên cứu đặt ra ba câu hỏi chính: **(i)** nhóm mô hình nào dự báo volatility tốt nhất ngoài mẫu; "
            "**(ii)** các mẫu phi tuyến mà Deep Learning học từ chỉ báo kỹ thuật có làm giảm sai số residual của mô hình nền kinh tế lượng không; "
            "**(iii)** ưu thế về độ chính xác dự báo volatility có nhất quán với chất lượng backtesting VaR ở các mức tail probability khác nhau không."
        ),
        "sources": ["Luận văn, mục 1.2, trang 3"],
    },
    {
        "id": "data_scope",
        "title": "Đối tượng, phạm vi và dữ liệu",
        "keywords": ["du lieu", "pham vi", "thoi gian", "2010", "2025", "vn index", "vnindex", "observation", "mau nghien cuu"],
        "answer": (
            "Đối tượng nghiên cứu là **độ lệch chuẩn có điều kiện của lợi suất VN-Index**, được đại diện bằng scaled Garman–Klass standard deviation proxy. "
            "Phạm vi trong luận văn là dữ liệu VN-Index theo ngày từ đầu năm 2010 đến hết năm 2025. "
            "Luận văn chia bối cảnh thành các giai đoạn 2010–2015, 2016–2019 và 2020–2025. "
            "Lưu ý: ứng dụng VNI_Risk có thể có thêm các phiên cập nhật sau 2025; phần dữ liệu bổ sung của ứng dụng không làm thay đổi phạm vi mẫu nghiên cứu gốc trong luận văn."
        ),
        "sources": ["Luận văn, mục 1.3, trang 4"],
    },
    {
        "id": "gk",
        "title": "Garman–Klass volatility proxy",
        "keywords": ["garman klass", "gk", "volatility proxy", "range based", "overnight", "ohlc", "open high low close"],
        "answer": (
            "Nghiên cứu dùng một **Garman–Klass mở rộng có thành phần overnight**. Proxy tận dụng OHLC thay vì chỉ dùng lợi suất đóng cửa; "
            "thành phần overnight đo biến động giữa giá mở cửa ngày t và giá đóng cửa ngày t−1. "
            "Mục đích là tạo thước đo volatility tham chiếu ít nhiễu hơn so với chỉ dùng absolute return hoặc squared return. "
            "Proxy này vẫn là thước đo ước lượng, không phải volatility thật quan sát trực tiếp."
        ),
        "sources": ["Luận văn, mục 3.1, trang 7", "Mục 1.1, trang 3"],
    },
    {
        "id": "fiszeder",
        "title": "Hiệu chỉnh thang đo Fiszeder",
        "keywords": ["fiszeder", "scale adjustment", "scaling", "he so k", "he so dieu chinh", "scale", "magnitude"],
        "answer": (
            "Nghiên cứu áp dụng scale adjustment được mô tả bởi Michańków và cộng sự (2023), dựa trên Fiszeder (2005, 2009). "
            "Một hệ số nhân được tính bằng tỷ lệ giữa căn bậc hai mean squared returns và căn bậc hai mean squared của volatility proxy trên **Train**. "
            "Hệ số này được giữ cố định khi áp dụng cho Validation và Test để tránh dùng thông tin tương lai. "
            "Hiệu chỉnh thang đo không loại bỏ measurement error và không chứng minh proxy là ước lượng không chệch của conditional standard deviation."
        ),
        "sources": ["Luận văn, mục 3.2, trang 8", "Mục 1.1, trang 3"],
    },
    {
        "id": "features",
        "title": "Đặc trưng đầu vào và lookback",
        "keywords": ["feature", "features", "dac trung", "lookback", "60 phien", "8 bien", "rsi", "ema", "macd", "bollinger", "stochastic", "volume"],
        "answer": (
            "Mỗi mẫu Deep Learning sử dụng tensor gồm **60 phiên lịch sử × 8 đặc trưng**; toàn bộ đầu vào kết thúc tại t−1 để tránh look-ahead leakage. "
            "Trong cấu hình artifacts hiện tại của VNI_Risk, 8 đặc trưng là: `abs_r`, `EMA20_Distance`, `Hist` (MACD histogram chuẩn hóa), "
            "`DLog_volume`, `RSI14`, `StochK14`, `BB_PctB20` và `BB_Width20`. "
            "Scaler được fit trên Train và được lưu để dùng lại khi inference; không fit lại scaler trên toàn bộ dữ liệu cập nhật."
        ),
        "sources": ["Luận văn, mục 1.3.2, trang 4", "Mục 3.3.4–3.3.5, trang 10–12", "models/model_config.json của VNI_Risk"],
    },
    {
        "id": "garch",
        "title": "GARCH",
        "keywords": ["garch", "garch 1 1", "volatility clustering", "phuong sai co dieu kien"],
        "answer": (
            "GARCH là mô hình kinh tế lượng nền tảng để mô hình hóa phương sai có điều kiện thay đổi theo thời gian. "
            "Nó đưa cả cú sốc bình phương trễ (ARCH effect) và phương sai có điều kiện trễ (GARCH effect) vào phương trình, "
            "nhờ đó mô tả volatility clustering: các giai đoạn biến động lớn thường xuất hiện gần nhau. "
            "Trong luận văn, GARCH là baseline để so sánh với APARCH, FIAPARCH và các mô hình Deep Learning/Hybrid."
        ),
        "sources": ["Luận văn, mục 3.3.1, trang 8–9"],
    },
    {
        "id": "aparch",
        "title": "APARCH",
        "keywords": ["aparch", "asymmetry", "leverage", "power parameter", "delta", "gamma"],
        "answer": (
            "APARCH mở rộng GARCH bằng cách cho phép phản ứng bất đối xứng với cú sốc dương và âm, đồng thời sử dụng lũy thừa volatility linh hoạt δ. "
            "Tham số bất đối xứng γ giúp mô hình phản ánh leverage effect; δ điều khiển power transformation. "
            "Theo luận văn, APARCH có thể trở về GARCH khi δ = 2 và thành phần bất đối xứng bị loại bỏ (γ = 0)."
        ),
        "sources": ["Luận văn, mục 3.3.2, trang 9"],
    },
    {
        "id": "fiaparch",
        "title": "FIAPARCH",
        "keywords": ["fiaparch", "fractional integration", "long memory fiaparch", "bo nho dai", "tham so d", "d trong fiaparch"],
        "answer": (
            "FIAPARCH (Fractionally Integrated APARCH) kết hợp power transformation và bất đối xứng của APARCH với thành phần tích phân phân số. "
            "Tham số d mô tả mức độ phụ thuộc/dai dẳng dài hạn của volatility. Theo đặc tả trình bày trong luận văn, khi d = 0, FIAPARCH trở về APARCH; "
            "các điều kiện rút về GARCH còn cần power và bất đối xứng tương ứng được thu hẹp. Không nhầm d với delta: d là fractional integration, còn delta là power parameter."
        ),
        "sources": ["Luận văn, mục 3.3.3, trang 9–10"],
    },
    {
        "id": "fiaparch_parameters",
        "title": "Các tham số FIAPARCH",
        "keywords": ["tham so fiaparch", "cac tham so fiaparch", "fiaparch parameters", "parameter fiaparch", "omega beta phi d gamma delta fiaparch", "tham so d gamma delta"],
        "answer": (
            "Trong triển khai FIAPARCH của VNI_Risk, cần phân biệt tham số phương trình trung bình và các tham số của bộ lọc volatility. "
            "μ (mu) là tham số trung bình của lợi suất. Sáu tham số trong đặc tả FIAPARCH là: "
            "ω (omega), hằng số/intercept của phương trình power-volatility; β (beta), tham số hồi quy của bộ lọc; "
            "φ (phi), hệ số của nhân tử trễ (1 − φL) trong bộ lọc phân số; d, bậc tích phân phân số mô tả long memory; "
            "γ (gamma), tham số bất đối xứng trong biến đổi cú sốc (|ε| − γε)^δ; và δ (delta), power parameter. "
            "Trong code VNI_Risk, beta, phi và d cùng quyết định dãy trọng số fractional filter; gamma và delta xác định biến đổi cú sốc. "
            "Bộ tham số được lưu trong models/econometric_params.csv; đây là tham số artifacts đã lưu, không phải ước lượng lại khi chatbot trả lời. "
            "Đặc tả FIAPARCH đang triển khai không có tham số ν (nu) của phân phối Student-t."
        ),
        "sources": ["models/econometric_params.csv", "src/prediction.py: econometric_paths()", "Luận văn, mục 3.3.3, trang 9–10"],
    },
    {
        "id": "lstm",
        "title": "LSTM",
        "keywords": ["lstm", "long short term memory", "forget gate", "input gate", "output gate", "cell state"],
        "answer": (
            "LSTM là một kiến trúc recurrent neural network được thiết kế để học phụ thuộc dài hạn và giảm vấn đề vanishing gradients. "
            "Một LSTM unit sử dụng forget gate, input gate, cell state và output gate để kiểm soát thông tin được giữ, ghi mới và xuất ra. "
            "Trong nghiên cứu, LSTM nhận cửa sổ 60 phiên với 8 đặc trưng để dự báo conditional standard deviation phiên kế tiếp."
        ),
        "sources": ["Luận văn, mục 3.3.4, trang 10–11", "Mục 3.3.5, trang 12"],
    },
    {
        "id": "gru",
        "title": "GRU",
        "keywords": ["gru", "gated recurrent unit", "update gate", "reset gate", "hidden state"],
        "answer": (
            "GRU là biến thể gọn hơn của LSTM. GRU kết hợp cell state và hidden state thành hidden state, đồng thời dùng update gate và reset gate. "
            "Do có ít tham số cần ước lượng hơn LSTM, GRU có thể giảm thời gian tính toán và hạn chế overfitting trong chuỗi tài chính nhiễu. "
            "Trong luận văn, GRU đạt kết quả tốt nhất trong nhóm mô hình standalone theo cả MSE và MAE trên Test."
        ),
        "sources": ["Luận văn, mục 3.3.5, trang 11–12", "Mục 4.2.1, trang 21"],
    },
    {
        "id": "hybrid",
        "title": "Hybrid residual learning",
        "keywords": ["hybrid", "residual", "residual learning", "gru garch", "gru aparch", "gru fiaparch", "baseline", "hai giai doan"],
        "answer": (
            "Hybrid trong luận văn có cấu trúc residual-correction hai giai đoạn. **Giai đoạn 1:** mô hình kinh tế lượng tạo baseline forecast σ̂ₜ,base. "
            "Residual được định nghĩa là chênh lệch giữa volatility target và baseline forecast. **Giai đoạn 2:** GRU học residual từ cửa sổ 60 phiên và 8 đặc trưng để dự báo phần hiệu chỉnh. "
            "Dự báo cuối cùng là `σ̂ₜ,Hybrid = σ̂ₜ,base + λ × êₜ,GRU`. Ba biến thể là GRU-GARCH, GRU-APARCH và GRU-FIAPARCH."
        ),
        "sources": ["Luận văn, mục 2.2, trang 6", "Mục 3.3.6, trang 12–13"],
    },
    {
        "id": "lambda",
        "title": "Shrinkage parameter λ",
        "keywords": ["lambda", "shrinkage", "he so lambda", "grid search", "hieu chinh residual"],
        "answer": (
            "λ điều tiết mức đóng góp của residual do GRU dự báo vào baseline kinh tế lượng. Khi λ = 0, Hybrid trở về mô hình kinh tế lượng gốc; "
            "khi λ tăng, phần hiệu chỉnh Deep Learning có ảnh hưởng lớn hơn. Luận văn chọn λ bằng grid search trên Validation và báo cáo λ = 1.0 cho cả ba Hybrid."
        ),
        "sources": ["Luận văn, mục 3.3.6, trang 13", "Mục 4.2.3, trang 26"],
    },
    {
        "id": "mse_mae",
        "title": "MSE và MAE",
        "keywords": ["mse", "mae", "forecast error", "sai so du bao", "loss", "do chinh xac"],
        "answer": (
            "MSE là trung bình bình phương sai số dự báo; MAE là trung bình trị tuyệt đối sai số dự báo. "
            "Hai chỉ tiêu đo độ chính xác point forecast, nhưng chênh lệch MSE/MAE tự nó chưa chứng minh khác biệt có ý nghĩa thống kê. "
            "Vì vậy luận văn bổ sung Diebold–Mariano test để kiểm định khác biệt forecast loss. Giá trị MSE/MAE trong chatbot được đọc từ `results/model_scores.csv`."
        ),
        "sources": ["Luận văn, mục 3.4.1, trang 14", "Mục 4.2.1, trang 21"],
    },
    {
        "id": "dm",
        "title": "Diebold–Mariano test và Holm adjustment",
        "keywords": ["diebold", "mariano", "dm test", "p value", "holm", "hac", "newey west", "hl n correction"],
        "answer": (
            "Diebold–Mariano test so sánh forecast loss giữa hai mô hình. Luận văn dùng squared-error loss, Newey–West HAC với 5 độ trễ, "
            "Harvey–Leybourne–Newbold correction cho dự báo một bước và Holm adjustment cho nhiều phép so sánh. "
            "Theo quy ước loss differential của bài, DM dương thể hiện mô hình M2 có loss trung bình thấp hơn M1; kết luận thống kê phải xét p-value đã điều chỉnh."
        ),
        "sources": ["Luận văn, mục 3.4.1, trang 14–15", "Mục 4.2.5, trang 27"],
    },
    {
        "id": "var",
        "title": "Value at Risk (VaR)",
        "keywords": ["var", "value at risk", "tail risk", "nguong ton that", "confidence", "muc tin cay", "alpha"],
        "answer": (
            "VaR trong luận văn là ngưỡng phân vị lợi suất ở một tail probability và horizon xác định. Công thức được trình bày là "
            "`qₐ,ₜ = μ̂ₜ + zₐ × σ̂ₜ`, trong đó μ̂ₜ là expected return có điều kiện, σ̂ₜ là conditional standard deviation forecast và zₐ là phân vị chuẩn tắc. "
            "Bài đánh giá tail probability 5% và 1%, tương ứng confidence 95% và 99%. VaR là ngưỡng theo giả định phân phối chuẩn, không phải mức lỗ tối đa được bảo đảm."
        ),
        "sources": ["Luận văn, mục 3.4.2, trang 15–16"],
    },
    {
        "id": "kupiec",
        "title": "Kupiec unconditional coverage test",
        "keywords": ["kupiec", "unconditional coverage", "uc test", "coverage test", "binomial"],
        "answer": (
            "Kupiec unconditional coverage test kiểm tra tỷ lệ VaR violations thực tế có phù hợp tail probability danh nghĩa α hay không. "
            "Giả thuyết H₀: p = α; H₁: p ≠ α. Luận văn cũng dùng exact binomial test để bổ sung đánh giá ở mức tail 1%, nơi số violation kỳ vọng nhỏ và xấp xỉ tiệm cận có thể kém chính xác. "
            "Theo quy ước diễn giải trong bài, p-value < 0.05 dẫn đến bác bỏ H₀."
        ),
        "sources": ["Luận văn, mục 3.4.3, trang 16–17"],
    },
    {
        "id": "christoffersen",
        "title": "Christoffersen independence và conditional coverage",
        "keywords": ["christoffersen", "independence", "conditional coverage", "cluster", "vi pham lien tiep"],
        "answer": (
            "Christoffersen independence test kiểm tra vi phạm VaR có độc lập theo thời gian hay không, đặc biệt xem xét khả năng vi phạm tập trung thành cụm. "
            "Conditional coverage kết hợp unconditional coverage của Kupiec và independence: `LR_cc = LR_uc + LR_ind`. "
            "Do đó một mô hình có số vi phạm gần kỳ vọng vẫn có thể chưa phù hợp nếu các vi phạm phụ thuộc theo thời gian."
        ),
        "sources": ["Luận văn, mục 3.4.4, trang 17–18"],
    },
    {
        "id": "results_standalone",
        "title": "Kết quả standalone models",
        "keywords": ["ket qua standalone", "gru tot nhat", "ket qua test", "deep learning tot hon", "so sanh standalone"],
        "answer": (
            "Trên Test, GRU có MSE = 0.000027 và MAE = 0.003367; LSTM đứng kế tiếp với MSE = 0.000028 và MAE = 0.003413. "
            "Trong nhóm kinh tế lượng, APARCH tốt hơn GARCH theo sai số; FIAPARCH có sai số cao nhất trong năm mô hình standalone. "
            "Tuy nhiên, point forecast tốt hơn không đồng nghĩa VaR tail coverage tốt hơn."
        ),
        "sources": ["Luận văn, mục 4.2.1, trang 21–22", "Bảng 1, trang 21"],
    },
    {
        "id": "results_var",
        "title": "Kết quả VaR backtesting",
        "keywords": ["ket qua var", "var 5", "var 1", "95", "99", "fiaparch tot", "backtesting ket qua"],
        "answer": (
            "Ở tail probability 5% (confidence 95%), luận văn báo cáo cả năm mô hình standalone đều vượt qua các backtest được sử dụng; "
            "GARCH có kết quả cân bằng nhất với 20 violations (5.13%), Kupiec p = 0.908 và conditional coverage p = 0.621. "
            "Ở tail probability 1% (confidence 99%), FIAPARCH là mô hình standalone duy nhất vượt qua toàn bộ tiêu chí backtesting, với 6 violations (1.54%), "
            "Binomial p = 0.297, Kupiec p = 0.322, Independence p = 0.665 và CC p = 0.557."
        ),
        "sources": ["Luận văn, mục 4.2.2, trang 23–25", "Bảng 2–3, trang 24–25"],
    },
    {
        "id": "results_hybrid",
        "title": "Kết quả Hybrid và DM test",
        "keywords": ["ket qua hybrid", "hybrid tot hon", "gru aparch ket qua", "gru garch ket qua", "gru fiaparch ket qua"],
        "answer": (
            "Các Hybrid giảm sai số so với baseline kinh tế lượng tương ứng. Trên Test: GRU-APARCH đạt MSE 0.000030, MAE 0.003686; "
            "GRU-GARCH đạt MSE 0.000031, MAE 0.003726; GRU-FIAPARCH đạt MSE 0.000029, MAE 0.003613. "
            "DM test cho thấy cả ba Hybrid cải thiện có ý nghĩa so với baseline sau Holm adjustment. Tuy nhiên, bài không tìm thấy bằng chứng thống kê rằng standalone GRU vượt trội Hybrid. "
            "Ở VaR 1%, các Hybrid không vượt qua toàn bộ backtests."
        ),
        "sources": ["Luận văn, mục 4.2.3–4.2.6, trang 26–28", "Bảng 4–5, trang 27–28"],
    },
    {
        "id": "conclusion",
        "title": "Kết luận chính",
        "keywords": ["ket luan", "main findings", "phat hien chinh", "nen chon mo hinh nao", "chon mo hinh"],
        "answer": (
            "Kết luận chính là có trade-off giữa độ chính xác point forecast và khả năng bảo vệ tail risk. "
            "GRU/LSTM đạt sai số volatility thấp; mô hình kinh tế lượng thường cho ngưỡng rủi ro thận trọng hơn; Hybrid cải thiện sai số so với baseline kinh tế lượng "
            "và có VaR coverage 5% ổn định hơn standalone GRU, nhưng không vượt standalone Deep Learning về MSE. "
            "Luận văn gợi ý GARCH phù hợp hơn cho theo dõi thông thường ở confidence 95%, còn FIAPARCH đáng chú ý trong kịch bản cực đoan 99%."
        ),
        "sources": ["Luận văn, mục 5.1, trang 29"],
    },
    {
        "id": "limitations",
        "title": "Hạn chế nghiên cứu",
        "keywords": ["han che", "limitations", "gioi han", "thieu sot", "diem yeu"],
        "answer": (
            "Luận văn nêu hai nhóm hạn chế chính: (1) các mô hình dùng dữ liệu chuỗi thời gian VN-Index theo ngày, chưa đưa biến vĩ mô như tỷ giá, lãi suất chính sách, "
            "dòng vốn nước ngoài hoặc thông tin chính sách bất ngờ vào; (2) λ của Hybrid được chọn một lần trên Validation rồi giữ cố định trong Test, chưa tự thích nghi khi chế độ thị trường chuyển từ bình ổn sang khủng hoảng. "
            "Nghiên cứu cũng tập trung vào VN-Index thay vì cổ phiếu vốn hóa nhỏ/vừa hoặc từng ngành."
        ),
        "sources": ["Luận văn, mục 5.2, trang 30"],
    },
    {
        "id": "future",
        "title": "Hướng nghiên cứu tương lai",
        "keywords": ["future research", "huong phat trien", "nghien cuu tuong lai", "mo rong", "expected shortfall", "evt"],
        "answer": (
            "Luận văn đề xuất: dùng dữ liệu intraday tần suất cao để đo realized volatility tốt hơn; bổ sung biến vĩ mô và sentiment từ tin tức bằng NLP; "
            "nghiên cứu attention hoặc regime-switching để λ thích nghi theo chế độ thị trường; kết hợp skewed Student-t hoặc Extreme Value Theory cho tail risk; "
            "bổ sung Expected Shortfall (ES) và mở rộng sang danh mục theo vốn hóa/ngành."
        ),
        "sources": ["Luận văn, mục 5.3, trang 30"],
    },
]

GENERAL_HELP = (
    "Mình là **VN-Risk Offline Research Assistant**. Mình có thể tra cứu nội dung luận văn, "
    "đọc kết quả CSV hiện có và gọi các hàm Python của VNI_Risk để lấy giá, dự báo hoặc tính VaR. "
    "Mình không dùng LLM, không gọi OpenAI và không cần Internet để trả lời các câu hỏi dựa trên tài liệu/artifacts đã lưu."
)
