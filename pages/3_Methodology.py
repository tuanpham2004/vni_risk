import json

import streamlit as st

from config import MODEL_DIR
from src.ui_components import page_header, section_header, model_grid, render_footer


page_header(
    "RESEARCH FRAMEWORK",
    "Phương pháp nghiên cứu",
    "Tóm tắt pipeline dự báo volatility và quản trị rủi ro được triển khai trong notebook khóa luận.",
    "Artifacts và cấu hình được đọc từ model_config.json",
)

try:
    cfg = json.loads((MODEL_DIR / "model_config.json").read_text(encoding="utf-8"))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lookback", f"{cfg['lookback']} phiên")
    c2.metric("Số đặc trưng", str(len(cfg["features"])))
    c3.metric("Mô hình", "08")
    c4.metric("Min sigma", f"{cfg['min_sigma']:.5f}")

    tab1, tab2, tab3, tab4 = st.tabs(["01 · Volatility proxy", "02 · Features", "03 · Models", "04 · Evaluation & VaR"])

    with tab1:
        section_header("Biến mục tiêu: GK volatility hiệu chỉnh Fiszeder")
        st.markdown("Volatility proxy được xây dựng từ dữ liệu OHLC, sau đó hiệu chỉnh quy mô theo lợi suất đóng cửa trên tập Train.")
        st.latex(r"r_t = \ln(C_t/C_{t-1})")
        st.latex(r"g_{GK,t}=\ln^2(O_t/C_{t-1})+0.5\ln^2(H_t/L_t)-(2\ln 2-1)\ln^2(C_t/O_t)")
        st.latex(r"\sigma_{GK,t}=\sqrt{\max(g_{GK,t},0)}")
        st.latex(r"\sigma_{target,t}=k\,\sigma_{GK,t},\quad k=\frac{\sqrt{\operatorname{mean}_{Train}(r_t^2)}}{\sqrt{\operatorname{mean}_{Train}(\sigma_{GK,t}^2)}}")
        st.info(f"Hệ số Fiszeder được lưu: **{cfg['fiszeder_scale']:.10f}**. Khi cập nhật giá, hệ số này được giữ nguyên, không fit lại.")

    with tab2:
        section_header("Đặc trưng đầu vào và cửa sổ quan sát")
        st.markdown(f"Mỗi mẫu đầu vào gồm **{cfg['lookback']} phiên × {len(cfg['features'])} đặc trưng**.")
        st.latex(r"X_t\in\mathbb{R}^{60\times 8}")
        feature_labels = {
            "abs_r": "Giá trị tuyệt đối lợi suất",
            "EMA20_Distance": "Khoảng cách Close so với EMA20",
            "Hist": "MACD histogram chuẩn hóa",
            "DLog_volume": "Sai phân log Volume",
            "RSI14": "Relative Strength Index 14 phiên",
            "StochK14": "Stochastic %K 14 phiên",
            "BB_PctB20": "Bollinger %B 20 phiên",
            "BB_Width20": "Bollinger Band Width 20 phiên",
        }
        rows = [{"Đặc trưng": x, "Diễn giải": feature_labels.get(x, x)} for x in cfg["features"]]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption("StandardScaler được fit trên tập Train và được tái sử dụng khi inference.")

    with tab3:
        section_header("Tám mô hình được triển khai")
        st.markdown("**Kinh tế lượng:** GARCH(1,1), APARCH(1,1,1), FIAPARCH. **Deep Learning:** LSTM và GRU. **Hybrid:** GRU học residual của từng mô hình kinh tế lượng.")
        model_grid(["GARCH", "APARCH", "FIAPARCH", "LSTM", "GRU", "GRU-GARCH", "GRU-APARCH", "GRU-FIAPARCH"])
        st.latex(r"\widehat{\sigma}_{Hybrid,t}=\max(\widehat{\sigma}_{Base,t}+\lambda\widehat{\epsilon}_{GRU,t},\sigma_{min})")
        st.write(f"Target numeric scale: **{cfg['target_numeric_scale']:.10f}** · FIPS/APARCH lag count: **{cfg['fiaparch_lag_count']}**.")
        st.write(f"Train kết thúc: **{cfg['train_end']}** · Validation kết thúc: **{cfg['validation_end']}** · Test kết thúc: **{cfg['test_end']}**.")

    with tab4:
        section_header("Đánh giá dự báo và quản trị rủi ro")
        st.markdown("- **MSE, MAE:** đo sai số volatility forecast.\n- **Diebold–Mariano:** so sánh squared loss, Newey–West HAC với 5 độ trễ và hiệu chỉnh Holm.\n- **VaR:** sử dụng rolling mean lợi suất 60 phiên và giả định phân phối chuẩn.\n- **Backtesting:** Binomial, Kupiec, Independence/Christoffersen và Conditional Coverage.")
        st.latex(r"VaR_{threshold,t}=\mu_{t,60}+z_{\alpha}\widehat{\sigma}_t")
        st.warning("Cập nhật giá chỉ thực hiện inference trên mô hình đã huấn luyện. Không tự động huấn luyện lại và không thay đổi mốc Train/Validation/Test.")

    render_footer()
except Exception as exc:
    st.error(f"Không thể đọc cấu hình nghiên cứu: {type(exc).__name__}: {exc}")
