import json
import streamlit as st

from config import MODEL_DIR
from src.evaluation import read_var_backtest, read_test_predictions
from src.ui import get_history, get_engine
from src.risk import forecast_var_table, var_table_for_display, historical_var_series, build_extended_predictions
from src.chart_components import render_echarts_bar, render_tv_charts, series_from_frame, model_series_from_frame, MODEL_COLORS
from src.ui_components import page_header, section_header, render_footer


page_header(
    "RISK ANALYTICS · VALUE AT RISK",
    "Quản trị rủi ro",
    "Theo dõi kết quả backtesting VaR trên tập Test và ước lượng ngưỡng rủi ro tham khảo cho danh mục.",
    "VaR theo giả định phân phối chuẩn · Daily horizon",
)

try:
    bt = read_var_backtest()
    section_header("Backtesting VaR trên tập Test", "So sánh tỷ lệ vi phạm thực tế với mức ý nghĩa α")
    if "alpha" in bt:
        alphas = sorted(bt.alpha.dropna().unique())
        selected_alpha = st.selectbox("Mức ý nghĩa α", alphas, format_func=lambda x: f"{x:.0%}")
        view = bt.loc[bt.alpha == selected_alpha].copy()
    else:
        selected_alpha = None
        view = bt.copy()

    if not view.empty and "Hit_Rate" in view:
        best_idx = view.Hit_Rate.sub(float(selected_alpha) if selected_alpha is not None else 0).abs().idxmin()
        closest = view.loc[best_idx]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Số mô hình", f"{len(view)}")
        c2.metric("Số phiên backtest", f"{int(view.N.iloc[0]):,}" if "N" in view else "—")
        c3.metric("Mức ý nghĩa", f"{selected_alpha:.0%}" if selected_alpha is not None else "—")
        c4.metric("Hit rate gần mức kỳ vọng nhất", f"{closest.Hit_Rate:.2%}", str(closest.Model))

        ranked = view.sort_values("Hit_Rate")
        render_echarts_bar(
            ranked["Model"].astype(str).tolist(),
            ranked["Hit_Rate"].astype(float).tolist(),
            orientation="vertical", value_format="pct", decimals=2,
            colors=[MODEL_COLORS.get(str(m), "#3D5A80") for m in ranked["Model"]],
            expected_line=float(selected_alpha) if selected_alpha is not None else None,
            height=430, key="risk_backtest_chart",
        )

    with st.expander("Xem chi tiết các kiểm định VaR", expanded=False):
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.caption("Các p-value gồm Binomial, Kupiec, Independence và Conditional Coverage theo artifacts của notebook.")

    # Combine original Test predictions with rolling Live predictions.
    test_predictions = read_test_predictions()
    history = get_history()
    engine = get_engine()

    extended_predictions = build_extended_predictions(
        test_predictions=test_predictions,
        history=history,
        engine=engine,
    )
    risk_controls = st.columns([1.2, 1, 1.4], gap="medium")
    with risk_controls[0]:
        risk_model = st.selectbox(
            "Mô hình VaR trên tập Test",
            ["GARCH", "APARCH", "FIAPARCH", "LSTM", "GRU", "GRU-GARCH", "GRU-APARCH", "GRU-FIAPARCH"],
            index=7, key="risk_history_model",
        )
    with risk_controls[1]:
        risk_confidence = st.selectbox("Mức tin cậy", [95, 99], index=1, format_func=lambda value: f"{value}%", key="risk_history_confidence")
    with risk_controls[2]:
        with open(MODEL_DIR / "model_config.json", encoding="utf-8") as file:
            risk_config = json.load(file)
        st.markdown(
            f'<div class="vr-muted" style="padding-top:1.7rem">'
            f'Test: {test_predictions.Date.min():%d/%m/%Y} – '
            f'{test_predictions.Date.max():%d/%m/%Y} · '
            f'{len(test_predictions):,} phiên'
            f'<br>Toàn bộ: {extended_predictions.Date.min():%d/%m/%Y} – '
            f'{extended_predictions.Date.max():%d/%m/%Y} · '
            f'{len(extended_predictions):,} phiên'
            f'</div>',
            unsafe_allow_html=True,
        )

    historical_risk = historical_var_series(
        extended_predictions,
        risk_model,
        confidence=risk_confidence,
        min_sigma=float(risk_config["min_sigma"]),
    )
    markers = [
        {"time": date.strftime("%Y-%m-%d"), "position": "inBar", "color": "#B23A2E", "shape": "circle", "size": 0.9}
        for date in historical_risk.index[historical_risk["Violation"]]
    ]
    section_header(
        "Lợi suất thực tế và ngưỡng VaR",
        f"{risk_model} · VaR {risk_confidence}% · chấm đỏ là phiên vi phạm · {int(historical_risk.Violation.sum())}/{len(historical_risk)} phiên vi phạm",
    )
    render_tv_charts(
        [{
            "title": "Lợi suất thực tế so với ngưỡng VaR",
            "caption": "Toàn bộ tập Test · cuộn để zoom · kéo để di chuyển · chọn Tất cả để xem hết giai đoạn",
            "height": 370, "format": "pct", "digits": 2,
            "series": [
                series_from_frame(
                    historical_risk, "Actual_Return", name="Lợi suất log", color="#8A867E",
                    width=1.2, markers=markers,
                ),
                series_from_frame(
                    historical_risk, "VaR_Threshold", name=f"Ngưỡng VaR {risk_confidence}%",
                    color="#1D1C1A", width=1.6, style=2,
                ),
            ],
            "options": {
                "height": 370, "format": "pct", "digits": 2, "ranges": True,
                "initialMonths": 6, "baseline": 0,
                "title": "Lợi suất thực tế và ngưỡng VaR", "filename": f"var-{risk_model}-{risk_confidence}",
            },
        }],
        height=445,
        key="risk_history_tv",
    )

    # Original risk-page Hybrid panel: target proxy, econometric baseline and GRU correction.
    hybrid_map = {
        "GRU-GARCH": "GARCH", "GRU-APARCH": "APARCH", "GRU-FIAPARCH": "FIAPARCH",
    }
    hybrid_controls = st.columns([1, 2], gap="medium")
    with hybrid_controls[0]:
        hybrid_model = st.selectbox("Mô hình Hybrid", list(hybrid_map), index=2, key="risk_hybrid_model")
    base_model = hybrid_map[hybrid_model]
    hybrid_frame = extended_predictions.set_index("Date").sort_index()
    section_header("Phân tích chuỗi Hybrid", f"Sigma_Target · {base_model} baseline · {hybrid_model}")
    render_tv_charts(
        [{
            "title": "Sigma_Target, baseline và Hybrid",
            "caption": "Toàn bộ tập Test · đường mục tiêu, mô hình kinh tế lượng và hiệu chỉnh GRU",
            "height": 345, "format": "pct", "digits": 2,
            "series": [
                model_series_from_frame(hybrid_frame, "Sigma_Target"),
                model_series_from_frame(hybrid_frame, base_model),
                model_series_from_frame(hybrid_frame, hybrid_model),
            ],
            "options": {
                "height": 345, "format": "pct", "digits": 2, "ranges": True,
                "initialMonths": 6, "title": "Sigma_Target, baseline và Hybrid",
                "filename": f"hybrid-{hybrid_model}",
            },
        }],
        height=420,
        key="risk_hybrid_tv",
    )

    st.divider()
    section_header("VaR tham khảo cho phiên kế tiếp", "Tính từ sigma dự báo T+1 và giá trị danh mục do bạn nhập")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        capital = st.number_input(
            "Giá trị danh mục (VND)", min_value=0.0,
            value=100_000_000.0, step=10_000_000.0, key="risk_capital",
        )
        run = st.button("Tính VaR T+1", type="primary", use_container_width=True)
        st.caption("VaR là ngưỡng tổn thất theo giả định lợi suất chuẩn và sigma dự báo; không phải mức lỗ tối đa được bảo đảm.")
    if run:
        with st.spinner("Đang tính dự báo sigma và VaR..."):
            history = get_history()
            table, mu = get_engine().forecast(history)
            st.session_state["risk_var_table"] = forecast_var_table(table, mu, capital)
            st.session_state["risk_var_cutoff"] = str(history.index[-1].date())

    with right:
        if "risk_var_table" in st.session_state:
            risk = st.session_state["risk_var_table"].copy()
            st.markdown(f"<div class='vr-muted'>Kết quả tính tại cutoff: {st.session_state.get('risk_var_cutoff', '—')}</div>", unsafe_allow_html=True)
            # Calculations and CSV keep fractions (0.95, 0.99); only the UI
            # copy is converted to percentage points for correct display.
            risk_display = var_table_for_display(risk)
            st.dataframe(
                risk_display, use_container_width=True, hide_index=True,
                column_config={
                    "Sigma": st.column_config.NumberColumn(format="%.5f"),
                    "Mean_Return": st.column_config.NumberColumn(format="%.5f"),
                    "VaR_Threshold": st.column_config.NumberColumn(format="%.5f"),
                    "VaR_VND": st.column_config.NumberColumn(format="%.0f VND"),
                },
            )
            st.caption("Mức tin cậy gồm 95% và 99%. File CSV giữ Confidence ở dạng tỷ lệ: 0.95 = 95%, 0.99 = 99%.")
            st.download_button(
                "↓  Tải bảng VaR CSV", risk.to_csv(index=False).encode("utf-8-sig"),
                "forecast_var_t1.csv", "text/csv", use_container_width=True,
            )
        else:
            st.info("Nhập quy mô danh mục và nhấn **Tính VaR T+1** để xem kết quả.")

    render_footer()
except Exception as exc:
    st.error(f"Không thể tải phân tích rủi ro: {type(exc).__name__}: {exc}")
