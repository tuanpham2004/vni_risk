import pandas as pd
import streamlit as st

from src.ui import get_history, get_engine
from src.risk import forecast_var_table, var_table_for_display
from src.chart_components import render_echarts_bar, render_tv_charts, model_series_from_frame, MODEL_COLORS
from config import MODEL_DIR
from src.forecast_history import recent_t1_forecasts


@st.cache_data(show_spinner=False, max_entries=4)
def _recent_t1_forecasts(history: pd.DataFrame, n: int = 60) -> pd.DataFrame:
    """Replay the saved models at each of the latest valid cutoff dates.

    Every row is a genuine T+1 inference using only market data available at
    that cutoff. This mirrors vnindex-main's /forecast/history behavior and
    deliberately does not read the static test_predictions.csv artifact.
    """
    import json

    config = json.loads((MODEL_DIR / "model_config.json").read_text(encoding="utf-8"))
    return recent_t1_forecasts(
        history, get_engine(), validation_end=config["validation_end"], n=n
    )
from src.ui_components import page_header, section_header, render_footer, format_vi_number


page_header(
    "MODEL INFERENCE · T+1",
    "Dự báo volatility phiên kế tiếp",
    "Chạy inference bằng tám mô hình đã huấn luyện trên dữ liệu đến phiên gần nhất. Không train lại model.",
    "Daily sigma · Dự báo sau phiên đóng cửa",
)

try:
    history = get_history()
    cutoff = history.index[-1]
    st.markdown(
        f'<div class="vr-panel" style="display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap">'
        f'<div><div class="vr-muted">DỮ LIỆU ĐẦU VÀO CUỐI CÙNG</div><b style="font-size:1.05rem;color:#17243A">{cutoff:%d/%m/%Y}</b></div>'
        f'<div><div class="vr-muted">SỐ PHIÊN LỊCH SỬ</div><b style="font-size:1.05rem;color:#17243A">{len(history):,}</b></div>'
        f'<div><div class="vr-muted">TRẠNG THÁI MÔ HÌNH</div><span class="vr-pill">● Artifacts đã nạp</span></div></div>',
        unsafe_allow_html=True,
    )

    st.write("")
    controls = st.columns([1.2, 1, 1])
    with controls[0]:
        capital = st.number_input(
            "Giá trị danh mục (VND)", min_value=0.0,
            value=100_000_000.0, step=10_000_000.0,
            key="forecast_capital",
        )
    with controls[1]:
        st.markdown("<div style='padding-top:1.75rem'>", unsafe_allow_html=True)
        run = st.button("▶  Tính dự báo T+1", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with controls[2]:
        st.markdown(
            '<div style="padding-top:1.83rem;color:#738196;font-size:.75rem">'
            'Thời điểm dự báo: sau phiên dữ liệu cuối cùng</div>', unsafe_allow_html=True
        )

    previous_cutoff = st.session_state.get("forecast_cutoff")
    if previous_cutoff != str(cutoff.date()):
        st.session_state["forecast_done"] = False

    if run:
        with st.spinner("Đang chạy GARCH, APARCH, FIAPARCH, LSTM, GRU và các mô hình Hybrid..."):
            table, mu = get_engine().forecast(history)
        st.session_state["forecast_done"] = True
        st.session_state["forecast_table"] = table
        st.session_state["forecast_mu"] = float(mu)
        st.session_state["forecast_cutoff"] = str(cutoff.date())

    if st.session_state.get("forecast_done", False):
        table = st.session_state["forecast_table"].copy()
        mu = float(st.session_state["forecast_mu"])
        table["Sigma_%"] = table["Sigma"] * 100
        best = table.loc[table.Sigma.idxmin()]

        section_header("Kết quả dự báo", f"Inference tại cutoff {cutoff:%d/%m/%Y}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Rolling mean 60 phiên", f"{format_vi_number(mu * 100, 4)}%")
        m2.metric("Sigma thấp nhất", f"{format_vi_number(best.Sigma * 100, 4)}%", str(best.Model))
        m3.metric("Số mô hình hoàn tất", f"{len(table)} / 8")

        left, right = st.columns([1.35, 1], gap="large")
        with left:
            section_header("Daily sigma theo mô hình")
            ranked = table.sort_values("Sigma_%")
            render_echarts_bar(
                ranked["Model"].astype(str).tolist(),
                ranked["Sigma_%"].astype(float).tolist(),
                orientation="horizontal", value_format="number", decimals=3,
                colors=[MODEL_COLORS.get(str(m), "#3D5A80") for m in ranked["Model"]],
                height=430, key="forecast_sigma_chart", axis_suffix="%",
            )
        with right:
            section_header("Bảng kết quả")
            display = table[["Model", "Sigma", "Sigma_%"]].copy()
            st.dataframe(
                display.sort_values("Sigma"), use_container_width=True, hide_index=True,
                column_config={
                    "Sigma": st.column_config.NumberColumn("Sigma", format="%.6f"),
                    "Sigma_%": st.column_config.NumberColumn("Sigma (%)", format="%.4f%%"),
                },
                height=420,
            )

        section_header("VaR tham khảo cho danh mục", "Ước lượng theo giả định lợi suất chuẩn · Không phải mức lỗ tối đa được bảo đảm")
        var_table = forecast_var_table(table, mu, capital, confidences=(0.95, 0.99))
        # Calculations and CSV keep fractions (0.95, 0.99); only the UI copy
        # is converted to percentage points so the table shows 95% and 99%.
        var_display = var_table_for_display(var_table)
        st.dataframe(
            var_display, use_container_width=True, hide_index=True,
            column_config={
                "Sigma": st.column_config.NumberColumn(format="%.5f"),
                "Mean_Return": st.column_config.NumberColumn("Mean return", format="%.5f"),
                "VaR_Threshold": st.column_config.NumberColumn("VaR threshold", format="%.5f"),
                "VaR_VND": st.column_config.NumberColumn("VaR (VND)", format="%.0f"),
            },
        )
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "↓  Tải kết quả dự báo CSV", table.to_csv(index=False).encode("utf-8-sig"),
                "forecast_t1.csv", "text/csv", use_container_width=True,
            )
        with c2:
            st.download_button(
                "↓  Tải bảng VaR CSV", var_table.to_csv(index=False).encode("utf-8-sig"),
                "forecast_var_t1.csv", "text/csv", use_container_width=True,
            )
    else:
        st.info("Chọn giá trị danh mục (nếu cần) và nhấn **Tính dự báo T+1** để chạy inference.")

    # Match vnindex-main: replay T+1 inference at each of the latest 60
    # available cutoff dates, ending at the latest market session in data.
    try:
        history_frame = _recent_t1_forecasts(history, n=60)
        forecast_models = [
            "GARCH", "APARCH", "FIAPARCH", "LSTM", "GRU",
            "GRU-GARCH", "GRU-APARCH", "GRU-FIAPARCH",
        ]
        forecast_series = [
            model_series_from_frame(history_frame, model)
            for model in forecast_models if model in history_frame.columns
        ]
        latest_forecast_date = history_frame.index[-1]
        section_header(
            "Diễn biến dự báo T+1",
            f"Inference tại {len(history_frame):,} cutoff gần nhất · cập nhật đến phiên {latest_forecast_date:%d/%m/%Y}. Mỗi điểm chỉ sử dụng dữ liệu có tại ngày cutoff tương ứng.",
        )
        render_tv_charts(
            [{
                "title": "Dự báo Sigma T+1 theo ngày cutoff",
                "caption": "8 mô hình · Rê chuột để đối chiếu · Cuộn để zoom · Kéo để di chuyển",
                "height": 350, "format": "pct", "digits": 2,
                "series": forecast_series,
                "options": {
                    "height": 350, "format": "pct", "digits": 2,
                    "title": "Dự báo Sigma T+1 theo ngày cutoff", "filename": "forecast-t1-timeline",
                },
            }],
            height=425,
            key="forecast_t1_timeline_tv",
        )
    except Exception as chart_exc:
        st.warning(f"Chưa thể dựng chuỗi dự báo T+1: {type(chart_exc).__name__}: {chart_exc}")

    render_footer()
except Exception as exc:
    st.error(f"Không thể tạo dự báo: {type(exc).__name__}: {exc}")
