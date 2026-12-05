"""Historical forecast comparisons rendered with the original Lightweight Charts engine."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.evaluation import read_test_predictions
from src.chart_components import render_tv_charts, model_series_from_frame
from src.ui_components import page_header, section_header, render_footer

page_header(
    "OUT-OF-SAMPLE RESULTS",
    "Dự báo lịch sử · Tập Test",
    "Đối chiếu volatility mục tiêu với dự báo của các mô hình trên tập Test đã xuất từ notebook gốc.",
    "Kết quả lưu sẵn · Không tái huấn luyện khi mở trang",
)

try:
    df = read_test_predictions()
    model_cols = [
        c for c in ["GARCH", "APARCH", "FIAPARCH", "LSTM", "GRU", "GRU-APARCH", "GRU-GARCH", "GRU-FIAPARCH"]
        if c in df.columns
    ]
    if not model_cols:
        st.warning("Không tìm thấy cột dự báo mô hình trong test_predictions.csv.")
        st.stop()

    n1, n2, n3 = st.columns(3)
    n1.metric("Số phiên Test", f"{len(df):,}")
    n2.metric("Từ ngày", f"{df.Date.min():%d/%m/%Y}")
    n3.metric("Đến ngày", f"{df.Date.max():%d/%m/%Y}")

    with st.container(border=True):
        controls = st.columns([1.25, 1, 1])
        with controls[0]:
            selected = st.multiselect("Mô hình hiển thị", model_cols, default=model_cols)
        with controls[1]:
            start = st.date_input("Lọc bảng từ ngày", value=df.Date.min().date(), min_value=df.Date.min().date(), max_value=df.Date.max().date())
        with controls[2]:
            end = st.date_input("Lọc bảng đến ngày", value=df.Date.max().date(), min_value=df.Date.min().date(), max_value=df.Date.max().date())

    if start > end:
        st.error("Ngày bắt đầu phải nhỏ hơn hoặc bằng ngày kết thúc.")
        st.stop()

    view = df.loc[(df.Date.dt.date >= start) & (df.Date.dt.date <= end)].copy()
    section_header(
        "So sánh volatility mục tiêu và dự báo",
        f"Biểu đồ giữ toàn bộ {len(df):,} phiên của tập Test; bộ lọc ngày bên trên áp dụng cho bảng dữ liệu.",
    )
    if selected:
        full_chart = df.set_index("Date").sort_index()
        series = [model_series_from_frame(full_chart, "Sigma_Target")]
        series.extend(model_series_from_frame(full_chart, model) for model in selected)
        render_tv_charts(
            [{
                "title": "Sigma dự báo và Sigma_Target",
                "caption": "Mặc định 3 tháng gần nhất · Cuộn để zoom · Kéo để di chuyển · Chọn Tất cả để fit toàn bộ tập Test",
                "height": 455,
                "format": "pct",
                "digits": 2,
                "series": series,
                "options": {
                    "format": "pct", "digits": 2, "height": 455,
                    "ranges": True, "initialMonths": 3,
                    "title": "Sigma dự báo và Sigma_Target",
                    "filename": "du-bao-lich-su",
                },
            }],
            height=540,
            key="historical_tv_chart",
        )
    else:
        st.info("Chọn ít nhất một mô hình để hiển thị biểu đồ.")

    section_header("Bảng dữ liệu Test", "Có thể tải xuống phần dữ liệu sau khi lọc")
    display = view.copy()
    display["Date"] = display.Date.dt.strftime("%d/%m/%Y")
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button(
        "↓  Tải dữ liệu Test CSV", view.to_csv(index=False).encode("utf-8-sig"),
        "historical_test_predictions.csv", "text/csv",
    )
    render_footer()
except Exception as exc:
    st.error(f"Không thể đọc kết quả lịch sử: {type(exc).__name__}: {exc}")
