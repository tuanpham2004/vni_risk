"""Market page using the original vnindex-main TradingView chart interaction model.

All dates are sent to the charts. The selected period changes only the initial
visible viewport and KPI window; it never truncates the underlying series.
"""
from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from config import MODEL_DIR
from src.prediction import make_features
from src.ui import get_history
from src.chart_components import render_tv_charts, series_from_frame
from src.ui_components import metric_card, page_header, render_footer, format_vi_number

page_header(
    "DỮ LIỆU THỊ TRƯỜNG",
    "Thị trường VN-Index",
    "Phân tích giá đóng cửa, khối lượng giao dịch, lợi suất log và volatility proxy theo phiên.",
    "Nguồn cập nhật: VNDirect DChart · Dữ liệu ngày",
)

try:
    history = get_history()
    if history.empty:
        st.warning("Chưa có dữ liệu thị trường.")
        st.stop()

    with open(MODEL_DIR / "model_config.json", encoding="utf-8") as file:
        cfg = json.load(file)
    featured = make_features(history, float(cfg["fiszeder_scale"]))

    # This is a viewport selector, not a data filter: every chart receives all rows.
    ranges = {"3T": 3, "6T": 6, "1N": 12, "3N": 36, "Tất cả": 0}
    controls_left, controls_right = st.columns([1.45, 1.0], gap="large")
    with controls_left:
        selected_range = st.segmented_control(
            "Khoảng thời gian hiển thị", options=list(ranges), default="1N",
            label_visibility="collapsed", key="market_time_range",
        )
    with controls_right:
        st.markdown(
            f'<div style="text-align:right;padding:.46rem 0;color:#918D84;font-size:.74rem">'
            f'Toàn bộ dữ liệu: {history.index.min():%d/%m/%Y} – {history.index.max():%d/%m/%Y} '
            f'({len(history):,} phiên)</div>',
            unsafe_allow_html=True,
        )

    months = ranges[selected_range]
    if months:
        floor = history.index.max() - pd.DateOffset(months=months)
        period_data = history.loc[history.index > floor].copy()
    else:
        period_data = history.copy()

    if len(period_data) < 2:
        st.warning("Không đủ phiên trong khoảng thời gian đã chọn.")
        st.stop()

    last = history.iloc[-1]
    first = period_data.iloc[0]
    change = (float(last.VN_Index) / float(first.VN_Index) - 1.0) * 100 if first.VN_Index else 0.0
    sigma_last = float(featured["sigma_target"].iloc[-1])

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        metric_card("VN-Index cuối kỳ", format_vi_number(last.VN_Index, 2), f"Phiên {history.index[-1]:%d/%m/%Y}")
    with k2:
        metric_card(
            "Thay đổi trong kỳ", f"{format_vi_number(change, 2)}%",
            f"{period_data.index[0]:%d/%m/%Y} – {history.index[-1]:%d/%m/%Y}",
            delta=f"{'Tăng' if change >= 0 else 'Giảm'} {format_vi_number(abs(change), 2)}%",
            delta_positive=change >= 0,
        )
    with k3:
        metric_card("Volatility proxy cuối kỳ", f"{format_vi_number(sigma_last * 100, 2)}%", "Sigma_Target · Fiszeder-adjusted")
    with k4:
        metric_card("Số phiên trong kỳ", f"{len(period_data):,}", "Phiên giao dịch")

    initial = {"group": "market", "initialMonths": months, "title": "Thị trường VN-Index"}
    charts = [
        {
            "title": "Giá đóng cửa VN-Index",
            "caption": "Rê chuột để xem ngày và giá trị · Cuộn để zoom · Kéo để di chuyển",
            "height": 360, "format": "index", "digits": 2,
            "options": {**initial, "height": 360, "format": "index", "digits": 2, "filename": "vnindex-close"},
            "series": [series_from_frame(
                featured, "VN_Index", name="VN-Index", color="#1D1C1A",
                kind="area", width=1.8, fill="rgba(29,28,26,.10)",
            )],
        },
        {
            "title": "Khối lượng giao dịch",
            "caption": "Volume theo phiên · Đơn vị hiển thị triệu cổ phiếu",
            "height": 205, "format": "volume", "digits": 1,
            "options": {**initial, "height": 205, "format": "volume", "digits": 1, "filename": "vnindex-volume"},
            "series": [series_from_frame(
                featured, "Volume", name="Khối lượng", color="#B9B4A9",
                kind="histogram", width=1.0,
            )],
        },
        {
            "title": "Lợi suất log",
            "caption": "r = ln(Cₜ / Cₜ₋₁)",
            "height": 205, "format": "pct", "digits": 2,
            "options": {**initial, "height": 205, "format": "pct", "digits": 2, "baseline": 0, "filename": "vnindex-log-return"},
            "series": [series_from_frame(
                featured, "r", name="Lợi suất log", color="#6B6862",
                kind="line", width=1.0,
            )],
        },
        {
            "title": "Volatility proxy (Sigma_Target)",
            "caption": "Biến mục tiêu dự báo · Garman–Klass mở rộng đã hiệu chỉnh Fiszeder",
            "height": 265, "format": "pct", "digits": 2,
            "options": {**initial, "height": 265, "format": "pct", "digits": 2, "filename": "vnindex-sigma-target"},
            "series": [series_from_frame(
                featured, "sigma_target", name="Sigma_Target", color="#1D1C1A",
                kind="line", width=1.5,
            )],
        },
    ]
    st.caption(
        f"Khung nhìn: {selected_range} · {period_data.index[0]:%d/%m/%Y} – {history.index[-1]:%d/%m/%Y}. "
        f"Biểu đồ đã nạp đủ {len(history):,} phiên từ {history.index.min():%d/%m/%Y}; chọn Tất cả để fit toàn bộ dữ liệu 2010–nay."
    )
    render_tv_charts(charts, rows=[[0], [1, 2], [3]], height=1235, key="market_tv_group")

    with st.expander("Dữ liệu OHLCV gần nhất", expanded=False):
        table = history.tail(30).sort_index(ascending=False).rename_axis("Date").reset_index()
        table["Date"] = table["Date"].dt.strftime("%d/%m/%Y")
        st.dataframe(
            table, use_container_width=True, hide_index=True,
            column_config={
                "VN_Index": st.column_config.NumberColumn("Close", format="%.2f"),
                "Open": st.column_config.NumberColumn(format="%.2f"),
                "High": st.column_config.NumberColumn(format="%.2f"),
                "Low": st.column_config.NumberColumn(format="%.2f"),
                "Volume": st.column_config.NumberColumn(format="%,.0f"),
            },
        )
    export = history.rename_axis("Date").reset_index().to_csv(index=False).encode("utf-8-sig")
    st.download_button("↓  Tải toàn bộ dữ liệu lịch sử (CSV)", export, "vnindex_history.csv", "text/csv")
    render_footer()
except Exception as exc:
    st.error(f"Không thể tải dữ liệu thị trường: {type(exc).__name__}: {exc}")
