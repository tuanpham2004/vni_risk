"""Overview dashboard. The full history is loaded into the chart; only the initial viewport is 1Y."""
from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from config import MODEL_DIR
from src.data_loader import load_result_csv
from src.prediction import make_features
from src.ui import get_history
from src.chart_components import render_tv_charts, series_from_frame
from src.ui_components import (
    metric_card, model_grid, overview_intro, range_metric_card,
    render_footer, section_header, format_vi_number,
)

overview_intro(
    "VN-Risk AI",
    "Hệ thống dự báo biến động và quản trị rủi ro VN-Index: dự báo độ lệch chuẩn (sigma) phiên kế tiếp bằng 8 mô hình và dùng dự báo để tính VaR một phiên.",
    ["Dữ liệu nghiên cứu + phiên cập nhật", "8 mô hình · 3 nhóm"],
)

try:
    history = get_history()
    if len(history) < 2:
        st.warning("Cần tối thiểu hai phiên dữ liệu để hiển thị tổng quan.")
        st.stop()

    with open(MODEL_DIR / "model_config.json", encoding="utf-8") as file:
        cfg = json.load(file)
    featured = make_features(history, float(cfg["fiszeder_scale"]))

    last = history.iloc[-1]
    previous = history.iloc[-2]
    daily_change = (float(last.VN_Index) / float(previous.VN_Index) - 1.0) * 100 if previous.VN_Index else 0.0
    sigma_gk = float(featured["sigma_gk"].iloc[-1])
    sigma_target = float(featured["sigma_target"].iloc[-1])

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        metric_card(
            "VN-Index cuối kỳ", format_vi_number(last.VN_Index, 2),
            sub=f"Phiên {history.index[-1]:%d/%m/%Y}",
            delta=f"{'+' if daily_change >= 0 else ''}{format_vi_number(daily_change, 2)}%",
            delta_positive=daily_change >= 0,
        )
    with c2:
        range_metric_card("Biên độ phiên", float(last.Low), float(last.High), "Low – High")
    with c3:
        metric_card("GK volatility", f"{format_vi_number(sigma_gk * 100, 3)}%", "Garman–Klass daily proxy")
    with c4:
        metric_card("Volatility mục tiêu", f"{format_vi_number(sigma_target * 100, 3)}%", "Sigma_Target · Fiszeder-adjusted")

    st.markdown(
        f'<div class="vr-muted" style="margin:.62rem 0 1.05rem">'
        f'Dữ liệu từ {history.index.min():%d/%m/%Y} đến {history.index.max():%d/%m/%Y} '
        f'· {len(history):,} phiên · Lookback mô hình: {int(cfg["lookback"])} phiên</div>',
        unsafe_allow_html=True,
    )

    section_header(
        "Diễn biến VN-Index",
        "Toàn bộ lịch sử 2010–nay · Cuộn để zoom, kéo để di chuyển; dùng 1T/3T/6T/1N hoặc Tất cả để đổi khung nhìn.",
    )
    overview_series = series_from_frame(
        history,
        "VN_Index",
        name="VN-Index",
        color="#1D1C1A",
        kind="area",
        width=2.0,
        fill="rgba(29,28,26,.10)",
    )
    render_tv_charts(
        [{
            "bare": True,
            "height": 315,
            "format": "index",
            "digits": 2,
            "series": [overview_series],
            "options": {
                "format": "index", "height": 315, "ranges": True,
                "filename": "vnindex-overview",
                "title": "Diễn biến VN-Index",
            },
        }],
        height=375,
        key="overview_tv_chart",
    )
    st.caption(f"Đã nạp toàn bộ {len(history):,} phiên từ {history.index.min():%d/%m/%Y} đến {history.index.max():%d/%m/%Y}. Biểu đồ mặc định fit toàn bộ lịch sử; các nút 1T/3T/6T/1N chỉ thay đổi vùng nhìn, không lọc mất dữ liệu.")

    left, right = st.columns([2.0, 1.0], gap="large")
    with left:
        section_header("Thông tin phiên gần nhất")
        latest = pd.DataFrame({
            "Chỉ tiêu": ["Ngày giao dịch", "Open", "High", "Low", "Close", "Volume"],
            "Giá trị": [
                history.index[-1].strftime("%d/%m/%Y"),
                format_vi_number(last.Open, 2), format_vi_number(last.High, 2), format_vi_number(last.Low, 2),
                format_vi_number(last.VN_Index, 2), format_vi_number(last.Volume, 0),
            ],
        })
        st.dataframe(latest, use_container_width=True, hide_index=True, height=260)
    with right:
        section_header("Kết quả chính", "Tập Test · theo artifacts Notebook")
        try:
            scores = load_result_csv("model_scores.csv")
            test_scores = scores.loc[scores["Set"].astype(str).str.casefold().eq("test")].sort_values("MSE")
            best = test_scores.iloc[0] if not test_scores.empty else None
        except Exception:
            best = None
        try:
            bt = load_result_csv("var_backtest.csv")
            bt99 = bt.loc[(bt["alpha"] - 0.01).abs() < 1e-10].copy()
            if not bt99.empty:
                bt99["gap"] = (bt99["Hit_Rate"] - bt99["alpha"]).abs()
                closest = bt99.sort_values("gap").iloc[0]
            else:
                closest = None
        except Exception:
            closest = None
        try:
            dm = load_result_csv("dm_results.csv")
            hybrid = dm.loc[dm["Group"].eq("Hybrid > Baseline")]
            gru = dm.loc[dm["Group"].eq("GRU > Hybrid")]
            hybrid_sig = f"{int(hybrid['Significant'].sum())}/{len(hybrid)}"
            gru_sig = f"{int(gru['Significant'].sum())}/{len(gru)}"
        except Exception:
            hybrid_sig, gru_sig = "—", "—"

        best_html = (
            f'<b>{str(best.Model)}</b><span class="vr-result-sub">MSE = {float(best.MSE):.3e}</span>'
            if best is not None else "—"
        )
        var_html = (
            f'<b>{str(closest.Model)}</b><span class="vr-result-sub">{int(closest.Hits)}/{int(closest.N)} vi phạm · kỳ vọng {float(closest.Expected_Hits):.1f}</span>'
            if closest is not None else "—"
        )
        st.markdown(
            '<div class="vr-panel"><ul class="vr-result-list">'
            f'<li><span class="vr-result-label">MSE thấp nhất</span><span class="vr-result-value">{best_html}</span></li>'
            f'<li><span class="vr-result-label">VaR 99% · tỷ lệ vi phạm gần danh nghĩa nhất</span><span class="vr-result-value">{var_html}</span></li>'
            f'<li><span class="vr-result-label">DM · Hybrid tốt hơn Baseline</span><span class="vr-result-value">{hybrid_sig} có ý nghĩa</span></li>'
            f'<li><span class="vr-result-label">DM · GRU tốt hơn Hybrid</span><span class="vr-result-value">{gru_sig} có ý nghĩa</span></li>'
            '</ul><div class="vr-muted" style="margin-top:.7rem">Mức ý nghĩa 5%, p-value hiệu chỉnh Holm. MSE và VaR đo hai khía cạnh khác nhau; không có một mô hình tốt nhất cho mọi mục đích.</div></div>',
            unsafe_allow_html=True,
        )

    section_header("Danh mục mô hình", "Các mô hình cơ sở và kiến trúc Hybrid trong khóa luận")
    model_grid(["GARCH", "APARCH", "FIAPARCH", "LSTM", "GRU", "GRU-GARCH", "GRU-APARCH", "GRU-FIAPARCH"])
    render_footer()
except Exception as exc:
    st.error(f"Không thể tải tổng quan: {type(exc).__name__}: {exc}")
