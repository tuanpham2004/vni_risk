import streamlit as st

from src.evaluation import read_model_scores, read_dm_results
from src.chart_components import render_echarts_bar, MODEL_COLORS
from src.ui_components import page_header, section_header, render_footer

page_header(
    "MODEL PERFORMANCE · STATISTICAL TESTS",
    "Đánh giá mô hình",
    "So sánh sai số dự báo và kết quả kiểm định Diebold–Mariano đã được xuất từ notebook.",
    "MSE · MAE · Diebold–Mariano · Holm adjustment",
)

try:
    scores = read_model_scores()
    sets = sorted(scores["Set"].dropna().unique()) if "Set" in scores else []
    chosen_set = st.selectbox(
        "Tập dữ liệu đánh giá", sets,
        index=sets.index("Test") if "Test" in sets else 0,
    ) if sets else None
    view = scores.loc[scores["Set"] == chosen_set].copy() if chosen_set else scores.copy()
    if view.empty:
        st.warning("Không có kết quả cho tập dữ liệu đã chọn.")
        st.stop()

    best_mse = view.loc[view.MSE.idxmin()]
    best_mae = view.loc[view.MAE.idxmin()]
    c1, c2, c3 = st.columns(3)
    c1.metric("Mô hình MSE thấp nhất", str(best_mse.Model))
    c2.metric("MSE tốt nhất", f"{best_mse.MSE:.6g}")
    c3.metric("MAE tốt nhất", f"{best_mae.MAE:.6g}", str(best_mae.Model))

    section_header("Bảng điểm mô hình", f"Tập {chosen_set} · N theo từng mô hình")
    st.dataframe(
        view.sort_values("MSE"), use_container_width=True, hide_index=True,
        column_config={
            "MSE": st.column_config.NumberColumn(format="%.8f"),
            "MAE": st.column_config.NumberColumn(format="%.6f"),
            "N": st.column_config.NumberColumn(format="%d"),
        },
    )

    left, right = st.columns(2, gap="large")
    with left:
        section_header("Mean Squared Error")
        mse_view = view.sort_values("MSE")
        render_echarts_bar(
            mse_view["Model"].astype(str).tolist(), mse_view["MSE"].astype(float).tolist(),
            orientation="horizontal", value_format="sci", decimals=3,
            colors=[MODEL_COLORS.get(str(m), "#3D5A80") for m in mse_view["Model"]],
            height=405, key="evaluation_mse_chart",
        )
    with right:
        section_header("Mean Absolute Error")
        mae_view = view.sort_values("MAE")
        render_echarts_bar(
            mae_view["Model"].astype(str).tolist(), mae_view["MAE"].astype(float).tolist(),
            orientation="horizontal", value_format="pct", decimals=3,
            colors=[MODEL_COLORS.get(str(m), "#3D5A80") for m in mae_view["Model"]],
            height=405, key="evaluation_mae_chart",
        )

    st.divider()
    section_header("Diebold–Mariano test", "Kết quả kiểm định được đọc trực tiếp từ dm_results.csv")
    dm = read_dm_results()
    st.dataframe(
        dm, use_container_width=True, hide_index=True,
        column_config={
            "DM": st.column_config.NumberColumn(format="%.4f"),
            "P_Value": st.column_config.NumberColumn(format="%.5f"),
            "P_Holm": st.column_config.NumberColumn(format="%.5f"),
        },
    )
    st.caption("DM trong notebook so sánh squared loss; sử dụng Newey–West HAC với 5 độ trễ, h=1 và hiệu chỉnh Holm cho các so sánh.")
    render_footer()
except Exception as exc:
    st.error(f"Không thể tải kết quả đánh giá: {type(exc).__name__}: {exc}")
