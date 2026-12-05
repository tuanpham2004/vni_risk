"""Shared Streamlit helpers, cached data/model access, and update control."""
from __future__ import annotations

import numpy as np
import streamlit as st

from config import MODEL_DIR
from src.data_loader import load_history, data_file_signature
from src.market_updates import update as update_market
from src.prediction import PredictionEngine
from src.ui_components import format_vi_number


@st.cache_data(show_spinner=False)
def _cached_history(base_mtime: float, updates_mtime: float):
    # File modification times invalidate cached history after an update.
    return load_history()


def get_history():
    base_mtime, updates_mtime = data_file_signature()
    return _cached_history(base_mtime, updates_mtime)


@st.cache_resource(show_spinner="Đang nạp các mô hình đã huấn luyện...")
def get_engine():
    return PredictionEngine(MODEL_DIR)


def get_forecast_check():
    engine = get_engine()

    def check(history):
        table, mu = engine.forecast(history)
        if not np.isfinite(table["Sigma"].to_numpy(dtype=float)).all():
            raise ValueError("Dự báo chứa NaN hoặc Inf; không lưu dữ liệu mới.")
        if not np.isfinite(float(mu)):
            raise ValueError("Rolling mean không hữu hạn; không lưu dữ liệu mới.")

    return check


def render_sidebar(pages):
    """Render branded sidebar and safe manual data refresh control."""
    st.sidebar.markdown(
        '''<div style="display:flex;align-items:center;gap:11px;padding:.55rem .15rem .9rem">
          <div style="width:42px;height:42px;display:grid;place-items:center;border-radius:7px;
            background:#F3F2EE;font-size:1.18rem;font-weight:850;color:#1D1C1A;
            box-shadow:none">VR</div>
          <div><div style="font-size:1.05rem;font-weight:800;color:#F3F2EE;letter-spacing:-.03em">VN-Risk AI</div>
          <div style="font-size:.68rem;color:#8A867E;letter-spacing:.06em">VOLATILITY · RISK · ANALYTICS</div></div>
        </div>''',
        unsafe_allow_html=True,
    )

    try:
        history = get_history()
        if history.empty:
            raise ValueError("Dataset chưa có phiên giao dịch.")
        last_date = history.index[-1]
        st.sidebar.markdown(
            f'''<div style="background:rgba(243,242,238,.075);border:1px solid rgba(243,242,238,.11);
              border-radius:7px;padding: .8rem .85rem;margin:.1rem 0 .85rem">
              <div style="font-size:.67rem;color:#A9B9CC;text-transform:uppercase;letter-spacing:.1em;font-weight:750">DỮ LIỆU THỊ TRƯỜNG</div>
              <div style="font-size:1.23rem;color:#F3F2EE;font-weight:800;margin:.25rem 0">{format_vi_number(history['VN_Index'].iloc[-1], 2)}</div>
              <div style="font-size:.76rem;color:#BDB9B0">VN-Index · Phiên {last_date:%d/%m/%Y}</div>
              <div style="font-size:.7rem;color:#8A867E;margin-top:.35rem">{len(history):,} phiên dữ liệu đã nạp</div>
            </div>''',
            unsafe_allow_html=True,
        )

        # Custom navigation: brand is always displayed above the modules.
        st.sidebar.markdown(
            '<div style="font-size:.67rem;color:#8A867E;'
            'font-weight:750;letter-spacing:.12em;'
            'margin:.25rem .25rem .45rem;">MODULES</div>',
            unsafe_allow_html=True,
        )

        for page in pages:
            st.sidebar.page_link(
                page,
                use_container_width=True,
            )

        st.sidebar.divider()

    except Exception as exc:
        st.sidebar.error(f"Không đọc được dữ liệu: {type(exc).__name__}: {exc}")

    if st.sidebar.button("↻  Cập nhật giá VN-Index", use_container_width=True, type="primary"):
        try:
            with st.sidebar.status("Đang lấy và kiểm tra dữ liệu...", expanded=True) as status:
                summary = update_market(check_forecast=get_forecast_check())
                status.update(label="Đã kiểm tra xong", state="complete")
            _cached_history.clear()
            if summary["added"]:
                st.sidebar.success(
                    f"Đã thêm {summary['added']} phiên mới. Dữ liệu đến {summary['end']}."
                )
                st.session_state.pop("forecast_done", None)
                st.session_state.pop("forecast_table", None)
            else:
                st.sidebar.info(f"Không có phiên mới. Dữ liệu vẫn đến {summary['end']}.")
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Cập nhật thất bại: {type(exc).__name__}: {exc}")

    st.sidebar.markdown(
        '<div style="font-size:.69rem;color:#8A867E;line-height:1.55;margin-top:.45rem">'
        'Nguồn giá: VNDirect DChart · Dữ liệu ngày đã hoàn tất phiên. '
        'File dữ liệu nghiên cứu gốc được giữ nguyên.</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.divider()
    st.sidebar.caption("Mô hình: 3 kinh tế lượng · 2 Deep Learning · 3 Hybrid")
