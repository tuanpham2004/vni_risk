"""VN-Risk AI Streamlit application entry point."""
import streamlit as st

from src.ui import render_sidebar
from src.ui_components import inject_app_style

st.set_page_config(
    page_title="VN-Risk AI | Volatility & Risk Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help": "https://docs.streamlit.io/",
        "Report a bug": None,
        "About": "VN-Risk AI — nghiên cứu dự báo volatility và quản trị rủi ro VN-Index.",
    },
)

inject_app_style()
render_sidebar()

pages = [
    st.Page("pages/1_Overview.py", title="Tổng quan", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Market.py", title="Thị trường", icon=":material/candlestick_chart:"),
    st.Page("pages/3_Methodology.py", title="Phương pháp", icon=":material/account_tree:"),
    st.Page("pages/4_Forecast.py", title="Dự báo T+1", icon=":material/monitoring:"),
    st.Page("pages/5_Historical.py", title="Dự báo lịch sử", icon=":material/history:"),
    st.Page("pages/6_Risk_Management.py", title="Quản trị rủi ro", icon=":material/shield:") ,
    st.Page("pages/7_Model_Evaluation.py", title="Đánh giá mô hình", icon=":material/analytics:"),
    st.Page("pages/8_Assistant.py", title="Trợ lý nghiên cứu", icon=":material/chat:"),
]

navigation = st.navigation(pages, position="sidebar", expanded=True)
navigation.run()
