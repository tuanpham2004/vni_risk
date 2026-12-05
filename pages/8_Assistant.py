"""VNI-Risk research assistant: local Offline mode and Cloudflare AI Beta."""
from __future__ import annotations

import streamlit as st

from src.assistant import answer_question
from src.assistant_cloudflare import ask_cloudflare, CloudflareAssistantError

st.markdown(
    """
    <div class="vr-page-head">
      <div class="vr-page-copy">
        <div class="vr-kicker">RESEARCH ASSISTANT</div>
        <h1>Trợ lý AI VN-Risk</h1>
        <p>Hỏi đáp về luận văn, volatility forecasting, kết quả thực nghiệm và quản trị rủi ro VN-Index.</p>
      </div>
      <div class="vr-header-meta">Offline · Cloudflare Workers AI</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "offline_chat_messages" not in st.session_state:
    st.session_state.offline_chat_messages = []

settings_col, chat_col = st.columns([2, 5], gap="large")

with settings_col:
    st.subheader("Thiết lập")
    mode = st.radio(
        "Chế độ",
        options=["Offline", "AI Beta"],
        horizontal=True,
        key="assistant_mode",
    )

    selected_model = st.selectbox(
        "Mô hình mặc định",
        options=[
            "ALL", "GARCH", "APARCH", "FIAPARCH", "LSTM", "GRU",
            "GRU-GARCH", "GRU-APARCH", "GRU-FIAPARCH",
        ],
        format_func=lambda value: "Tất cả mô hình" if value == "ALL" else value,
        key="assistant_default_model",
    )
    confidence_label = st.radio(
        "Độ tin cậy VaR",
        options=["95%", "99%"],
        horizontal=True,
        index=1,
        key="assistant_confidence",
    )
    capital = st.number_input(
        "Vốn mô phỏng (VND)",
        min_value=0,
        value=100_000_000,
        step=10_000_000,
        format="%.0f",
        key="assistant_capital",
    )

    consent = False
    if mode == "AI Beta":
        st.caption("Model mục tiêu: Llama 3.3 70B · Cloudflare Workers AI")
        consent = st.checkbox(
            "Tôi đồng ý gửi câu hỏi, lịch sử hội thoại và ngữ cảnh nghiên cứu liên quan tới Cloudflare Workers AI để tạo câu trả lời.",
            key="assistant_cloudflare_consent",
        )
        st.caption(
            "AI Beta cần Internet. Python chuẩn bị dữ liệu liên quan; Cloudflare nhận câu hỏi và ngữ cảnh đó để diễn giải."
        )
    else:
        st.caption("Offline dùng Python và artifacts cục bộ. Không gọi dịch vụ AI bên ngoài.")

    if st.button("Xóa hội thoại", use_container_width=True):
        st.session_state.offline_chat_messages = []
        st.rerun()

    st.markdown("**Câu hỏi gợi ý**")
    suggestions = [
        "Giải thích Fiszeder và volatility target",
        "Tại sao nghiên cứu dùng Hybrid residual learning?",
        "Mô hình nào có MSE thấp nhất trên Test?",
        "So sánh GRU và GRU-FIAPARCH về MSE và VaR 99%",
        "Kết quả DM test và Holm cho biết điều gì?",
        "Tính VaR 99% của GRU-FIAPARCH với vốn 500 triệu",
    ]
    for index, suggestion in enumerate(suggestions):
        if st.button(suggestion, key=f"assistant_suggestion_{index}", use_container_width=True):
            st.session_state.assistant_pending_prompt = suggestion
            st.rerun()

with chat_col:
    st.subheader("Hội thoại")
    if mode == "AI Beta":
        st.info("AI Beta · Câu trả lời được tạo bởi Cloudflare Workers AI dựa trên context do VNI_Risk cung cấp.")
    else:
        st.info("Offline · Tra cứu kiến thức luận văn và dữ liệu/model artifacts cục bộ.")

    for message in st.session_state.offline_chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("table") is not None:
                st.dataframe(message["table"], use_container_width=True, hide_index=True)
            if message.get("sources"):
                with st.expander("Nguồn và bằng chứng", expanded=False):
                    for source in message["sources"]:
                        st.markdown(f"- {source}")
            if message.get("evidence_included"):
                with st.expander("Dữ liệu công cụ đã sử dụng", expanded=False):
                    st.json(message["evidence_included"])
                    st.caption(f"AI model: {message.get('model', 'Cloudflare Workers AI')}")

    pending = st.session_state.pop("assistant_pending_prompt", None)
    prompt = st.chat_input("Nhập câu hỏi về VN-Index, volatility, mô hình hoặc VaR...")
    if pending:
        prompt = pending

    if prompt:
        # Snapshot history before appending the current user message.
        history = [
            {"role": item["role"], "content": item["content"]}
            for item in st.session_state.offline_chat_messages[-8:]
            if item.get("role") in {"user", "assistant"}
        ]
        st.session_state.offline_chat_messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if mode == "Offline":
                with st.spinner("Đang tra cứu luận văn và artifacts cục bộ..."):
                    result = answer_question(prompt)
                st.markdown(result["answer"])
                if result.get("table") is not None:
                    st.dataframe(result["table"], use_container_width=True, hide_index=True)
                if result.get("sources"):
                    with st.expander("Nguồn và bằng chứng", expanded=False):
                        for source in result["sources"]:
                            st.markdown(f"- {source}")
                st.session_state.offline_chat_messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "table": result.get("table"),
                    "sources": result.get("sources", []),
                    "note": result.get("note"),
                    "mode": "Offline",
                })
            elif not consent:
                warning = "Bạn cần xác nhận đồng ý gửi câu hỏi và ngữ cảnh liên quan tới Cloudflare Workers AI trước khi sử dụng AI Beta."
                st.warning(warning)
                st.session_state.offline_chat_messages.append({
                    "role": "assistant",
                    "content": warning,
                    "mode": "AI Beta",
                })
            else:
                with st.spinner("Đang truy xuất dữ liệu VNI_Risk và hỏi Cloudflare Workers AI..."):
                    try:
                        result = ask_cloudflare(
                            question=prompt,
                            history=history,
                            defaults={
                                "model": selected_model,
                                "confidence": 0.95 if confidence_label == "95%" else 0.99,
                                "capital": float(capital) if capital > 0 else None,
                            },
                        )
                        st.markdown(result["answer"])
                        st.caption(f"Nguồn AI: {result['provider']} · Model: {result['model']}")
                        if result.get("sources"):
                            with st.expander("Nguồn và bằng chứng", expanded=False):
                                for source in result["sources"]:
                                    st.markdown(f"- {source}")
                        if result.get("evidence_included"):
                            with st.expander("Dữ liệu công cụ đã sử dụng", expanded=False):
                                st.json(result["evidence_included"])
                        st.session_state.offline_chat_messages.append({
                            "role": "assistant",
                            "content": result["answer"],
                            "sources": result.get("sources", []),
                            "evidence_included": result.get("evidence_included", []),
                            "model": result.get("model"),
                            "mode": "AI Beta",
                        })
                    except (CloudflareAssistantError, ValueError, FileNotFoundError) as exc:
                        error_text = f"Không thể hoàn thành yêu cầu AI Beta: {exc}"
                        st.error(error_text)
                        st.session_state.offline_chat_messages.append({
                            "role": "assistant",
                            "content": error_text,
                            "mode": "AI Beta",
                        })
                    except Exception as exc:
                        error_text = f"Lỗi không mong đợi ({type(exc).__name__}): {exc}"
                        st.error(error_text)
                        st.session_state.offline_chat_messages.append({
                            "role": "assistant",
                            "content": error_text,
                            "mode": "AI Beta",
                        })
