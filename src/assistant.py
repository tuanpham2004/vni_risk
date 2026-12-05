"""Deterministic offline assistant: intent routing + thesis retrieval + tools."""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

import pandas as pd

from src.assistant_knowledge import KNOWLEDGE, GENERAL_HELP
from src import assistant_tools as tools


def normalize_text(text: str) -> str:
    text = (text or "").lower().replace("đ", "d")
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9%]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _contains_any(q: str, phrases: list[str]) -> bool:
    return any(normalize_text(p) in q for p in phrases)


def _phrase_in_text(text: str, phrase: str) -> bool:
    """Match a normalized whole word/phrase, never a substring of a longer model name."""
    phrase = normalize_text(phrase)
    if not phrase:
        return False
    pattern = r"(?<![a-z0-9])" + r"\s+".join(re.escape(part) for part in phrase.split()) + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


def _detect_model(q: str) -> Optional[str]:
    # Longest/specific model names first; whole-token matching prevents
    # APARCH from matching inside FIAPARCH and GRU inside hybrid names.
    order = ["GRU-FIAPARCH", "GRU-APARCH", "GRU-GARCH", "FIAPARCH", "APARCH", "GARCH", "LSTM", "GRU"]
    for model in order:
        aliases = tools.MODEL_ALIASES[model]
        if any(_phrase_in_text(q, alias) for alias in aliases):
            return model
    return None


def _extract_confidence(q: str, default: float = 0.99) -> float:
    if re.search(r"\b95\b", q) or "5%" in q or "alpha 5" in q or "tail 5" in q:
        return 0.95
    if re.search(r"\b99\b", q) or "1%" in q or "alpha 1" in q or "tail 1" in q:
        return 0.99
    return default


def _extract_capital(raw: str) -> Optional[float]:
    q = normalize_text(raw)
    # Common Vietnamese ways to express portfolio size.
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(ty|trieu|nghin)\b", q)
    if m:
        value = float(m.group(1).replace(",", "."))
        unit = m.group(2)
        return value * {"ty": 1_000_000_000, "trieu": 1_000_000, "nghin": 1_000}[unit]

    # Explicit grouped VND amounts, e.g. 500.000.000 or 500,000,000.
    m = re.search(r"\b(\d{1,3}(?:[.,]\d{3}){1,}|\d{7,})\b", raw)
    if m:
        digits = re.sub(r"\D", "", m.group(1))
        if digits:
            return float(digits)
    return None


def _result(answer: str, sources=None, table: Optional[pd.DataFrame] = None, note: Optional[str] = None):
    return {
        "answer": answer,
        "sources": sources or [],
        "table": table,
        "note": note,
    }


def retrieve_knowledge(question: str, limit: int = 3) -> list[dict]:
    """Retrieve the most relevant thesis notes using whole-token matching.

    Model names receive a specificity bonus so FIAPARCH notes cannot be
    displaced by generic APARCH keywords. This is deterministic retrieval,
    not a vector search or an LLM.
    """
    q = normalize_text(question)
    if not q:
        return []
    q_tokens = set(q.split())
    model = _detect_model(q)
    asks_parameters = _contains_any(q, [
        "tham so", "cac tham so", "parameters", "parameter", "he so uoc luong",
        "omega", "beta", "phi", "gamma", "delta", "fractional integration",
    ])
    ranked = []
    for item in KNOWLEDGE:
        score = 0
        for keyword in item.get("keywords", []):
            key = normalize_text(keyword)
            if not key:
                continue
            if _phrase_in_text(q, key):
                score += 7 if " " in key else 5
            elif len(key.split()) > 1:
                parts = set(key.split())
                overlap = len(parts & q_tokens) / len(parts)
                if overlap >= 0.75:
                    score += 1
        item_id = str(item.get("id", "")).lower()
        # Explicit model names dominate incidental shared vocabulary.
        if model and item_id in {model.lower(), f"{model.lower()}_parameters"}:
            score += 14
        if asks_parameters and item_id.endswith("_parameters"):
            score += 12
        if score:
            ranked.append((score, item))
    ranked.sort(key=lambda pair: (pair[0], len(str(pair[1].get("title", "")))), reverse=True)
    return [item for score, item in ranked[:max(1, limit)] if score >= 5]


def _knowledge_answer(q: str):
    matches = retrieve_knowledge(q, limit=1)
    if not matches:
        return None
    best = matches[0]
    return _result(best["answer"], best.get("sources", []))


def answer_question(question: str) -> dict:
    """Answer one user question. No LLM or external network calls are made."""
    raw = (question or "").strip()
    q = normalize_text(raw)
    if not q:
        return _result("Bạn hãy nhập câu hỏi để mình hỗ trợ.")

    if _contains_any(q, ["xin chao", "chao chatbot", "hello", "hi vn risk", "ban la ai"]):
        return _result(GENERAL_HELP, ["Chức năng Offline của VNI_Risk"])
    if _contains_any(q, ["huong dan", "ban lam duoc gi", "co the hoi gi", "help"]):
        return _result(
            GENERAL_HELP + "\n\nBạn có thể hỏi về GK/Fiszeder, 8 đặc trưng, GARCH/APARCH/FIAPARCH, LSTM/GRU, Hybrid/λ, MSE/MAE, DM test, VaR và kết quả backtesting; hoặc hỏi dữ liệu thị trường/dự báo đang lưu trong project.",
            ["Chức năng Offline của VNI_Risk"],
        )

    # Saved econometric parameters: return values from the actual project artifact.
    selected_parameter_model = _detect_model(q)
    asks_parameters = _contains_any(q, [
        "tham so", "cac tham so", "parameter", "parameters", "he so uoc luong",
        "omega", "beta", "phi", "gamma", "delta",
    ])
    if selected_parameter_model in {"GARCH", "APARCH", "FIAPARCH"} and asks_parameters:
        try:
            parameter_table = tools.model_parameters(selected_parameter_model)
            note = _knowledge_answer(q)
            answer = note["answer"] if note else f"Các tham số đã lưu của {selected_parameter_model} được đọc từ econometric_params.csv."
            answer += "\n\nBảng dưới đây là giá trị trong artifacts hiện tại của VNI_Risk; chatbot không ước lượng lại mô hình."
            return _result(
                answer,
                ["VNI_Risk: models/econometric_params.csv", "VNI_Risk: src/prediction.py: econometric_paths()", *(note["sources"] if note else [])],
                parameter_table,
            )
        except Exception as exc:
            return _result(f"Không đọc được tham số {selected_parameter_model}: {type(exc).__name__}: {exc}", ["VNI_Risk: models/econometric_params.csv"])

    # Live portfolio VaR is handled before generic VaR concept questions.
    asks_var_calc = _contains_any(q, ["tinh var", "var t 1", "var cho", "var cua", "danh muc", "von ", "portfolio"])
    if asks_var_calc and "backtest" not in q and "kiem dinh" not in q:
        confidence = _extract_confidence(q)
        model = _detect_model(q)
        capital = _extract_capital(raw)
        try:
            res = tools.current_var(capital, confidence, model)
            table = res["table"].copy()
            table["Confidence"] = table["Confidence"].map(lambda x: f"{float(x)*100:.0f}%")
            table["Sigma"] = table["Sigma"].map(lambda x: f"{float(x):.6f}")
            table["Mean_Return"] = table["Mean_Return"].map(lambda x: f"{float(x):.6f}")
            table["VaR_Threshold"] = table["VaR_Threshold"].map(lambda x: f"{float(x):.4%}")
            if capital is not None:
                table["VaR_VND"] = table["VaR_VND"].map(lambda x: f"{float(x):,.0f} VND")
                cap_text = f"với giá trị danh mục {capital:,.0f} VND"
            else:
                table = table.drop(columns=["VaR_VND"], errors="ignore")
                cap_text = "chưa quy đổi thành số tiền vì bạn chưa cung cấp giá trị danh mục"
            model_text = model or "tất cả mô hình"
            answer = (
                f"Đã tính VaR một phiên tại cutoff **{res['cutoff']}**, mức tin cậy **{confidence*100:.0f}%**, "
                f"cho **{model_text}**, {cap_text}.\n\n"
                "VaR được tính bằng hàm chuẩn của project theo giả định lợi suất chuẩn; đây là ngưỡng tham khảo, không phải mức lỗ tối đa được bảo đảm."
            )
            return _result(answer, ["VNI_Risk: PredictionEngine", "VNI_Risk: src/risk.py – forecast_var_table()", "Luận văn, mục 3.4.2, trang 15–16"], table)
        except Exception as exc:
            return _result(f"Mình chưa thể tính VaR: {type(exc).__name__}: {exc}", ["VNI_Risk: models/ và data/"])

    # Market query uses the merged local dataset (base + validated updates).
    asks_latest_market = (
        _contains_any(q, ["gia moi nhat", "vn index hien tai", "vnindex hien tai", "phien moi nhat", "du lieu moi nhat", "thi truong hien tai"])
        or (("vn index" in q or "vnindex" in q) and _contains_any(q, ["moi nhat", "hien tai", "bao nhieu", "gia hom nay"]))
    )
    if asks_latest_market:
        try:
            m = tools.market_summary()
            answer = (
                f"Dữ liệu cục bộ mới nhất đang có đến **{m['date']}** ({m['sessions']:,} phiên, từ {m['start_date']}).\n\n"
                f"- VN-Index đóng cửa: **{m['close']:,.2f}** ({m['change_pct']:+.2f}% so với phiên trước).\n"
                f"- Open / High / Low: {m['open']:,.2f} / {m['high']:,.2f} / {m['low']:,.2f}.\n"
                f"- GK volatility: **{m['sigma_gk']:.4%}**.\n"
                f"- Sigma_Target: **{m['sigma_target']:.4%}**.\n\n"
                "Đây là phiên cuối trong dữ liệu đã lưu trên máy, không phải giá realtime."
            )
            return _result(answer, ["VNI_Risk: data/market_data.csv + data/updates/vnindex_updates.csv", "src/prediction.py: make_features()"])
        except Exception as exc:
            return _result(f"Không đọc được dữ liệu thị trường: {type(exc).__name__}: {exc}")

    # Model scores from the actual project artifact.
    if _contains_any(q, ["mse", "mae", "model nao tot nhat", "mo hinh nao tot", "sai so du bao", "xep hang mo hinh"]):
        metric = "MAE" if "mae" in q and "mse" not in q else "MSE"
        set_name = "Validation" if "validation" in q else "Test"
        try:
            ranked = tools.model_scores(set_name=set_name, metric=metric)
            display = ranked[["Model", "MSE", "MAE"]].copy()
            display["MSE"] = display["MSE"].map(lambda x: f"{x:.8f}")
            display["MAE"] = display["MAE"].map(lambda x: f"{x:.6f}")
            best = ranked.iloc[0]
            answer = (
                f"Trên tập **{set_name}**, mô hình có {metric} thấp nhất trong artifacts hiện tại là **{best['Model']}** "
                f"({metric} = {best[metric]:.8g}). Bảng dưới đây được sắp xếp tăng dần theo {metric}. "
                "MSE/MAE đo point forecast loss; chưa đủ để kết luận mô hình tốt hơn có ý nghĩa thống kê. Hãy xem thêm DM test và VaR backtesting."
            )
            return _result(answer, [f"VNI_Risk: results/model_scores.csv", "Luận văn, Bảng 1, trang 21", "Luận văn, mục 3.4.1, trang 14"], display)
        except Exception as exc:
            return _result(f"Không đọc được bảng model scores: {type(exc).__name__}: {exc}")

    # DM test results.
    if _contains_any(q, ["diebold", "mariano", "dm test", "holm", "y nghia thong ke"]):
        try:
            df = tools.dm_results()
            cols = [c for c in ["Group", "Reference", "Better_Model", "DM", "P_Value", "P_Holm", "Significant"] if c in df]
            display = df[cols].copy()
            answer = (
                "Bảng DM được đọc từ artifacts của project. Theo kết quả luận văn, cả ba Hybrid cải thiện có ý nghĩa so với baseline kinh tế lượng sau Holm adjustment "
                "(P_Holm < 0.05). Ngược lại, các so sánh GRU với Hybrid có P_Holm > 0.05; vì vậy chưa đủ bằng chứng thống kê để kết luận GRU vượt trội các Hybrid."
            )
            return _result(answer, ["VNI_Risk: results/dm_results.csv", "Luận văn, mục 4.2.5, trang 27", "Bảng 4, trang 27"], display)
        except Exception as exc:
            return _result(f"Không đọc được kết quả DM: {type(exc).__name__}: {exc}")

    # Historical VaR backtest table. Map 95% confidence -> alpha 5%; 99% -> alpha 1%.
    if _contains_any(q, ["backtest", "kupiec", "christoffersen", "vi pham var", "ty le vi pham", "conditional coverage", "independence test"]):
        alpha = None
        if "95" in q or "5%" in q or "alpha 0 05" in q:
            alpha = 0.05
        elif "99" in q or "1%" in q or "alpha 0 01" in q:
            alpha = 0.01
        try:
            df = tools.var_backtest(alpha)
            display = df.copy()
            if "alpha" in display:
                display["Confidence"] = ((1.0 - pd.to_numeric(display["alpha"])) * 100).map(lambda x: f"{x:.0f}%")
                display = display.drop(columns=["alpha"])
            answer = (
                "Đây là kết quả backtesting trên tập Test được đọc từ `var_backtest.csv`. "
                "Confidence 95% tương ứng tail probability α = 5%; confidence 99% tương ứng α = 1%. "
                "Khi đọc p-value, theo ngưỡng 5% của luận văn: p-value < 0.05 là bằng chứng bác bỏ giả thuyết H₀ tương ứng. "
                "Kupiec kiểm tra unconditional coverage; Independence kiểm tra sự phụ thuộc của violations; Conditional Coverage kết hợp hai điều kiện."
            )
            sources = ["VNI_Risk: results/var_backtest.csv", "Luận văn, mục 3.4.2–3.4.4, trang 15–18"]
            if alpha == 0.05:
                sources.append("Luận văn, Bảng 2, trang 24")
            elif alpha == 0.01:
                sources.append("Luận văn, Bảng 3, trang 25")
            return _result(answer, sources, display)
        except Exception as exc:
            return _result(f"Không đọc được VaR backtest: {type(exc).__name__}: {exc}")

    # Current forecast: lazy-load saved network artifacts only if explicitly requested.
    if _contains_any(q, ["du bao t 1", "sigma t 1", "sigma du bao", "du bao phien ke tiep", "forecast hien tai", "du bao moi nhat"]):
        try:
            res = tools.current_forecast()
            display = res["table"][["Model", "Sigma_pct"]].copy()
            display["Sigma_pct"] = display["Sigma_pct"].map(lambda x: f"{x:.4f}%")
            answer = (
                f"Đây là dự báo sigma cho phiên kế tiếp tại cutoff **{res['cutoff']}**, sử dụng artifacts đã huấn luyện. "
                f"Rolling mean 60 phiên dùng trong tính VaR là **{res['rolling_mean']:.5%}**. "
                "Ứng dụng chỉ chạy inference, không train lại mô hình khi hỏi câu này."
            )
            return _result(answer, ["VNI_Risk: models/ và src/prediction.py – PredictionEngine.forecast()", "Luận văn, mục 3.3.4–3.3.6, trang 10–13"], display)
        except Exception as exc:
            return _result(f"Không chạy được inference: {type(exc).__name__}: {exc}", ["VNI_Risk: models/model_config.json và model artifacts"])

    # Explicit model-comparison questions should not be captured by one single-model FAQ.
    if _contains_any(q, ["khac nhau", "so sanh", "phan biet"]) and "garch" in q and "aparch" in q:
        answer = (
            "**GARCH** mô hình hóa volatility clustering thông qua cú sốc bình phương trễ và phương sai có điều kiện trễ; "
            "đặc tả chuẩn xử lý cú sốc dương/âm đối xứng. **APARCH** mở rộng bằng tham số bất đối xứng γ và power parameter δ, "
            "nên có thể phản ánh leverage effect và biến đổi lũy thừa volatility linh hoạt hơn. **FIAPARCH** bổ sung fractional integration d "
            "để mô tả long memory. Đây là khác biệt về cấu trúc mô hình; mô hình tốt hơn trong thực nghiệm cần xem MSE/MAE, DM và VaR backtesting."
        )
        return _result(answer, ["Luận văn, mục 3.3.1–3.3.3, trang 8–10"])

    if "fiaparch" in q and _contains_any(q, ["tro ve aparch", "ve aparch", "d = 0", "d bang 0", "khi nao" ]):
        return _result(
            "Theo luận văn, FIAPARCH trở về APARCH khi tham số fractional integration **d = 0**. "
            "Thành phần fractional integration khi đó không còn tạo cấu trúc long-memory; phần còn lại là APARCH.",
            ["Luận văn, mục 3.3.3, trang 9–10"],
        )

    # Curated thesis knowledge retrieval.
    knowledge = _knowledge_answer(q)
    if knowledge:
        return knowledge

    return _result(
        "Mình chưa tìm thấy câu trả lời phù hợp trong kho kiến thức offline của luận văn. "
        "Bạn có thể hỏi cụ thể về GK/Fiszeder, feature lookback 60×8, GARCH/APARCH/FIAPARCH, LSTM/GRU, Hybrid residual và λ, "
        "MSE/MAE, Diebold–Mariano, VaR/Kupiec/Christoffersen, kết quả Test hoặc hạn chế nghiên cứu.\n\n"
        "Mình không tự suy diễn ngoài luận văn và artifacts hiện có.",
        ["Kho kiến thức offline được biên soạn từ luận văn K224141704_Pham_Huynh_Minh_Tuan.docx"],
    )
