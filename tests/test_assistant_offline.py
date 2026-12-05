from src.assistant import normalize_text, answer_question
from src.assistant_knowledge import KNOWLEDGE
from src.assistant_tools import model_scores, var_backtest


def test_vietnamese_normalization():
    assert normalize_text("Dự báo biến động") == "du bao bien dong"


def test_knowledge_base_has_core_thesis_topics():
    ids = {item["id"] for item in KNOWLEDGE}
    for expected in {"gk", "fiszeder", "hybrid", "lambda", "dm", "var", "limitations"}:
        assert expected in ids


def test_offline_gk_answer_has_thesis_source():
    result = answer_question("Garman Klass volatility proxy là gì?")
    assert "Garman" in result["answer"]
    assert any("trang 7" in source for source in result["sources"])


def test_model_scores_read_actual_project_artifact():
    df = model_scores("Test", "MSE")
    assert not df.empty
    assert df.iloc[0]["Model"] == "GRU"
    assert float(df.iloc[0]["MSE"]) < float(df.iloc[-1]["MSE"])


def test_var_backtest_has_two_tail_levels():
    df = var_backtest()
    assert {0.01, 0.05}.issubset(set(df["alpha"].round(2)))


def test_latest_market_question_routes_to_local_market_data():
    result = answer_question("VN-Index mới nhất là bao nhiêu?")
    assert "Dữ liệu cục bộ mới nhất" in result["answer"]
    assert "VN-Index đóng cửa" in result["answer"]


def test_fiaparch_reduction_condition():
    result = answer_question("FIAPARCH trở về APARCH khi nào?")
    assert "d = 0" in result["answer"]


def test_assistant_page_is_registered_in_navigation():
    from pathlib import Path
    app_source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    assert 'pages/8_Assistant.py' in app_source
    assert 'Trợ lý nghiên cứu' in app_source
