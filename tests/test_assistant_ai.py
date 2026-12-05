from src.assistant import _detect_model, _knowledge_answer, answer_question, normalize_text, retrieve_knowledge
from src.assistant_cloudflare import build_research_context
from src.assistant_tools import model_parameters


def test_fiaparch_is_not_confused_with_aparch():
    q = normalize_text("Các tham số của FIAPARCH")
    assert _detect_model(q) == "FIAPARCH"
    matches = retrieve_knowledge("Các tham số của FIAPARCH", limit=3)
    assert matches
    assert matches[0]["id"] == "fiaparch_parameters"
    result = _knowledge_answer(q)
    assert result is not None
    assert "fractional" in result["answer"].lower()
    assert "FIAPARCH" in result["answer"]
    assert "APARCH mở rộng GARCH" not in result["answer"]


def test_fiaparch_parameter_values_are_read_from_saved_artifact():
    frame = model_parameters("FIAPARCH")
    parameters = set(frame["Parameter"].astype(str))
    assert {"mu", "omega", "beta", "phi", "d", "gamma", "delta"}.issubset(parameters)
    values = frame.set_index("Parameter")["Value"]
    assert float(values["d"]) == 0.4515


def test_offline_fiaparch_parameter_question_returns_parameter_table():
    result = answer_question("Các tham số của FIAPARCH")
    assert result["table"] is not None
    assert set(result["table"]["Parameter"]) >= {"omega", "beta", "phi", "d", "gamma", "delta"}
    assert any("econometric_params.csv" in source for source in result["sources"])


def test_cloudflare_context_contains_specific_fiaparch_evidence():
    context, sources = build_research_context("Các tham số của FIAPARCH")
    assert "econometric_model_parameters" in context
    assert "thesis_knowledge" in context
    assert context["thesis_knowledge"][0]["id"] == "fiaparch_parameters"
    assert "models/econometric_params.csv" in sources
    rows = context["econometric_model_parameters"]["values"]["FIAPARCH"]
    assert {r["Parameter"] for r in rows} >= {"omega", "beta", "phi", "d", "gamma", "delta"}


def test_hybrid_model_name_is_matched_before_base_names():
    assert _detect_model(normalize_text("GRU-FIAPARCH")) == "GRU-FIAPARCH"


def test_aparch_query_still_retrieves_aparch_note():
    result = _knowledge_answer(normalize_text("APARCH có tham số gamma và delta như thế nào?"))
    assert result is not None
    assert "APARCH mở rộng GARCH" in result["answer"]
