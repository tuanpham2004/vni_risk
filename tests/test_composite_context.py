from src.assistant_cloudflare import build_research_context


def test_composite_query_loads_scores_both_var_levels_and_dm():
    question = "Mô hình nào có kết quả dự báo tốt nhất và phòng ngừa rủi ro tốt nhất?"
    context, sources = build_research_context(question)

    assert "model_scores" in context
    assert "rows_by_split" in context["model_scores"]
    assert "Test" in context["model_scores"]["rows_by_split"]
    assert "Validation" in context["model_scores"]["rows_by_split"]

    assert "var_backtest_by_confidence" in context
    assert len(context["var_backtest_by_confidence"]["95"]) > 0
    assert len(context["var_backtest_by_confidence"]["99"]) > 0

    assert "dm_results" in context
    assert len(context["dm_results"]["rows"]) == 6

    findings = context["composite_evaluation"]
    assert findings["forecast_accuracy_test"]["best_mse_model"] == "GRU"
    assert findings["forecast_accuracy_test"]["best_mae_model"] == "GRU"
    assert findings["risk_coverage_by_confidence"]["99"]["eligible_models"] == ["FIAPARCH"]
    assert findings["risk_coverage_by_confidence"]["99"]["closest_eligible_model"] == "FIAPARCH"
    assert "results/model_scores.csv" in sources
    assert "results/var_backtest.csv" in sources
    assert "results/dm_results.csv" in sources


def test_composite_context_does_not_mislabel_gru_99pct_kupiec_as_hybrid():
    question = "Mô hình nào có kết quả dự báo tốt nhất và phòng ngừa rủi ro tốt nhất?"
    context, _ = build_research_context(question)
    rows = context["var_backtest_by_confidence"]["99"]
    gru = next(row for row in rows if row["Model"] == "GRU")
    fiaparch = next(row for row in rows if row["Model"] == "FIAPARCH")
    assert abs(float(gru["Kupiec_p"]) - 0.0002626635) < 1e-10
    assert abs(float(fiaparch["Kupiec_p"]) - 0.3219920867) < 1e-10


def test_composite_context_mentions_distinct_objectives():
    context, _ = build_research_context(
        "Mô hình nào dự báo volatility tốt nhất và quản trị rủi ro tốt nhất?"
    )
    note = context["composite_evaluation"]["overall_conclusion_guardrail"]
    assert "Do not declare one universal best model" in note
