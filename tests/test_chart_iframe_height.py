from src.chart_components import recommended_tv_iframe_height


def test_overview_bare_chart_respects_existing_height_budget():
    charts = [{"bare": True, "height": 315, "series": [{"id": "close"}]}]
    assert recommended_tv_iframe_height(charts) >= 373


def test_forecast_eight_model_chart_reserves_external_legend_and_axis():
    charts = [{"title": "T+1", "height": 350, "series": [{"id": str(i)} for i in range(8)]}]
    # 350 plot + panel/toolbar space + wrapped legend + safety margin
    assert recommended_tv_iframe_height(charts) >= 524


def test_historical_chart_is_taller_than_old_fixed_iframe():
    charts = [{"title": "History", "height": 455, "series": [{"id": str(i)} for i in range(3)]}]
    assert recommended_tv_iframe_height(charts) > 540


def test_multirow_market_chart_height_accounts_for_each_row():
    charts = [
        {"title": "Close", "height": 360, "series": [{"id": "close"}]},
        {"title": "Volume", "height": 205, "series": [{"id": "volume"}]},
        {"title": "Return", "height": 205, "series": [{"id": "return"}]},
        {"title": "Sigma", "height": 265, "series": [{"id": "sigma"}]},
    ]
    height = recommended_tv_iframe_height(charts, rows=[[0], [1, 2], [3]])
    assert height >= (360 + 112 + 205 + 112 + 265 + 112 + 24 + 20)
