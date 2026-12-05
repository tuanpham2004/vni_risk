import json
import pandas as pd

from config import MODEL_DIR
from src.data_loader import load_history
from src.prediction import make_features
from src.chart_components import build_tv_document, series_from_frame



def test_market_charts_embed_all_history_not_only_default_one_year():
    history = load_history()

    config = json.loads(
        (MODEL_DIR / 'model_config.json').read_text(encoding='utf-8')
    )

    featured = make_features(
        history,
        float(config['fiszeder_scale'])
    )

    # Validate market history.
    assert not history.empty
    assert history.index.is_unique
    assert history.index.is_monotonic_increasing

    # Generate chart series from the complete history.
    close = series_from_frame(
        featured, 'VN_Index', name='VN-Index', kind='area'
    )
    volume = series_from_frame(
        featured, 'Volume', name='Khối lượng', kind='histogram'
    )
    log_return = series_from_frame(
        featured, 'r', name='Lợi suất log'
    )
    sigma = series_from_frame(
        featured, 'sigma_target', name='Sigma_Target'
    )

    # Check that charts contain all available observations.
    assert len(close['data']) == len(history)
    assert len(volume['data']) == len(history)
    assert len(log_return['data']) == len(history) - 1
    assert len(sigma['data']) == len(history) - 1

    # Check that chart dates match the actual history.
    first_date = history.index[0].strftime('%Y-%m-%d')
    last_date = history.index[-1].strftime('%Y-%m-%d')

    assert close['data'][0]['time'] == first_date
    assert close['data'][-1]['time'] == last_date
    assert volume['data'][0]['time'] == first_date
    assert volume['data'][-1]['time'] == last_date

    # Return and volatility start one observation after the first date.
    expected_feature_start = history.index[1].strftime('%Y-%m-%d')

    assert log_return['data'][0]['time'] == expected_feature_start
    assert sigma['data'][0]['time'] == expected_feature_start
    assert sigma['data'][-1]['time'] == last_date

    # Build charts with the complete historical data.
    document = build_tv_document([
        {
            'options': {
                'initialMonths': 12,
                'format': 'index',
                'height': 360,
                'group': 'market'
            },
            'series': [close]
        },
        {
            'options': {
                'initialMonths': 12,
                'format': 'volume',
                'height': 205,
                'group': 'market'
            },
            'series': [volume]
        },
        {
            'options': {
                'initialMonths': 12,
                'format': 'pct',
                'height': 205,
                'group': 'market'
            },
            'series': [log_return]
        },
        {
            'options': {
                'initialMonths': 12,
                'format': 'pct',
                'height': 265,
                'group': 'market'
            },
            'series': [sigma]
        },
    ], rows=[[0], [1, 2], [3]])

    # Ensure the charts embed the complete date range.
    assert first_date in document
    assert last_date in document
    assert document.count('"group":"market"') == 4


def test_lightweight_chart_keeps_source_interactions_and_range_toolbar():
    history = load_history()
    close = series_from_frame(history, 'VN_Index')
    document = build_tv_document([{'options': {'ranges': True}, 'series': [close]}])

    assert 'handleScale' in document and 'mouseWheel: true' in document
    assert 'pressedMouseMove: true' in document
    assert 'axisPressedMouseMove' in document
    assert 'Nhấp đúp: đặt lại' in document
    assert 'Tất cả' in document


def test_test_prediction_and_var_charts_have_full_test_dates():
    from src.evaluation import read_test_predictions
    from src.risk import historical_var_series

    predictions = read_test_predictions()
    assert len(predictions) == 390
    assert predictions.Date.min() == pd.Timestamp('2024-06-14')
    assert predictions.Date.max() == pd.Timestamp('2025-12-31')

    risk_series = historical_var_series(
        predictions, 'GRU-FIAPARCH', confidence=99, min_sigma=1e-6
    )
    assert len(risk_series) == len(predictions)
    assert risk_series.index.min() == pd.Timestamp('2024-06-14')
    assert risk_series.index.max() == pd.Timestamp('2025-12-31')
    assert risk_series['Violation'].dtype == bool
    assert risk_series['VaR_Threshold'].notna().all()
