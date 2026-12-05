import pandas as pd

from src.forecast_history import recent_t1_forecasts


class FakeEngine:
    def __init__(self):
        self.dates = None

    def replay(self, history, dates):
        self.dates = pd.DatetimeIndex(dates)
        return pd.DataFrame(
            {"GARCH": [0.01] * len(dates), "FIAPARCH": [0.02] * len(dates)},
            index=self.dates,
        )


def test_recent_t1_forecasts_replays_latest_cutoffs_after_validation():
    dates = pd.bdate_range("2024-06-10", "2026-12-04")
    history = pd.DataFrame({"VN_Index": range(len(dates))}, index=dates)
    engine = FakeEngine()

    result = recent_t1_forecasts(history, engine, "2024-06-13", n=60)

    assert len(result) == 60
    assert result.index.min() > pd.Timestamp("2024-06-13")
    assert result.index.max() == history.index.max()
    assert engine.dates.equals(result.index)
    assert list(result.columns) == ["GARCH", "FIAPARCH"]


def test_recent_t1_forecasts_rejects_insufficient_cutoffs():
    dates = pd.bdate_range("2024-06-10", "2024-06-13")
    history = pd.DataFrame({"VN_Index": range(len(dates))}, index=dates)

    try:
        recent_t1_forecasts(history, FakeEngine(), "2024-06-13", n=60)
    except ValueError as exc:
        assert "Không đủ cutoff" in str(exc)
    else:
        raise AssertionError("Expected insufficient-cutoff validation")
