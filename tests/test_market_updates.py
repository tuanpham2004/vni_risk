from datetime import datetime, timezone, timedelta
import shutil
import pandas as pd

from config import MARKET_CSV, UPDATES_CSV
from src.market_updates import update
from src.prediction import normalize_market


def test_update_detects_no_new_session_without_network(tmp_path):
    base = normalize_market(pd.read_csv(MARKET_CSV))
    stored_path = tmp_path / "vnindex_updates.csv"
    shutil.copy2(UPDATES_CSV, stored_path)
    full = normalize_market(pd.read_csv(stored_path))
    history = pd.concat([base, full]).sort_index()
    last = history.index[-1]

    # Simulate the recent VNDirect overlap; the fake response contains no new date.
    recent = history.loc[history.index >= last - pd.Timedelta(days=14)]
    fake = pd.DataFrame({
        "Date": recent.index,
        "Close": recent["VN_Index"].to_numpy(),
        "Open": recent["Open"].to_numpy(),
        "High": recent["High"].to_numpy(),
        "Low": recent["Low"].to_numpy(),
        "Volume": recent["Volume"].to_numpy(),
    })

    def fake_fetch(start, end):
        return fake.copy()

    now = datetime(2026, 11, 30, 17, 0, tzinfo=timezone(timedelta(hours=7)))
    result = update(base=base, path=stored_path, now=now, fetch=fake_fetch)
    assert result["added"] == 0
    assert result["end"] == str(last.date())
