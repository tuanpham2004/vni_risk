"""Build a rolling history of genuine one-step-ahead model forecasts."""
from __future__ import annotations

import pandas as pd


def recent_t1_forecasts(history: pd.DataFrame, engine, validation_end: str, n: int = 60) -> pd.DataFrame:
    """Replay T+1 forecasts at the latest valid cutoff dates.

    A cutoff is eligible only after the model's validation period. The model
    replay uses features available at each cutoff and returns one forecast row
    per cutoff; it does not reuse the static held-out test prediction file.
    """
    if history is None or history.empty:
        raise ValueError("Không có dữ liệu thị trường để dựng lịch sử dự báo.")
    if n < 2:
        raise ValueError("Số cutoff cần dựng phải từ 2 trở lên.")

    floor = pd.Timestamp(validation_end)
    dates = history.index[history.index > floor][-n:]
    if len(dates) < 2:
        raise ValueError("Không đủ cutoff sau Validation để dựng lịch sử dự báo T+1.")

    replay = engine.replay(history, dates)
    if replay is None or replay.empty:
        raise ValueError("Mô hình không trả về dữ liệu replay.")
    replay = replay.copy().sort_index()
    replay.index.name = "Date"
    if replay.index.max() != dates[-1]:
        raise ValueError("Ngày cuối của chuỗi dự báo không khớp phiên dữ liệu mới nhất.")
    return replay
