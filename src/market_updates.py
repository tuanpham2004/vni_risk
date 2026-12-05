"""Fetch and safely append completed VN-Index sessions from VNDirect DChart.

This follows the original project's market_updates.py logic:
- VNDirect public chart endpoint (unofficial, no API key in this code).
- Daily VNINDEX bars.
- Harmonize OHLCV to the research dataset convention.
- Verify overlapping Close values before appending new sessions.
- Never overwrite data/market_data.csv.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_DIR, MARKET_CSV, UPDATES_CSV
from src.prediction import normalize_market, append_new

SOURCE_NAME = "VNDirect dchart (công khai, không chính thức)"
SOURCE_URL = "https://dchart-api.vndirect.com.vn/dchart/history"
COLUMNS = ["Date", "VN_Index", "Open", "High", "Low", "Volume"]
VN_TZ = timezone(timedelta(hours=7))
SESSION_FINAL_AFTER = (15, 30)


def fetch_vndirect(start, end, timeout: int = 20) -> pd.DataFrame:
    """Fetch daily VNINDEX bars between start and end (inclusive)."""
    params = {
        "resolution": "D",
        "symbol": "VNINDEX",
        "from": int(pd.Timestamp(start).tz_localize("UTC").timestamp()),
        "to": int((pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize("UTC").timestamp()),
    }
    query_url = f"{SOURCE_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(
        query_url,
        headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ConnectionError(f"Nguồn giá từ chối yêu cầu (HTTP {exc.code}).") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ConnectionError("Không kết nối được nguồn giá VNDirect.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("VNDirect không trả về JSON hợp lệ.") from exc

    if payload.get("s") == "no_data":
        return pd.DataFrame(columns=["Date", "Close", "Open", "High", "Low", "Volume"])
    if payload.get("s") != "ok":
        raise ValueError(f"Nguồn giá trả về trạng thái không hợp lệ: {payload.get('s')}")

    required = ["t", "c", "o", "h", "l", "v"]
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Phản hồi VNDirect thiếu trường: {missing}")
    lengths = {len(payload[key]) for key in required}
    if len(lengths) != 1:
        raise ValueError("Các mảng dữ liệu VNDirect không cùng độ dài.")

    frame = pd.DataFrame({
        "Date": pd.to_datetime(payload["t"], unit="s").normalize(),
        "Close": payload["c"],
        "Open": payload["o"],
        "High": payload["h"],
        "Low": payload["l"],
        "Volume": payload["v"],
    })
    return frame.drop_duplicates("Date").sort_values("Date").reset_index(drop=True)


def harmonize(raw: pd.DataFrame, previous_close: float) -> pd.DataFrame:
    """Apply the exact OHLCV convention used by the supplied original project."""
    raw = raw.sort_values("Date").reset_index(drop=True)
    prev = raw["Close"].shift(1).fillna(previous_close).astype(float)
    out = pd.DataFrame({
        "Date": raw["Date"],
        "VN_Index": raw["Close"].astype(float).round(2),
        # The source project uses previous close for Open in this harmonization.
        "Open": prev.round(2),
        "High": np.maximum(raw["High"].astype(float), prev).round(2),
        "Low": np.minimum(raw["Low"].astype(float), prev).round(2),
        "Volume": (raw["Volume"].astype(float) / 1e4).round() * 1e4,
    })
    out["High"] = out[["High", "Open", "VN_Index"]].max(axis=1)
    out["Low"] = out[["Low", "Open", "VN_Index"]].min(axis=1)
    return out


def drop_unfinished_session(frame: pd.DataFrame, now=None) -> pd.DataFrame:
    """Exclude today's bar until after 15:30 Vietnam time."""
    now = now or datetime.now(VN_TZ)
    today = pd.Timestamp(now.date())
    if (now.hour, now.minute) < SESSION_FINAL_AFTER:
        return frame.loc[frame["Date"] < today]
    return frame.loc[frame["Date"] <= today]


def read_updates(path: Path = UPDATES_CSV) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path, parse_dates=["Date"])
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"File cập nhật thiếu cột: {sorted(missing)}")
    return df[COLUMNS].sort_values("Date").reset_index(drop=True)


def merge_history(base: pd.DataFrame, updates: pd.DataFrame) -> pd.DataFrame:
    if updates.empty:
        return base
    return append_new(base, normalize_market(updates))


def load_base() -> pd.DataFrame:
    if not MARKET_CSV.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu gốc: {MARKET_CSV}")
    return normalize_market(pd.read_csv(MARKET_CSV))


def update(base=None, path: Path = UPDATES_CSV, now=None,
           fetch=fetch_vndirect, check_forecast=None) -> dict:
    """Fetch, overlap-check, harmonize, optionally forecast-check, then save."""
    base = load_base() if base is None else base
    stored = read_updates(path)
    history = merge_history(base, stored)
    if history.empty:
        raise ValueError("Không có dữ liệu lịch sử để xác định phiên cuối.")

    last = history.index[-1]
    now = now or datetime.now(VN_TZ)
    raw = fetch(last - pd.Timedelta(days=14), pd.Timestamp(now.date()))
    raw = drop_unfinished_session(raw, now)

    overlap = raw.loc[raw["Date"] <= last].set_index("Date")["Close"]
    known = history["VN_Index"].reindex(overlap.index)
    if overlap.empty or known.isna().any():
        raise ValueError("Không đối chiếu được phiên trùng với dữ liệu hiện có; dừng để tránh ghép sai.")
    if not np.allclose(overlap.to_numpy(dtype=float), known.to_numpy(dtype=float), atol=0.011):
        raise ValueError("Giá đóng cửa từ VNDirect không khớp dữ liệu hiện có; dừng để tránh ghép sai.")

    fresh = raw.loc[raw["Date"] > last]
    summary = {
        "source": SOURCE_NAME,
        "previous_end": f"{last:%Y-%m-%d}",
        "added": 0,
        "end": f"{last:%Y-%m-%d}",
        "checked_overlap": int(len(overlap)),
    }
    if fresh.empty:
        return summary

    new_rows = harmonize(fresh, float(history["VN_Index"].iloc[-1]))
    combined = pd.concat([stored, new_rows], ignore_index=True)
    merged = merge_history(base, combined)
    if check_forecast is not None:
        check_forecast(merged)

    path.parent.mkdir(parents=True, exist_ok=True)
    out = combined.copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False)

    summary.update(
        added=int(len(new_rows)),
        end=f"{merged.index[-1]:%Y-%m-%d}",
        first_new=f"{new_rows['Date'].iloc[0]:%Y-%m-%d}",
    )
    return summary
