"""Fetch new completed VN-Index sessions and append them to updates CSV.

Run from the project root:
    python scripts/update_prices.py
Optional:
    python scripts/update_prices.py --no-forecast-check
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import MODEL_DIR
from src.market_updates import update
from src.prediction import PredictionEngine

def forecast_check(history):
    engine = PredictionEngine(MODEL_DIR)
    forecast, mu = engine.forecast(history)
    import numpy as np
    if not np.isfinite(forecast["Sigma"].to_numpy(dtype=float)).all() or not np.isfinite(mu):
        raise ValueError("Forecast sanity check thất bại; không lưu các phiên mới.")
    print("Forecast sanity check: OK")
    print(forecast.to_string(index=False))

def main():
    parser = argparse.ArgumentParser(description="Cập nhật dữ liệu VN-Index từ VNDirect.")
    parser.add_argument("--no-forecast-check", action="store_true",
                        help="Bỏ qua kiểm tra inference (không khuyến nghị).")
    args = parser.parse_args()
    summary = update(check_forecast=None if args.no_forecast_check else forecast_check)
    print("Kết quả cập nhật:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    main()
