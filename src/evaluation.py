"""Load the evaluation artifacts exported by the original notebook."""
from __future__ import annotations
import pandas as pd
from config import RESULTS_DIR

def read_result(name: str) -> pd.DataFrame:
    safe_name = name.replace("\\", "/").split("/")[-1]
    path = RESULTS_DIR / safe_name
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file kết quả: {path}")
    return pd.read_csv(path)

def read_test_predictions() -> pd.DataFrame:
    df = read_result("test_predictions.csv")
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df.sort_values("Date").reset_index(drop=True)

def read_model_scores() -> pd.DataFrame:
    return read_result("model_scores.csv")

def read_var_backtest() -> pd.DataFrame:
    return read_result("var_backtest.csv")

def read_dm_results() -> pd.DataFrame:
    return read_result("dm_results.csv")
