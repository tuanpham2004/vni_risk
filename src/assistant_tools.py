"""Read-only research tools for the offline assistant.

All answers are derived from VNI_Risk's local CSV/model artifacts. No HTTP,
OpenAI, or other external service is called from this module.
"""
from __future__ import annotations

from functools import lru_cache
import json
from typing import Optional

import numpy as np
import pandas as pd

from config import MODEL_DIR, RESULTS_DIR
from src.data_loader import load_history


MODEL_ALIASES = {
    "GARCH": ["garch"],
    "APARCH": ["aparch"],
    "FIAPARCH": ["fiaparch"],
    "LSTM": ["lstm"],
    "GRU": ["gru"],
    "GRU-GARCH": ["gru garch", "gru-garch", "grugarch"],
    "GRU-APARCH": ["gru aparch", "gru-aparch", "gruaparch"],
    "GRU-FIAPARCH": ["gru fiaparch", "gru-fiaparch", "grufiaparch"],
}


def _read_result(filename: str) -> pd.DataFrame:
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy artifacts: {path}")
    return pd.read_csv(path)




def model_parameters(model: str) -> pd.DataFrame:
    """Read saved econometric parameters for one model from local artifacts.

    Values are returned exactly as stored; this function does not re-estimate
    any econometric model.
    """
    allowed = {"GARCH", "APARCH", "FIAPARCH"}
    name = str(model).strip().upper()
    if name not in allowed:
        raise ValueError(f"Model parameters chỉ hỗ trợ: {', '.join(sorted(allowed))}.")
    df = _read_result_from_model_dir("econometric_params.csv")
    required = {"Model", "Parameter", "Value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"econometric_params.csv thiếu cột: {sorted(missing)}")
    out = df[df["Model"].astype(str).str.upper() == name].copy()
    if out.empty:
        raise ValueError(f"Không tìm thấy tham số đã lưu cho {name}.")
    out["Value"] = pd.to_numeric(out["Value"], errors="raise")
    return out[["Model", "Parameter", "Value"]].reset_index(drop=True)


def _read_result_from_model_dir(filename: str) -> pd.DataFrame:
    path = MODEL_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy model artifact: {path}")
    return pd.read_csv(path)


def read_model_scores() -> pd.DataFrame:
    df = _read_result("model_scores.csv")
    required = {"Set", "Model", "MSE", "MAE"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"model_scores.csv thiếu cột: {sorted(missing)}")
    return df


def model_scores(set_name: str = "Test", metric: str = "MSE") -> pd.DataFrame:
    if metric not in {"MSE", "MAE"}:
        raise ValueError("metric chỉ nhận MSE hoặc MAE")
    df = read_model_scores()
    out = df[df["Set"].astype(str).str.casefold() == set_name.casefold()].copy()
    if out.empty:
        raise ValueError(f"Không có kết quả Set={set_name} trong model_scores.csv")
    out["MSE"] = pd.to_numeric(out["MSE"], errors="raise")
    out["MAE"] = pd.to_numeric(out["MAE"], errors="raise")
    return out.sort_values(metric, ascending=True).reset_index(drop=True)


def dm_results() -> pd.DataFrame:
    df = _read_result("dm_results.csv")
    return df


def var_backtest(alpha: Optional[float] = None) -> pd.DataFrame:
    df = _read_result("var_backtest.csv")
    if alpha is not None:
        df["alpha"] = pd.to_numeric(df["alpha"], errors="raise")
        df = df[np.isclose(df["alpha"], float(alpha))].copy()
    return df.sort_values(["alpha", "Model"]).reset_index(drop=True)


def market_summary() -> dict:
    """Return latest merged market session and volatility features."""
    from src.prediction import make_features

    history = load_history()
    if len(history) < 2:
        raise ValueError("Cần ít nhất hai phiên dữ liệu để tóm tắt thị trường.")
    with (MODEL_DIR / "model_config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    featured = make_features(history, float(cfg["fiszeder_scale"]))
    last = featured.iloc[-1]
    prev_close = float(history["VN_Index"].iloc[-2])
    close = float(history["VN_Index"].iloc[-1])
    return {
        "date": history.index[-1].strftime("%d/%m/%Y"),
        "start_date": history.index[0].strftime("%d/%m/%Y"),
        "sessions": int(len(history)),
        "close": close,
        "previous_close": prev_close,
        "change_pct": (close / prev_close - 1.0) * 100.0,
        "open": float(history["Open"].iloc[-1]),
        "high": float(history["High"].iloc[-1]),
        "low": float(history["Low"].iloc[-1]),
        "volume": float(history["Volume"].iloc[-1]),
        "sigma_gk": float(last["sigma_gk"]),
        "sigma_target": float(last["sigma_target"]),
    }


@lru_cache(maxsize=1)
def _prediction_engine():
    # Heavy Keras artifacts are loaded only if a forecast/VaR question is asked.
    from src.prediction import PredictionEngine
    return PredictionEngine(MODEL_DIR)


def current_forecast() -> dict:
    history = load_history()
    table, mu = _prediction_engine().forecast(history)
    table = table.copy()
    table["Sigma_pct"] = table["Sigma"] * 100.0
    return {
        "cutoff": history.index[-1].strftime("%d/%m/%Y"),
        "sessions": len(history),
        "rolling_mean": float(mu),
        "table": table,
    }


def current_var(capital: Optional[float], confidence: float, model: Optional[str] = None) -> dict:
    """Calculate current one-session VaR using the project's canonical function."""
    from src.risk import forecast_var_table

    forecast = current_forecast()
    # When capital is unknown, use VND 1 only to obtain the return threshold;
    # don't display that placeholder as a portfolio-loss amount.
    calc_capital = float(capital) if capital is not None else 1.0
    full = forecast_var_table(
        forecast["table"], forecast["rolling_mean"], calc_capital,
        confidences=(float(confidence),),
    )
    if model:
        full = full[full["Model"].astype(str).str.casefold() == model.casefold()]
        if full.empty:
            raise ValueError(f"Không tìm thấy mô hình {model} trong dự báo.")
    return {
        "cutoff": forecast["cutoff"],
        "capital": capital,
        "confidence": float(confidence),
        "table": full.reset_index(drop=True),
    }
