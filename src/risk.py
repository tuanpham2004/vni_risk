"""Risk helpers based on the original notebook's normal VaR convention."""
from __future__ import annotations
from statistics import NormalDist
import numpy as np
import pandas as pd
from src.prediction import calculate_var

MODEL_NAMES = [
    "GARCH", "APARCH", "FIAPARCH", "LSTM", "GRU",
    "GRU-APARCH", "GRU-GARCH", "GRU-FIAPARCH",
]

def forecast_var_table(forecast: pd.DataFrame, mu: float, capital: float,
                       confidences=(0.95, 0.99)) -> pd.DataFrame:
    rows = []
    for row in forecast.itertuples(index=False):
        for confidence in confidences:
            threshold, var_amount = calculate_var(
                sigma=float(row.Sigma), mu=float(mu),
                capital=float(capital), confidence=float(confidence)
            )
            rows.append({
                "Model": row.Model,
                "Confidence": confidence,
                "Sigma": float(row.Sigma),
                "Mean_Return": float(mu),
                "VaR_Threshold": threshold,
                "VaR_VND": var_amount,
            })
    return pd.DataFrame(rows)

def var_table_for_display(var_table: pd.DataFrame) -> pd.DataFrame:
    """Return a display-only copy with explicit percent strings.

    The calculation/export table remains numeric fractions (0.95, 0.99).
    Using text such as ``95%`` avoids Streamlit/version-specific percent
    formatter ambiguity that previously rendered 0.95 as 1%.
    """
    display = var_table.copy()
    if "Confidence" in display.columns:
        values = pd.to_numeric(display["Confidence"], errors="raise") * 100.0
        display["Confidence"] = values.map(lambda value: f"{value:.0f}%")
    return display



def historical_var_series(predictions: pd.DataFrame, model: str, confidence: int = 99,
                          min_sigma: float = 1e-6) -> pd.DataFrame:
    """Build the Test-period return/VaR series using the vnindex-main formula.

    ``rolling_mean`` is consumed from the Notebook artifact; it is not refit.
    Confidence is expressed as 95 or 99, while alpha is 1-confidence/100.
    """
    if model not in MODEL_NAMES:
        raise ValueError(f"Mô hình VaR không hợp lệ: {model}")
    if confidence not in (95, 99):
        raise ValueError("Confidence phải là 95 hoặc 99.")
    if not np.isfinite(min_sigma) or min_sigma <= 0:
        raise ValueError("min_sigma phải dương và hữu hạn.")
    required = {"Date", "Actual_Return", "rolling_mean", model}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Thiếu cột trong test_predictions.csv: {sorted(missing)}")

    alpha = (100 - confidence) / 100.0
    out = predictions[["Date", "Actual_Return", "rolling_mean", model]].copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out = out.dropna(subset=["Date"]).sort_values("Date")
    out["Sigma"] = np.maximum(pd.to_numeric(out[model], errors="raise"), min_sigma)
    out["Actual_Return"] = pd.to_numeric(out["Actual_Return"], errors="raise")
    out["rolling_mean"] = pd.to_numeric(out["rolling_mean"], errors="raise")
    if not np.isfinite(out[["Sigma", "Actual_Return", "rolling_mean"]].to_numpy(dtype=float)).all():
        raise ValueError("Dữ liệu chuỗi VaR chứa NaN hoặc Inf.")
    out["VaR_Threshold"] = out["rolling_mean"] + NormalDist().inv_cdf(alpha) * out["Sigma"]
    out["Violation"] = out["Actual_Return"] < out["VaR_Threshold"]
    return out.set_index("Date")
