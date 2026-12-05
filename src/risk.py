"""Risk helpers based on the original notebook's normal VaR convention."""
from __future__ import annotations
from statistics import NormalDist
import numpy as np
import pandas as pd
from src.prediction import calculate_var, make_features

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


def build_extended_predictions(
    test_predictions: pd.DataFrame,
    history: pd.DataFrame,
    engine,
) -> pd.DataFrame:
    """
    Combine immutable Test predictions with rolling out-of-sample
    predictions for market sessions after the Test period.

    Test rows are preserved unchanged.
    Live rows are generated using PredictionEngine.replay().
    """
    if test_predictions.empty:
        raise ValueError("Tập Test không có dữ liệu.")

    if history.empty:
        raise ValueError("Lịch sử thị trường không có dữ liệu.")

    required = {
        "Date", "Actual_Return", "Sigma_Target",
        "rolling_mean", *MODEL_NAMES,
    }
    missing = required - set(test_predictions.columns)

    if missing:
        raise ValueError(
            f"Thiếu cột trong test_predictions.csv: {sorted(missing)}"
        )

    test = test_predictions.copy()
    test["Date"] = pd.to_datetime(test["Date"], errors="coerce")

    if test["Date"].isna().any():
        raise ValueError("Ngày trong tập Test không hợp lệ.")

    test = test.sort_values("Date").reset_index(drop=True)

    if test["Date"].duplicated().any():
        raise ValueError("Tập Test chứa ngày giao dịch trùng.")

    # Only sessions strictly after the original Test period are Live.
    test_end = test["Date"].max()
    history_index = pd.DatetimeIndex(history.index)

    if history_index.has_duplicates:
        raise ValueError("Lịch sử thị trường chứa ngày giao dịch trùng.")

    new_dates = history_index[history_index > test_end].sort_values()

    # No new market sessions: keep the original Test data.
    if len(new_dates) == 0:
        test["Split"] = "Test"
        return test

    # Build features using the complete market history.
    features = make_features(
        history,
        float(engine.config["fiszeder_scale"]),
    )

    # Generate all eight model forecasts for the new sessions.
    live_sigma = engine.replay(history, new_dates)

    if not live_sigma.index.equals(new_dates):
        raise ValueError("Ngày dự báo Live không khớp ngày thị trường.")

    # Rolling mean uses information available before each target session.
    rolling_mean = (
        features["r"]
        .shift(1)
        .rolling(60)
        .mean()
        .loc[new_dates]
    )

    live = pd.DataFrame({
        "Date": new_dates,
        "Actual_Return": features["r"].loc[new_dates].to_numpy(),
        "Sigma_Target": features["sigma_target"].loc[new_dates].to_numpy(),
        "rolling_mean": rolling_mean.to_numpy(),
        "Split": "Live",
    })

    for model in MODEL_NAMES:
        if model not in live_sigma.columns:
            raise ValueError(f"Thiếu dự báo Live của mô hình {model}.")

        live[model] = live_sigma[model].to_numpy()

    # Preserve Test values; append only genuinely new sessions.
    test["Split"] = "Test"

    combined = pd.concat(
        [test, live],
        ignore_index=True,
        sort=False,
    )

    combined["Date"] = pd.to_datetime(combined["Date"])
    combined = combined.sort_values("Date").reset_index(drop=True)

    if combined["Date"].duplicated().any():
        raise ValueError("Dữ liệu Test + Live chứa ngày trùng.")

    numeric_columns = [
        "Actual_Return", "Sigma_Target", "rolling_mean",
        *MODEL_NAMES,
    ]

    values = combined[numeric_columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Dữ liệu Test + Live chứa NaN hoặc Inf.")

    if (combined[MODEL_NAMES].to_numpy(dtype=float) <= 0).any():
        raise ValueError("Sigma dự báo phải dương.")

    return combined
