import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def test_model_config_has_eight_models_and_features():
    cfg = json.loads((ROOT / "models/model_config.json").read_text(encoding="utf-8"))
    assert len(cfg["features"]) == 8
    assert cfg["lookback"] == 60
    assert len(cfg["models"]) == 8

def test_all_expected_artifacts_exist():
    expected = [
        "models/GRU.keras", "models/LSTM.keras",
        "models/GRU_APARCH.keras", "models/GRU_GARCH.keras", "models/GRU_FIAPARCH.keras",
        "models/feature_scaler.pkl", "models/econometric_params.csv",
        "models/residual_params.csv", "models/lambda_params.csv",
        "data/market_data.csv", "results/test_predictions.csv",
    ]
    assert all((ROOT / name).is_file() for name in expected)

def test_market_and_update_dates_do_not_overlap():
    base = pd.read_csv(ROOT / "data/market_data.csv", usecols=["Date"])
    updates = pd.read_csv(ROOT / "data/updates/vnindex_updates.csv", usecols=["Date"])
    base_last = pd.to_datetime(base.Date).max()
    update_first = pd.to_datetime(updates.Date).min()
    assert update_first > base_last
