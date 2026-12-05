"""Load and validate base market data plus appended update sessions."""
from __future__ import annotations

import pandas as pd

from config import MARKET_CSV, UPDATES_CSV
from src.prediction import normalize_market, append_new


def load_base_market() -> pd.DataFrame:
    """Read the immutable research dataset exported for the application."""
    if not MARKET_CSV.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu gốc: {MARKET_CSV}")
    return normalize_market(pd.read_csv(MARKET_CSV))


def load_update_rows() -> pd.DataFrame:
    """Read only the additional sessions; return an empty table if absent."""
    columns = ["Date", "VN_Index", "Open", "High", "Low", "Volume"]
    if not UPDATES_CSV.exists():
        return pd.DataFrame(columns=columns)
    raw = pd.read_csv(UPDATES_CSV)
    return normalize_market(raw).reset_index().loc[:, columns]


def load_history() -> pd.DataFrame:
    """Return base history + validated updates, indexed by Date."""
    base = load_base_market()
    if not UPDATES_CSV.exists():
        return base
    updates = normalize_market(pd.read_csv(UPDATES_CSV))
    if updates.empty:
        return base
    return append_new(base, updates)


def load_result_csv(filename: str) -> pd.DataFrame:
    """Load a named result artifact without allowing path traversal."""
    from config import RESULTS_DIR
    name = filename.replace("\\", "/").split("/")[-1]
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy kết quả: {path}")
    return pd.read_csv(path)


def data_file_signature() -> tuple[float, float]:
    """File modification times make Streamlit's data cache self-invalidating."""
    base_mtime = MARKET_CSV.stat().st_mtime if MARKET_CSV.exists() else 0.0
    update_mtime = UPDATES_CSV.stat().st_mtime if UPDATES_CSV.exists() else 0.0
    return base_mtime, update_mtime
