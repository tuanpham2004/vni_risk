"""Entry point for Windows Task Scheduler (weekday run at 16:45 Vietnam time)."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.update_prices import main

if __name__ == "__main__":
    main()
