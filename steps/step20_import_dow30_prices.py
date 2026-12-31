from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.dow30 import run_dow30_import


def run_step_20() -> None:
    print("=" * 74)
    print("BƯỚC 20: ĐƯA GIÁ 30 CỔ PHIẾU DOW JONES TỪ EDA VỀ ĐỊNH DẠNG TBL")
    print("=" * 74)
    run_dow30_import()
    print("HOÀN TẤT BƯỚC 20.")


if __name__ == "__main__":
    # python step20_import_dow30_prices.py -> tạo data/processed/dow30/<mã>/<mã>_ohlcv_cleaned.parquet
    run_step_20()
