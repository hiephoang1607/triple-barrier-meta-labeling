from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.ticker_pipeline import run_ticker_datasets


def run_step_21() -> None:
    print("=" * 74)
    print("BƯỚC 21: TẠO NHÃN VÀ ĐẶC TRƯNG RIÊNG CHO TỪNG MÃ DOW 30")
    print("=" * 74)
    run_ticker_datasets()
    print("HOÀN TẤT BƯỚC 21.")


if __name__ == "__main__":
    # python step21_build_dow30_datasets.py -> tạo bộ dev và OOS của từng mã trong data/processed/dow30
    run_step_21()
