from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.dow30_report import run_dow30_report


def run_step_24() -> None:
    print("=" * 74)
    print("BƯỚC 24: TỔNG HỢP CPCV CỦA 30 MÃ DOW 30")
    print("=" * 74)
    run_dow30_report()
    print("HOÀN TẤT BƯỚC 24.")


if __name__ == "__main__":
    # python step24_report_dow30.py -> vẽ biểu đồ vào figures/step24 và lưu số liệu tổng hợp
    run_step_24()
