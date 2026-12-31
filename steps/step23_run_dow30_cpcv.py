from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.ticker_cpcv import run_all


def run_step_23() -> None:
    print("=" * 74)
    print("BƯỚC 23: CPCV CHO 30 MÃ DOW 30 (N = 6, K = 2: 15 LẦN CHIA, 5 PATHS MỖI MÃ)")
    print("=" * 74)
    run_all()
    print("HOÀN TẤT BƯỚC 23.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # python step23_run_dow30_cpcv.py -> chạy CPCV trên 30 mã, hoặc chạy tiếp nếu lần trước bị dừng
    run_step_23()
