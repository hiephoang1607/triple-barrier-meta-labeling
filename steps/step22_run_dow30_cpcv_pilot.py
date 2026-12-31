from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.ticker_cpcv import run_trial


def run_step_22() -> None:
    print("=" * 74)
    print("BƯỚC 22: CHẠY THỬ CPCV TRÊN 3 MÃ (N = 6, K = 2: 15 LẦN CHIA, 5 PATHS MỖI MÃ)")
    print("=" * 74)
    run_trial()
    print("HOÀN TẤT BƯỚC 22.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # python step22_run_dow30_cpcv_pilot.py -> chạy thử CPCV trên 3 mã, hoặc chạy tiếp nếu lần trước bị dừng
    run_step_22()
