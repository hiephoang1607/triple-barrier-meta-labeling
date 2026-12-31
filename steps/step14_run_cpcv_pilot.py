from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cpcv_runner import run_cpcv


def run_step_14() -> None:
    print("=" * 74)
    print("BƯỚC 14: CHẠY THỬ CPCV (N = 6, K = 2: 15 LẦN CHIA, 5 PATHS)")
    print("=" * 74)
    run_cpcv("pilot")
    print("HOÀN TẤT BƯỚC 14.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # python step14_run_cpcv_pilot.py -> chạy thử CPCV, hoặc chạy tiếp nếu lần trước bị dừng
    run_step_14()
