from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cpcv_runner import run_cpcv


def run_step_15() -> None:
    print("=" * 74)
    print("BƯỚC 15: CHẠY CPCV (N = 10, K = 3: 120 LẦN CHIA, 36 PATHS)")
    print("=" * 74)
    # Đổi "reduced" thành "full" để chạy N = 15, k = 5: 3003 lần chia, 1001 paths (rất lâu)
    run_cpcv("reduced")
    print("HOÀN TẤT BƯỚC 15.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # python step15_run_cpcv_36_paths.py -> chạy CPCV, hoặc chạy tiếp nếu lần trước bị dừng
    run_step_15()
