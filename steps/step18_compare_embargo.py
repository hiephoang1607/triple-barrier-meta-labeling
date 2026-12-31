from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cpcv_embargo import run_embargo_sensitivity


def run_step_18() -> None:
    print("=" * 74)
    print("BƯỚC 18: SO EMBARGO 1 PHIÊN VỚI 20 PHIÊN (N = 6, K = 2)")
    print("=" * 74)
    run_embargo_sensitivity()
    print("HOÀN TẤT BƯỚC 18.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # python step18_compare_embargo.py -> so hai độ dài embargo, hoặc chạy tiếp nếu lần trước bị dừng
    run_step_18()
