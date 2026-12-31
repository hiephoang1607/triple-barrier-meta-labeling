from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cscv_pipeline import run_cscv_step


def run_step_17() -> None:
    print("=" * 74)
    print("BƯỚC 17: ĐO OVERFITTING BẰNG CSCV / PBO (24 CẤU HÌNH, 12.870 TỔ HỢP)")
    print("=" * 74)
    run_cscv_step("reduced")
    print("HOÀN TẤT BƯỚC 17.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # python step17_measure_pbo_cscv.py -> đo overfitting khi chọn giữa 24 cấu hình, hoặc chạy tiếp nếu lần trước bị dừng
    run_step_17()
