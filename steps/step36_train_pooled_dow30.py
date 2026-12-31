from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.pooled_step import run_pooled


def run_step_36() -> None:
    print("=" * 100)
    print("BƯỚC 36: MỘT MÔ HÌNH HỌC CHUNG 30 MÃ DOW JONES")
    print("=" * 100)
    run_pooled()
    print("HOÀN TẤT BƯỚC 36.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # Bấm Run -> chỉ huấn luyện các lần chia còn thiếu, dừng giữa chừng thì bấm Run lại để chạy tiếp
    run_step_36()
