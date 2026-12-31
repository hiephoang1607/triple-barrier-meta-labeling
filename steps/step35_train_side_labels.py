from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.side_label_step import run_side_labels


def run_step_35() -> None:
    print("=" * 100)
    print("BƯỚC 35: NHÃN RIÊNG TỪNG CHIỀU VÀ NỚI RÀO GIÁ")
    print("=" * 100)
    run_side_labels()
    print("HOÀN TẤT BƯỚC 35.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # Bấm Run -> chỉ huấn luyện các lần chia còn thiếu, dừng giữa chừng thì bấm Run lại để chạy tiếp
    run_step_35()
