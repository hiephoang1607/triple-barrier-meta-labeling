from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.calibration_step import run_calibration


def run_step_37() -> None:
    print("=" * 100)
    print("BƯỚC 37: ỔN ĐỊNH NGƯỠNG VÀ HIỆU CHỈNH XÁC SUẤT META")
    print("=" * 100)
    run_calibration()
    print("HOÀN TẤT BƯỚC 37.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # Bấm Run -> dùng dự báo đã lưu của Bước 36, không huấn luyện lại
    run_step_37()
