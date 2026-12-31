from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.improve_report import run_report


def run_step_39() -> None:
    print("=" * 100)
    print("BƯỚC 39: TỔNG HỢP, PBO VÀ DSR TRÊN MỌI LẦN THỬ")
    print("=" * 100)
    run_report()
    print("HOÀN TẤT BƯỚC 39.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # Bấm Run -> chỉ đọc kết quả đã lưu của Bước 35 đến 38
    run_step_39()
