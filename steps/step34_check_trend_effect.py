from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.trend_check import run_trend_check


def run_step_34() -> None:
    print("=" * 100)
    print("BƯỚC 34: TÁCH ẢNH HƯỞNG CỦA XU HƯỚNG TĂNG KHỎI KẾT QUẢ CỦA TBL")
    print("=" * 100)
    run_trend_check()
    print("HOÀN TẤT BƯỚC 34.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # Bấm Run -> dùng tín hiệu đã lưu của Bước 15 và 23, không huấn luyện lại
    run_step_34()
