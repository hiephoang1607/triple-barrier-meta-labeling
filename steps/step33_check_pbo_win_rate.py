from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cscv_rate_check import run_rate_check


def run_step_33() -> None:
    print("=" * 78)
    print("BƯỚC 33 (BỔ SUNG CHO BƯỚC 17): ĐO LẠI PBO VỚI MỘT TỶ LỆ THẮNG CHUNG")
    print("=" * 78)
    run_rate_check()
    print("HOÀN TẤT BƯỚC 33.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # Bấm Run -> chỉ đọc kết quả đã lưu của Bước 17, không huấn luyện lại, không mở dữ liệu 2023-2025
    run_step_33()
