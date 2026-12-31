from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.sizing_report import run_sizing_report


def run_step_32() -> None:
    print("=" * 104)
    print("BƯỚC 32: KIỂM TRA CUỐI VÀ TỔNG HỢP PROJECT 13")
    print("=" * 104)
    run_sizing_report()
    print("HOÀN TẤT BƯỚC 32.")


if __name__ == "__main__":
    # Bấm Run -> chỉ đọc kết quả đã lưu của Bước 15, 17, 23 và 25-31, không mở dữ liệu 2023-2025
    run_step_32()
