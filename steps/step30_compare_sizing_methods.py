from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.sizing_compare import run_comparison


def run_step_30() -> None:
    print("=" * 98)
    print("BƯỚC 30: SO CÁC CÁCH ĐẶT SIZE VỚI BASELINE 1% VÀ ĐO PBO")
    print("=" * 98)
    run_comparison()
    print("HOÀN TẤT BƯỚC 30.")


if __name__ == "__main__":
    # Bấm Run -> chỉ đọc kết quả đã lưu của Bước 15 và 29
    run_step_30()
