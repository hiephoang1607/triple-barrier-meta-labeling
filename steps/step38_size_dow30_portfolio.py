from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.portfolio_step import run_portfolio


def run_step_38() -> None:
    print("=" * 100)
    print("BƯỚC 38: ĐẶT SIZE Ở CẤP DANH MỤC 30 MÃ")
    print("=" * 100)
    run_portfolio()
    print("HOÀN TẤT BƯỚC 38.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # Bấm Run -> dùng kết quả của Bước 37
    run_step_38()
