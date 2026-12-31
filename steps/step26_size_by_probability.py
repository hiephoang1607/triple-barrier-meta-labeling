from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.sizing_probability import run_probability


def run_step_26() -> None:
    print("=" * 98)
    print("BƯỚC 26: SIZE THEO XÁC SUẤT META TRÊN 36 PATHS CPCV CỦA AAPL")
    print("=" * 98)
    run_probability()
    print("HOÀN TẤT BƯỚC 26.")


if __name__ == "__main__":
    # Bấm Run -> dùng kết quả đã lưu của Bước 15, 17 và 25, không huấn luyện lại
    run_step_26()
