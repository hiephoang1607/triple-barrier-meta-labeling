from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.sizing_dow30 import run_dow30_sizing


def run_step_31() -> None:
    print("=" * 104)
    print("BƯỚC 31: 7 CÁCH ĐẶT SIZE TRÊN 30 MÃ DOW JONES (150 PATHS CPCV)")
    print("=" * 104)
    run_dow30_sizing()
    print("HOÀN TẤT BƯỚC 31.")


if __name__ == "__main__":
    # Bấm Run -> dùng các path đã lưu của Bước 23, không huấn luyện lại
    run_step_31()
