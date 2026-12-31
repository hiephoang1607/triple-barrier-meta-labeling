from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.sizing_backtest import run_baseline


def run_step_25() -> None:
    print("=" * 78)
    print("BƯỚC 25: BASELINE BET SIZE CỐ ĐỊNH 1% TRÊN 36 PATHS CPCV CỦA AAPL")
    print("=" * 78)
    run_baseline()
    print("HOÀN TẤT BƯỚC 25.")


if __name__ == "__main__":
    # Bấm Run -> backtest baseline trên các path đã lưu của Bước 15, không huấn luyện lại
    run_step_25()
