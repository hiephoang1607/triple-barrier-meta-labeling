from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cpcv_backtest import run_path_backtests


def run_step_16() -> None:
    print("=" * 74)
    print("BƯỚC 16: BACKTEST TỪNG PATH CPCV (N = 10, K = 3: 36 PATHS)")
    print("=" * 74)
    run_path_backtests("reduced")
    print("HOÀN TẤT BƯỚC 16.")


if __name__ == "__main__":
    # python step16_backtest_cpcv_paths.py -> backtest các path đã lưu của Bước 15, không huấn luyện lại
    run_step_16()
