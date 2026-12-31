from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.sizing_risk import run_risk_controls


def run_step_29() -> None:
    print("=" * 98)
    print("BƯỚC 29: KIỂM SOÁT TURNOVER VÀ DRAWDOWN TRÊN 36 PATHS CPCV CỦA AAPL")
    print("=" * 98)
    run_risk_controls()
    print("HOÀN TẤT BƯỚC 29.")


if __name__ == "__main__":
    # Bấm Run -> dùng kết quả đã lưu của Bước 15 và 17, không huấn luyện lại
    run_step_29()
