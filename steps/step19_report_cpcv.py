from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cpcv_report import run_cpcv_report


def run_step_19() -> None:
    print("=" * 74)
    print("BƯỚC 19: TỔNG HỢP CPCV, CSCV VÀ SO VỚI OOS 2023-2025")
    print("=" * 74)
    run_cpcv_report()
    print("HOÀN TẤT BƯỚC 19.")


if __name__ == "__main__":
    # python step19_report_cpcv.py -> vẽ biểu đồ vào figures/step19 và lưu số liệu tổng hợp
    run_step_19()
