from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cpcv_runner import run_splitter_audit


def run_step_13() -> None:
    print("=" * 74)
    print("BƯỚC 13: KIỂM TRA BỘ CHIA COMBINATORIAL PURGED CV (AFML CHƯƠNG 12)")
    print("=" * 74)
    run_splitter_audit()
    print("HOÀN TẤT BƯỚC 13.")


# Khối này bắt buộc phải có: trên Windows, mỗi tiến trình con nạp lại file này khi khởi động.
if __name__ == "__main__":
    # python step13_check_cpcv_splits.py -> kiểm tra bộ chia ở mọi cấu hình, không huấn luyện mô hình
    run_step_13()
