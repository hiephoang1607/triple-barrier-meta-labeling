"""
Tiện ích vẽ biểu đồ dùng chung cho các file trong thư mục steps.

Mỗi file step01 đến step12 có một hàm plot_step_N() vẽ đúng các biểu đồ của mục 3.N
(Phần 3: Dữ liệu, kết quả và phân tích) trong báo cáo tổng hợp. Module này chỉ
gom phần dùng chung: bảng màu, kiểu trục, đọc đường dẫn từ config.yaml, chuẩn hóa
mốc thời gian và lưu hình vào thư mục con figures/stepNN/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")  # Vẽ không cần màn hình (chạy được trên server / terminal)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

# Bảng màu thống nhất cho toàn bộ báo cáo
BLUE = "#257de0"    # chuỗi chính / phía mua / chiến lược
ORANGE = "#f47230"  # chuỗi thứ hai / phía bán / cắt lỗ
AQUA = "#00b894"    # chuỗi thứ ba (độ duy nhất, tương quan, tỷ lệ thắng)
GREY = "#8c8c8c"    # tham chiếu (mua và giữ, đường y = x, mốc OOS)
TEXT = "#191919"
TEXT_2 = "#666666"

FIG_DPI = 200

_STYLE = {
    "font.family": "DejaVu Sans",  # có đủ dấu tiếng Việt
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
}

# Đường dẫn mặc định, trùng với khóa trong configs/config.yaml -> data
_DEFAULT_PATHS = {
    "processed_path": "data/processed/AAPL_ohlcv_cleaned.parquet",
    "volatility_path": "data/processed/AAPL_ohlcv_volatility.parquet",
    "events_path": "data/processed/AAPL_cusum_events.parquet",
    "labels_path": "data/processed/AAPL_triple_barrier_labels.parquet",
    "concurrency_path": "data/processed/AAPL_concurrency.parquet",
    "weights_path": "data/processed/AAPL_sample_weights.parquet",
    "weights_meta_path": "data/processed/AAPL_weights_meta.json",
    "fracdiff_meta_path": "data/processed/AAPL_fracdiff_meta.json",
    "selection_report_path": "data/processed/AAPL_selection_report.json",
    "primary_oof_path": "data/processed/AAPL_primary_oof.parquet",
    "cv_manifest_path": "data/processed/AAPL_cv_splits_manifest.json",
    "locked_dev_path": "data/processed/AAPL_locked_dev_dataset.parquet",
    "locked_oos_path": "data/processed/AAPL_locked_oos_dataset.parquet",
    "meta_oof_path": "data/processed/AAPL_meta_oof.parquet",
    "meta_oos_signals_path": "data/processed/AAPL_meta_oos_signals.parquet",
    "meta_report_path": "data/processed/AAPL_meta_evaluation_report.json",
    "backtest_oos_daily_path": "data/processed/AAPL_backtest_oos_daily.parquet",
    "backtest_oos_trades_path": "data/processed/AAPL_backtest_oos_trades.parquet",
    "backtest_report_path": "data/processed/AAPL_backtest_report.json",
    "leakage_audit_report_path": "data/processed/AAPL_leakage_audit_report.json",
}


def apply_style() -> None:
    """Áp dụng kiểu trục chung (lưới nhạt, bỏ khung trên/phải, chữ tiếng Việt)."""
    plt.rcParams.update(_STYLE)


def load_config(base_dir: Path) -> dict:
    config_path = Path(base_dir) / "configs" / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def data_paths(base_dir: Path, cfg: Optional[dict] = None) -> Dict[str, Path]:
    """Trả về đường dẫn tuyệt đối của các file đầu ra, ưu tiên giá trị trong config.yaml."""
    base_dir = Path(base_dir)
    data_cfg = (cfg if cfg is not None else load_config(base_dir)).get("data", {})
    return {
        key: base_dir / data_cfg.get(key, default)
        for key, default in _DEFAULT_PATHS.items()
    }


def oos_start(base_dir: Path, cfg: Optional[dict] = None) -> pd.Timestamp:
    """Ngày bắt đầu giai đoạn kiểm thử khóa (cv.oos_start_date, mặc định 2023-01-01)."""
    cfg = cfg if cfg is not None else load_config(base_dir)
    return pd.Timestamp(cfg.get("cv", {}).get("oos_start_date", "2023-01-01"))


def figure_dir(base_dir: Path, step: int) -> Path:
    """Thư mục con chứa biểu đồ của bước: <TBL>/figures/stepNN/ (tự tạo nếu chưa có)."""
    out = Path(base_dir) / "figures" / f"step{step:02d}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def to_utc_date(index: pd.Index) -> pd.DatetimeIndex:
    """
    Đưa mốc thời gian về ngày giao dịch không múi giờ.

    Dữ liệu lưu 00:00 UTC, tức 19:00/20:00 New York của ngày hôm trước; quy về UTC
    rồi bỏ múi giờ để trục x hiển thị đúng ngày phiên giao dịch.
    """
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize()


def read_parquet_utc(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if isinstance(df.index, pd.DatetimeIndex):
        df.index = to_utc_date(df.index)
    return df


def save_fig(fig, out_dir: Path, name: str) -> Path:
    """Lưu hình PNG (200 dpi) và đóng figure để giải phóng bộ nhớ."""
    path = Path(out_dir) / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI)
    plt.close(fig)
    return path


def vn_number(x: float, decimals: int = 2) -> str:
    """Định dạng số kiểu Việt Nam (dấu phẩy thập phân), ví dụ 0.567 -> '0,567'."""
    return f"{x:.{decimals}f}".replace(".", ",")
