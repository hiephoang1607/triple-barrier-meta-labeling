"""Phần dùng chung của các bước cải tiến 34-39: đường dẫn, nạp giá, thước đo so với mua và giữ, nhật ký thử.

File này không chạy trực tiếp, hãy chạy các file steps/step34 đến step39.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.cpcv_backtest import dev_bars
from src.cpcv_runner import BASE_DIR
from src.dow30 import ticker_path
from src.ticker_pipeline import VOL_FILE

ANN = 252.0


def out_dir(cfg: Dict[str, Any], *parts: str) -> Path:
    p = BASE_DIR / cfg["improve"]["output_dir"]
    p = p.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ticker_bars(cfg: Dict[str, Any], ticker: str) -> pd.DataFrame:
    """Giá kèm volatility của một mã, CHỈ giai đoạn phát triển (trước cv.oos_start_date)."""
    return dev_bars(pd.read_parquet(ticker_path(cfg, ticker, VOL_FILE)), cfg)


def reference_bars(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Giá AAPL từ 2012 của Project 3, chỉ giai đoạn phát triển."""
    return dev_bars(pd.read_parquet(BASE_DIR / cfg["data"]["volatility_path"]), cfg)


def old_ticker_paths(cfg: Dict[str, Any], ticker: str) -> pd.DataFrame:
    """Tín hiệu từng path của TBL cũ đã lưu ở Bước 23.

    Tìm theo thư mục đang có, không theo mã băm: chạy lại Bước 21 có thể làm đặc trưng lệch rất nhỏ và đổi mã băm.
    """
    found = sorted(ticker_path(cfg, ticker).parent.glob("cpcv_pilot_*/path_signals.parquet"))
    if len(found) != 1:
        raise FileNotFoundError(f"{ticker}: cần đúng một thư mục cpcv_pilot_* có path_signals.parquet, tìm thấy {len(found)}.")
    return pd.read_parquet(found[0])


def alpha_beta(returns: np.ndarray, market: np.ndarray, lags: int = 20) -> Dict[str, float]:
    """Hồi quy lợi suất ngày của chiến lược theo mua và giữ. t của alpha dùng sai số Newey-West.

    appraisal_ratio = alpha năm hóa / độ lệch chuẩn phần dư năm hóa: Sharpe của phần lợi nhuận không
    giải thích được bằng việc nắm giữ thị trường.
    """
    x = np.column_stack([np.ones(len(market)), market])
    xtx_inv = np.linalg.inv(x.T @ x)
    coef = xtx_inv @ x.T @ returns
    e = returns - x @ coef
    g = x * e[:, None]
    s = g.T @ g
    for k in range(1, lags + 1):
        w = g[k:].T @ g[:-k]
        s += (1.0 - k / (lags + 1.0)) * (w + w.T)
    se = np.sqrt(np.diag(xtx_inv @ s @ xtx_inv))
    sd = e.std(ddof=2)
    return {"alpha_annual": float(coef[0] * ANN), "beta": float(coef[1]), "alpha_t": float(coef[0] / se[0]) if se[0] > 0 else 0.0,
            "appraisal_ratio": float(coef[0] / sd * np.sqrt(ANN)) if sd > 1e-12 else 0.0}


def buy_hold_returns(bars: pd.DataFrame, cost: float) -> np.ndarray:
    """Lợi suất ngày của mua và giữ, mua tại Open phiên đầu có trả phí."""
    c = bars["Close"].to_numpy(dtype=np.float64)
    prev = np.concatenate([[float(bars["Open"].iloc[0]) * (1.0 + cost)], c[:-1]])
    return c / prev - 1.0


def equal_weight(columns: Dict[str, pd.Series] | Iterable[pd.Series]) -> pd.Series:
    """Danh mục chia đều cho các mã đang có dữ liệu tại mỗi ngày."""
    items = columns.values() if isinstance(columns, dict) else columns
    return pd.concat(list(items), axis=1).mean(axis=1)


def p_value(observed: float, null: np.ndarray) -> float:
    """Tỷ lệ lượt ngẫu nhiên đạt ít nhất bằng kết quả thật (một phía, có cộng 1)."""
    return float((1 + np.sum(null >= observed)) / (1 + len(null)))


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


def log_trials(cfg: Dict[str, Any], step: int, returns: pd.DataFrame, info: Optional[Dict[str, Any]] = None) -> None:
    """Ghi lợi suất ngày của mọi cấu hình đã thử (cột 'cấu hình|path'), để Bước 39 tính PBO và DSR."""
    folder = out_dir(cfg, "trials")
    returns.astype(np.float64).to_parquet(folder / f"step{step}_returns.parquet")
    configs: List[str] = list(dict.fromkeys(c.split("|")[0] for c in returns.columns))
    write_json(folder / f"step{step}_trials.json", {"step": step, "configs": configs, **(info or {})})
