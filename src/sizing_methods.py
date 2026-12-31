"""Gom mọi cách đặt size của Project 13 (Bước 25-28) về một chỗ, dùng cho các bước so sánh sau.

File này không chạy trực tiếp.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, NamedTuple, Optional

import pandas as pd

from src.backtest import BacktestConfig, ResizeFn
from src.sizing_backtest import fixed_size_signals, sizing_config
from src.sizing_concurrency import concurrency_signals
from src.sizing_dynamic import dynamic_signals, make_resize
from src.sizing_probability import probability_signals


class SizingMethod(NamedTuple):
    signals: pd.DataFrame
    config: BacktestConfig
    make_resize: Optional[Callable[[pd.DataFrame], ResizeFn]]


def all_methods(cfg: Dict[str, Any]) -> List[str]:
    p13 = cfg["sizing"]
    return ["fixed", *p13["prob_methods"], *p13["concurrency_methods"], *p13["dynamic_methods"]]


def build_method(paths: pd.DataFrame, method: str, cfg: Dict[str, Any]) -> SizingMethod:
    """Tín hiệu, vốn mỗi lệnh và hàm đổi size của một cách. `paths` cần cột meta_train_win_rate."""
    p13 = cfg["sizing"]
    if method == "fixed":
        return SizingMethod(fixed_size_signals(paths), sizing_config(cfg, float(p13["baseline_fraction"])), None)
    if method in p13["prob_methods"]:
        return SizingMethod(probability_signals(paths, method, cfg), sizing_config(cfg), None)
    if method in p13["concurrency_methods"]:
        return SizingMethod(concurrency_signals(paths, method, cfg), sizing_config(cfg), None)
    if method in p13["dynamic_methods"]:
        return SizingMethod(dynamic_signals(paths, method, cfg), sizing_config(cfg), make_resize(method, cfg))
    raise ValueError(f"Không có cách đặt size '{method}'.")
