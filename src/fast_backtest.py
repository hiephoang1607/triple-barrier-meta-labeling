"""Bản nhanh của run_event_driven_backtest, dùng khi phải backtest hàng nghìn chuỗi tín hiệu ngẫu nhiên.

Cùng quy ước khớp lệnh, rào giá, phí và giới hạn vốn với src/backtest.py, nhưng chỉ hỗ trợ một mã, không
đổi size và không có phanh drawdown. tests/test_improve.py kiểm tra hai bản cho cùng một đường vốn.
Cần numba để chạy nhanh. Không có numba thì vẫn đúng nhưng chậm hơn nhiều. File này không chạy trực tiếp.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.backtest import BacktestConfig

try:
    from numba import njit
except ImportError:  # vẫn chạy được, chỉ chậm hơn
    def njit(*args: Any, **kwargs: Any):  # type: ignore[misc]
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


@njit(cache=False)
def _simulate(o, h, l, c, vol, signal, pt_mult, sl_mult, vdays, max_pos, unit, cost, capital, max_lev):
    """signal: size có dấu tại Close[t]. Trả về (vốn cuối ngày, giá trị giao dịch, số lệnh, tổng phí, tỷ trọng gộp)."""
    n = len(c)
    equity, traded, gross_exp = np.empty(n), np.zeros(n), np.zeros(n)
    sh, pt, sl = np.zeros(max_pos), np.zeros(max_pos), np.zeros(max_pos)
    vb = np.zeros(max_pos, np.int64)
    used = np.zeros(max_pos, np.bool_)
    cash, n_trades, fees = capital, 0, 0.0
    for t in range(n):
        ot = o[t]
        for k in range(max_pos):          # gap qua rào ngay lúc mở cửa
            if not used[k]:
                continue
            if sh[k] > 0:
                out = ot <= sl[k] or ot >= pt[k]
            else:
                out = ot >= sl[k] or ot <= pt[k]
            if out:
                notional = abs(sh[k]) * ot
                cash += sh[k] * ot - notional * cost
                fees += notional * cost
                traded[t] += notional
                used[k] = False
        if t > 0 and signal[t - 1] != 0.0 and vol[t - 1] > 0.0:
            slot, eq, gross = -1, cash, 0.0
            for k in range(max_pos):
                if used[k]:
                    eq += sh[k] * ot
                    gross += abs(sh[k]) * ot
                elif slot < 0:
                    slot = k
            if slot >= 0 and eq > 0.0 and ot > 0.0:
                side = 1.0 if signal[t - 1] > 0 else -1.0
                room = max(0.0, max_lev * eq - gross)
                afford = max(0.0, (cash - 1e-6) / (1.0 + cost)) if side > 0 else room
                notional = min(eq * unit * min(abs(signal[t - 1]), 1.0), room / (1.0 + cost), afford)
                if notional > 10.0:
                    sh[slot] = side * notional / ot
                    cash -= sh[slot] * ot + notional * cost
                    fees += notional * cost
                    traded[t] += notional
                    pt[slot] = ot * (1.0 + side * pt_mult * vol[t - 1])
                    sl[slot] = ot * (1.0 - side * sl_mult * vol[t - 1])
                    vb[slot] = min(t - 1 + vdays, n - 1)
                    used[slot] = True
                    n_trades += 1
        eq, gross = 0.0, 0.0
        for k in range(max_pos):          # trong phiên: chạm cả hai rào thì tính cắt lỗ trước
            if not used[k]:
                continue
            if sh[k] > 0:
                hit_sl, hit_pt = l[t] <= sl[k], h[t] >= pt[k]
            else:
                hit_sl, hit_pt = h[t] >= sl[k], l[t] <= pt[k]
            px = sl[k] if hit_sl else pt[k] if hit_pt else c[t] if t >= vb[k] else -1.0
            if px >= 0.0:
                notional = abs(sh[k]) * px
                cash += sh[k] * px - notional * cost
                fees += notional * cost
                traded[t] += notional
                used[k] = False
            else:
                eq += sh[k] * c[t]
                gross += abs(sh[k]) * c[t]
        equity[t] = cash + eq
        gross_exp[t] = gross / equity[t] if equity[t] > 0 else 0.0
    return equity, traded, n_trades, fees, gross_exp


def bar_arrays(bars: pd.DataFrame, vol_col: str) -> Tuple[np.ndarray, ...]:
    """Mảng Open, High, Low, Close và volatility (NaN thành 0, nghĩa là không vào lệnh)."""
    x = tuple(bars[k].to_numpy(dtype=np.float64) for k in ("Open", "High", "Low", "Close"))
    return (*x, np.nan_to_num(bars[vol_col].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0))


def simulate(arrays: Tuple[np.ndarray, ...], signal: np.ndarray, config: BacktestConfig) -> Dict[str, Any]:
    """Backtest một chuỗi size có dấu, mỗi phần tử ứng với một phiên của bars."""
    equity, traded, n_trades, fees, gross = _simulate(
        *arrays, signal.astype(np.float64), config.pt_mult, config.sl_mult, config.vertical_days,
        config.max_concurrent_positions, config.unit_fraction, config.one_way_cost_rate,
        config.initial_capital, config.max_leverage)
    ret = np.diff(equity, prepend=equity[0]) / np.concatenate([[equity[0]], equity[:-1]])
    prev = np.concatenate([[config.initial_capital], equity[:-1]])
    return {"returns": ret, "equity": equity, "n_trades": int(n_trades), "costs": float(fees),
            "turnover": float((traded / prev).mean() * config.annualization_factor),
            "exposure": float(gross.mean())}


def sharpe(returns: np.ndarray, ann: float = 252.0) -> float:
    s = returns.std(ddof=1)
    return float(returns.mean() / s * np.sqrt(ann)) if s > 1e-12 else 0.0
