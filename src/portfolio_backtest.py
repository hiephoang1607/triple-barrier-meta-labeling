"""Mô phỏng một danh mục nhiều mã dùng chung vốn, cùng quy ước khớp lệnh với src/backtest.py (Bước 38).

Khác backtest từng mã: mọi lệnh tranh nhau một lượng vốn và một số vị trí. Khi thiếu chỗ, lệnh có mức ưu tiên cao
hơn được vào trước. Phanh drawdown có quy tắc khởi động lại: sau brake_restart_days phiên liên tiếp mà size bị cắt
còn tối đa brake_restart_level, mốc đỉnh vốn được đặt lại bằng vốn hiện tại. File này không chạy trực tiếp.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.fast_backtest import njit


@njit(cache=False)
def _simulate(o, h, l, c, vol, size, prio, pt_m, sl_m, vdays, max_pos, unit, cost, capital, max_gross, soft, hard, restart, level):
    n, k_all = c.shape
    equity, traded, gross_exp = np.empty(n), np.zeros(n), np.zeros(n)
    n_open, brake_days = np.zeros(n, np.int64), np.zeros(n, np.bool_)
    sh, pt, sl, last = np.zeros(max_pos), np.zeros(max_pos), np.zeros(max_pos), np.zeros(max_pos)
    vb, tk = np.zeros(max_pos, np.int64), np.zeros(max_pos, np.int64)
    used = np.zeros(max_pos, np.bool_)
    cash, peak, brake, stopped, restarts, n_trades, skipped, fees = capital, capital, 1.0, 0, 0, 0, 0, 0.0
    for t in range(n):
        for j in range(max_pos):
            if used[j] and not np.isnan(o[t, tk[j]]):
                px = o[t, tk[j]]
                last[j] = px
                if (sh[j] > 0 and (px <= sl[j] or px >= pt[j])) or (sh[j] < 0 and (px >= sl[j] or px <= pt[j])):
                    v = abs(sh[j]) * px
                    cash += sh[j] * px - v * cost
                    fees += v * cost
                    traded[t] += v
                    used[j] = False
        if t > 0:
            for q in np.argsort(-prio[t - 1]):
                s = size[t - 1, q]
                if s == 0.0 or np.isnan(o[t, q]) or not vol[t - 1, q] > 0.0:
                    continue
                slot, eq, gross = -1, cash, 0.0
                for j in range(max_pos):
                    if used[j]:
                        eq += sh[j] * last[j]
                        gross += abs(sh[j]) * last[j]
                    elif slot < 0:
                        slot = j
                side = 1.0 if s > 0 else -1.0
                room = max(0.0, max_gross * eq - gross)
                afford = max(0.0, (cash - 1e-6) / (1.0 + cost)) if side > 0 else room
                v = min(eq * unit * abs(s) * brake, room / (1.0 + cost), afford)
                if slot < 0 or v <= 10.0:
                    skipped += 1
                    continue
                px = o[t, q]
                sh[slot], last[slot], tk[slot], used[slot] = side * v / px, px, q, True
                cash -= sh[slot] * px + v * cost
                fees += v * cost
                traded[t] += v
                pt[slot] = px * (1.0 + side * pt_m * vol[t - 1, q])
                sl[slot] = px * (1.0 - side * sl_m * vol[t - 1, q])
                vb[slot] = min(t - 1 + vdays, n - 1)
                n_trades += 1
        eq, gross = 0.0, 0.0
        for j in range(max_pos):
            if not used[j]:
                continue
            q = tk[j]
            px = -1.0
            if not np.isnan(c[t, q]):
                last[j] = c[t, q]
                if sh[j] > 0:
                    hit_sl, hit_pt = l[t, q] <= sl[j], h[t, q] >= pt[j]
                else:
                    hit_sl, hit_pt = h[t, q] >= sl[j], l[t, q] <= pt[j]
                px = sl[j] if hit_sl else pt[j] if hit_pt else c[t, q] if t >= vb[j] else -1.0
            if px >= 0.0:
                v = abs(sh[j]) * px
                cash += sh[j] * px - v * cost
                fees += v * cost
                traded[t] += v
                used[j] = False
            else:
                eq += sh[j] * last[j]
                gross += abs(sh[j]) * last[j]
                n_open[t] += 1
        equity[t] = cash + eq
        gross_exp[t] = gross / equity[t] if equity[t] > 0 else 0.0
        peak = max(peak, equity[t])
        if hard > 0.0:
            brake = min(max((hard - (1.0 - equity[t] / peak)) / (hard - soft), 0.0), 1.0)
            stopped = stopped + 1 if brake <= level else 0
            if stopped >= restart:
                peak, brake, stopped, restarts = equity[t], 1.0, 0, restarts + 1
            brake_days[t] = brake < 1.0
    return equity, traded, gross_exp, n_open, brake_days, n_trades, skipped, fees, restarts


def simulate_portfolio(panel: Dict[str, np.ndarray], size: np.ndarray, priority: np.ndarray, barrier: Tuple[float, float], vertical_days: int,
                       max_positions: int, max_gross: float, cost: float, capital: float,
                       brake: Optional[Tuple[float, float, int, float]] = None) -> Dict[str, Any]:
    """panel: ma trận ngày x mã của Open, High, Low, Close, vol. size: size có dấu tại Close, 1 = 1/max_positions vốn."""
    soft, hard, restart, level = brake if brake is not None else (0.0, 0.0, 0, 0.0)
    eq, traded, gross, n_open, braked, n_trades, skipped, fees, restarts = _simulate(
        *(panel[k] for k in ("Open", "High", "Low", "Close", "vol")), size, np.where(size != 0, priority, -np.inf), float(barrier[0]), float(barrier[1]),
        int(vertical_days), int(max_positions), 1.0 / max_positions, float(cost), float(capital), float(max_gross), float(soft), float(hard), int(restart), float(level))
    prev = np.concatenate([[capital], eq[:-1]])
    peak = np.maximum.accumulate(np.concatenate([[capital], eq]))[1:]
    return {"returns": eq / prev - 1.0, "equity": eq, "max_drawdown": float((1 - eq / peak).max()), "turnover": float((traded / prev).mean() * 252),
            "exposure": float(gross.mean()), "avg_positions": float(n_open.mean()), "max_positions": int(n_open.max()), "days_braked": int(braked.sum()),
            "n_trades": int(n_trades), "signals_skipped": int(skipped), "costs": float(fees), "restarts": int(restarts)}
