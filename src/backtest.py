from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew


EULER_MASCHERONI = 0.5772156649015329

# (thời điểm tín hiệu, chiều, giá vào, volatility tại tín hiệu, giá đóng cửa phiên trước) -> size mới [0, 1]
ResizeFn = Callable[[pd.Timestamp, int, float, float, float], float]


@dataclass
class BacktestConfig:
    """Tham số vận hành cho bộ mô phỏng Backtest hướng sự kiện (Event-Driven)."""

    initial_capital: float = 100_000.0
    commission_bps: float = 2.0
    slippage_bps: float = 3.0
    max_concurrent_positions: int = 3
    max_leverage: float = 1.0
    pt_mult: float = 2.0
    sl_mult: float = 1.0
    vertical_days: int = 20
    use_bet_size: bool = True
    # Tỷ lệ vốn của một lệnh có bet_size = 1. None: chia đều vốn cho max_concurrent_positions
    position_fraction: Optional[float] = None
    # Kiểm soát rủi ro, mặc định tắt
    min_resize: float = 0.0                  # Chỉ đổi size lệnh đang mở khi lệch hơn mức này
    dd_soft_limit: Optional[float] = None    # Drawdown vượt mức này thì giảm dần size
    dd_hard_limit: Optional[float] = None    # Drawdown tới mức này thì ngừng mở lệnh
    annualization_factor: int = 252
    benchmark_sr: float = 0.0
    n_trials: int = 45

    def __post_init__(self) -> None:
        if self.position_fraction is not None and not 0.0 < self.position_fraction <= 1.0:
            raise ValueError("position_fraction phải nằm trong (0, 1].")
        if (self.dd_soft_limit is None) != (self.dd_hard_limit is None):
            raise ValueError("dd_soft_limit và dd_hard_limit phải được đặt cùng nhau.")
        if self.dd_soft_limit is not None and not 0.0 <= self.dd_soft_limit < self.dd_hard_limit < 1.0:
            raise ValueError("Cần 0 <= dd_soft_limit < dd_hard_limit < 1.")

    def drawdown_brake(self, drawdown: float) -> float:
        """Hệ số nhân size: 1 tới dd_soft_limit, giảm tuyến tính về 0 tại dd_hard_limit."""
        if self.dd_soft_limit is None or self.dd_hard_limit is None:
            return 1.0
        room = (self.dd_hard_limit - drawdown) / (self.dd_hard_limit - self.dd_soft_limit)
        return float(np.clip(room, 0.0, 1.0))

    @property
    def unit_fraction(self) -> float:
        """Tỷ lệ vốn cấp cho một lệnh có bet_size = 1."""
        if self.position_fraction is not None:
            return self.position_fraction
        return 1.0 / self.max_concurrent_positions

    @property
    def one_way_cost_rate(self) -> float:
        """Tổng chi phí giao dịch một chiều (commission + slippage) theo tỷ lệ thập phân."""
        return (self.commission_bps + self.slippage_bps) / 10_000.0


@dataclass
class _OpenPosition:
    """Trạng thái nội bộ của một vị thế đang mở."""

    trade_id: int
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry_bar_idx: int
    vertical_bar_idx: int
    side: int
    bet_size: float
    meta_prob: float
    vol_at_signal: float
    entry_price: float
    shares: float          # > 0 nếu Long, < 0 nếu Short
    entry_notional: float
    entry_cost: float
    pt_price: float
    sl_price: float
    # Ba trường dưới chỉ thay đổi khi vị thế được đổi size (Project 13, size động)
    avg_price: float
    peak_notional: float
    realized_pnl: float = 0.0
    n_resizes: int = 0


def compute_hhi(returns: pd.Series) -> float:
    """
    Tính chỉ số tập trung Herfindahl-Hirschman Index (HHI) chuẩn hóa.
    Trả về giá trị trong [0, 1]; giá trị càng thấp nghĩa là lợi nhuận/rủi ro càng phân tán đều.
    """
    clean_ret = pd.Series(returns).dropna()
    n = clean_ret.shape[0]
    if n <= 2:
        return float("nan")
    total = clean_ret.sum()
    if np.isclose(total, 0.0):
        return float("nan")
    weights = clean_ret / total
    hhi_raw = float((weights ** 2).sum())
    hhi_norm = (hhi_raw - (1.0 / n)) / (1.0 - (1.0 / n))
    return float(np.clip(hhi_norm, 0.0, 1.0))


def compute_drawdown_and_tuw(equity_series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """
    Tính chuỗi Drawdown (DD) và Time under Water (TuW tính theo năm) giữa các đỉnh HWM.
    """
    eq = pd.Series(equity_series).dropna()
    if eq.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    df0 = eq.to_frame("pnl")
    df0["hwm"] = eq.expanding().max()
    df1 = df0.groupby("hwm", sort=False)["pnl"].min().reset_index()
    df1.columns = ["hwm", "min"]
    df1.index = df0["hwm"].drop_duplicates(keep="first").index
    df1 = df1[df1["hwm"] > df1["min"]]

    if df1.empty:
        return pd.Series([0.0], index=[eq.index[0]]), pd.Series([0.0], index=[eq.index[0]])

    dd = 1.0 - (df1["min"] / df1["hwm"])
    if df1.shape[0] > 1 and isinstance(df1.index, pd.DatetimeIndex):
        tuw_years = (df1.index[1:] - df1.index[:-1]) / np.timedelta64(1, "D") / 365.25
        tuw = pd.Series(tuw_years, index=df1.index[:-1])
    else:
        tuw = pd.Series(dtype=float)

    return dd, tuw


def compute_probabilistic_sharpe_ratio(
    daily_returns: pd.Series,
    benchmark_sr: float = 0.0,
) -> float:
    """
    Tính Probabilistic Sharpe Ratio (PSR).
    Lưu ý: SR_hat và SR* phải ở cùng tần suất lấy mẫu gốc (tần suất ngày, chưa nhân sqrt(252)).
    """
    r = pd.Series(daily_returns).dropna().to_numpy(dtype=float)
    n_obs = r.shape[0]
    if n_obs < 3:
        return float("nan")

    std_r = float(np.std(r, ddof=1))
    if std_r <= 1e-12:
        return 0.0

    sr_hat = float(np.mean(r)) / std_r
    gamma_3 = float(skew(r, bias=False))
    gamma_4 = float(kurtosis(r, fisher=False, bias=False))  # Pearson kurtosis (= 3 cho phân phối chuẩn)

    denom_sq = 1.0 - gamma_3 * sr_hat + ((gamma_4 - 1.0) / 4.0) * (sr_hat ** 2)
    if denom_sq <= 1e-12:
        return float("nan")

    z_stat = (sr_hat - benchmark_sr) * np.sqrt(n_obs - 1.0) / np.sqrt(denom_sq)
    return float(norm.cdf(z_stat))


def compute_deflated_sharpe_ratio(
    daily_returns: pd.Series,
    n_trials: int,
    trial_sr_variance: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Tính Deflated Sharpe Ratio (DSR) và ngưỡng bác bỏ SR*.
    Hiệu chỉnh sai lệch chọn lọc (Selection Bias / Multiple Testing) qua N_trials đã thử.
    """
    r = pd.Series(daily_returns).dropna().to_numpy(dtype=float)
    n_obs = r.shape[0]
    if n_obs < 3:
        return float("nan"), float("nan")

    std_r = float(np.std(r, ddof=1))
    if std_r <= 1e-12:
        return 0.0, 0.0

    sr_hat = float(np.mean(r)) / std_r
    gamma_3 = float(skew(r, bias=False))
    gamma_4 = float(kurtosis(r, fisher=False, bias=False))

    # Nếu chưa có phương sai chéo từ danh sách trials, ước lượng phương sai lý thuyết của SR_hat
    if trial_sr_variance is None or trial_sr_variance <= 0.0:
        sr_var = max(
            1e-6,
            (1.0 - gamma_3 * sr_hat + ((gamma_4 - 1.0) / 4.0) * (sr_hat ** 2)) / max(1, n_obs - 1),
        )
    else:
        sr_var = float(trial_sr_variance)

    if n_trials <= 1:
        sr_star = 0.0
    else:
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        sr_star = float(np.sqrt(sr_var) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2))

    dsr = compute_probabilistic_sharpe_ratio(daily_returns, benchmark_sr=sr_star)
    return dsr, sr_star


def run_event_driven_backtest(
    bars_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    config: BacktestConfig,
    vol_col: str = "vol_yang_zhang",
    resize_fn: Optional[ResizeFn] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mô phỏng giao dịch thực tế từng thanh giá (Event-Driven Bar-by-Bar Backtest):
    1. Tín hiệu phát sinh tại Close[t0] -> khớp lệnh tại Open[t0 + 1] (zero lookahead).
    2. Đặt rào ngang động PT / SL từ giá khớp Open[t_entry] và volatility tại t0.
    3. Quét chạm rào theo High / Low từng bar; nếu cả SL và PT cùng chạm trong 1 bar,
       giả định chạm SL trước (bảo thủ). Hỗ trợ xử lý gap qua rào tại Open phiên kế tiếp.
    4. Trừ commission + slippage mỗi chiều; giới hạn số vị thế đồng thời và không dùng đòn bẩy.
    5. Nếu có resize_fn: mỗi phiên sau phiên vào lệnh, size mới tính từ Close[t-1] và khớp tại Open[t].
       Rào PT / SL giữ nguyên. Size 0 thì về 0 cổ phiếu nhưng vẫn theo dõi tới khi chạm rào.
    6. Nếu đặt dd_soft_limit / dd_hard_limit: size của lệnh mới và của mỗi lần đổi size được nhân với
       hệ số phanh, tính từ drawdown lúc đóng cửa phiên trước.
    """
    required_cols = {"Open", "High", "Low", "Close", vol_col}
    missing = required_cols - set(bars_df.columns)
    if missing:
        raise KeyError(f"Thiếu các cột bắt buộc trong bars_df: {missing}")

    bars = bars_df.sort_index().copy()
    n_bars = len(bars)
    bar_index = bars.index

    opens = bars["Open"].to_numpy(dtype=float)
    highs = bars["High"].to_numpy(dtype=float)
    lows = bars["Low"].to_numpy(dtype=float)
    closes = bars["Close"].to_numpy(dtype=float)
    vols = bars[vol_col].to_numpy(dtype=float)

    # Chuẩn hóa bảng tín hiệu đầu vào từ Bước 10 (hoặc Primary Model)
    sigs = signals_df.sort_index().copy()
    if "bet_signal" in sigs.columns:
        raw_signal = sigs["bet_signal"].astype(float)
    elif "primary_side" in sigs.columns:
        raw_signal = sigs["primary_side"].astype(float)
    elif "side" in sigs.columns:
        raw_signal = sigs["side"].astype(float)
    else:
        raise KeyError("signals_df phải chứa cột 'bet_signal', 'primary_side' hoặc 'side'.")

    active_sigs = sigs[raw_signal.abs() > 1e-9].copy()

    # Ánh xạ tín hiệu tại Close[t0] -> lịch chờ vào lệnh tại Open[t0 + 1]
    pending_entries_by_bar: Dict[int, Dict[str, Any]] = {}
    bar_pos_lookup = {ts: idx for idx, ts in enumerate(bar_index)}

    for t0, row in active_sigs.iterrows():
        if t0 not in bar_pos_lookup:
            continue
        i0 = bar_pos_lookup[t0]
        i_entry = i0 + 1
        if i_entry >= n_bars:
            continue  # Tín hiệu ở phiên cuối cùng, chưa có phiên kế tiếp để khớp Open

        sig_val = float(raw_signal.loc[t0])
        side = 1 if sig_val > 0 else -1
        b_size = float(row["bet_size"]) if ("bet_size" in row and config.use_bet_size) else 1.0
        b_size = float(np.clip(b_size, 0.0, 1.0))
        if b_size <= 0.0:
            continue

        sigma_t0 = float(vols[i0])
        if not np.isfinite(sigma_t0) or sigma_t0 <= 0.0:
            continue

        # Nếu có nhiều tín hiệu cùng xếp hàng vào một bar Open, ưu tiên tín hiệu có bet_size lớn hơn
        if i_entry not in pending_entries_by_bar or b_size > pending_entries_by_bar[i_entry]["bet_size"]:
            pending_entries_by_bar[i_entry] = {
                "signal_time": t0,
                "signal_bar_idx": i0,
                "entry_bar_idx": i_entry,
                "vertical_bar_idx": min(i0 + config.vertical_days, n_bars - 1),
                "side": side,
                "bet_size": b_size,
                "meta_prob": float(row.get("meta_prob", np.nan)),
                "vol_at_signal": sigma_t0,
            }

    cash = float(config.initial_capital)
    active_positions: List[_OpenPosition] = []
    completed_trades: List[Dict[str, Any]] = []
    trade_counter = 0
    one_way_cost = config.one_way_cost_rate

    daily_equity = np.zeros(n_bars, dtype=float)
    daily_cash = np.zeros(n_bars, dtype=float)
    daily_gross_exp = np.zeros(n_bars, dtype=float)
    daily_net_exp = np.zeros(n_bars, dtype=float)
    daily_active_count = np.zeros(n_bars, dtype=int)
    daily_traded_notional = np.zeros(n_bars, dtype=float)
    daily_brake = np.ones(n_bars, dtype=float)
    peak_equity = float(config.initial_capital)
    brake = 1.0  # Hệ số phanh áp dụng cho Open[t], tính từ Close[t-1]

    def _close_position(
        pos: _OpenPosition,
        exit_bar_idx: int,
        exit_price: float,
        exit_reason: str,
    ) -> float:
        nonlocal cash
        exit_notional = abs(pos.shares) * exit_price
        exit_cost = exit_notional * one_way_cost
        # Cập nhật tiền mặt: bán lại cổ phiếu (nếu Long) hoặc mua trả cổ phiếu (nếu Short)
        cash += pos.shares * exit_price - exit_cost

        gross_pnl = pos.realized_pnl + pos.shares * (exit_price - pos.avg_price)
        net_pnl = gross_pnl - pos.entry_cost - exit_cost
        net_ret = net_pnl / pos.peak_notional if pos.peak_notional > 0 else 0.0
        gross_ret = gross_pnl / pos.peak_notional if pos.peak_notional > 0 else 0.0

        completed_trades.append(
            {
                "trade_id": pos.trade_id,
                "signal_time": pos.signal_time,
                "entry_time": pos.entry_time,
                "exit_time": bar_index[exit_bar_idx],
                "holding_bars": int(exit_bar_idx - pos.entry_bar_idx + 1),
                "side": pos.side,
                "bet_size": pos.bet_size,
                "meta_prob": pos.meta_prob,
                "vol_at_signal": pos.vol_at_signal,
                "entry_price": pos.entry_price,
                "exit_price": exit_price,
                "pt_price": pos.pt_price,
                "sl_price": pos.sl_price,
                "shares": pos.shares,
                "entry_notional": pos.entry_notional,
                "exit_notional": exit_notional,
                "total_cost": pos.entry_cost + exit_cost,
                "gross_pnl": gross_pnl,
                "net_pnl": net_pnl,
                "gross_ret": gross_ret,
                "net_ret": net_ret,
                "exit_reason": exit_reason,
                "n_resizes": pos.n_resizes,
            }
        )
        return exit_notional

    def _resize_position(pos: _OpenPosition, size: float, price: float) -> float:
        """Mua bán phần chênh lệch để vị thế có size mới. Trả về giá trị đã giao dịch."""
        nonlocal cash
        equity = cash + sum(p.shares * price for p in active_positions)
        target = max(0.0, equity) * config.unit_fraction * size
        current = abs(pos.shares) * price
        if target > current:
            gross = sum(abs(p.shares) * price for p in active_positions)
            room = max(0.0, config.max_leverage * equity - gross) / (1.0 + one_way_cost)
            if pos.side == 1:
                room = min(room, max(0.0, (cash - 1e-6) / (1.0 + one_way_cost)))
            target = current + min(target - current, room)
        new_shares = pos.side * target / price
        delta = new_shares - pos.shares
        traded = abs(delta) * price
        if abs(new_shares) > abs(pos.shares):
            pos.avg_price = (pos.shares * pos.avg_price + delta * price) / new_shares
        else:
            pos.realized_pnl += -delta * (price - pos.avg_price)
        cost = traded * one_way_cost
        cash -= delta * price + cost
        pos.entry_cost += cost
        pos.shares = new_shares
        pos.bet_size = size
        pos.peak_notional = max(pos.peak_notional, abs(new_shares) * price)
        pos.n_resizes += 1
        return traded

    for t in range(n_bars):
        open_t = opens[t]
        high_t = highs[t]
        low_t = lows[t]
        close_t = closes[t]
        traded_notional_today = 0.0

        # PHA 1: MỞ CỬA PHIÊN (Open[t])
        # 1a. Kiểm tra các vị thế mở từ phiên trước bị gap qua rào ngay tại Open[t]

        still_open_after_open: List[_OpenPosition] = []
        for pos in active_positions:
            if pos.side == 1:
                if open_t <= pos.sl_price:
                    traded_notional_today += _close_position(pos, t, open_t, "sl_gap")
                    continue
                if open_t >= pos.pt_price:
                    traded_notional_today += _close_position(pos, t, open_t, "pt_gap")
                    continue
            else:
                if open_t >= pos.sl_price:
                    traded_notional_today += _close_position(pos, t, open_t, "sl_gap")
                    continue
                if open_t <= pos.pt_price:
                    traded_notional_today += _close_position(pos, t, open_t, "pt_gap")
                    continue
            still_open_after_open.append(pos)
        active_positions = still_open_after_open

        # Đổi size các vị thế còn mở, theo giá đóng cửa phiên trước
        if resize_fn is not None:
            for pos in active_positions:
                size = brake * float(np.clip(resize_fn(
                    pos.signal_time, pos.side, pos.entry_price, pos.vol_at_signal, closes[t - 1]
                ), 0.0, 1.0))
                if abs(size - pos.bet_size) > config.min_resize + 1e-9:
                    traded_notional_today += _resize_position(pos, size, open_t)

        # 1b. Khớp lệnh mới tại Open[t] từ tín hiệu Close[t-1] nếu còn slot & hạn mức đòn bẩy
        if t in pending_entries_by_bar and len(active_positions) < config.max_concurrent_positions:
            order = pending_entries_by_bar[t]
            equity_at_open = cash + sum(p.shares * open_t for p in active_positions)
            gross_at_open = sum(abs(p.shares) * open_t for p in active_positions)

            if equity_at_open > 0.0 and open_t > 0.0:
                bet_size = order["bet_size"] * brake
                slot_budget = equity_at_open * config.unit_fraction * bet_size
                max_remaining_gross = max(0.0, config.max_leverage * equity_at_open - gross_at_open)
                # Giới hạn không dùng đòn bẩy và không vượt quá tiền mặt khả dụng
                max_affordable = max(0.0, (cash - 1e-6) / (1.0 + one_way_cost)) if order["side"] == 1 else max_remaining_gross
                target_notional = min(slot_budget, max_remaining_gross / (1.0 + one_way_cost), max_affordable)

                if target_notional > 10.0:  # Bỏ qua lệnh vụn không đáng kể
                    trade_counter += 1
                    shares = order["side"] * (target_notional / open_t)
                    entry_cost = target_notional * one_way_cost
                    cash -= shares * open_t + entry_cost
                    traded_notional_today += target_notional

                    pt_dist = config.pt_mult * order["vol_at_signal"]
                    sl_dist = config.sl_mult * order["vol_at_signal"]
                    if order["side"] == 1:
                        pt_price = open_t * (1.0 + pt_dist)
                        sl_price = open_t * (1.0 - sl_dist)
                    else:
                        pt_price = open_t * (1.0 - pt_dist)
                        sl_price = open_t * (1.0 + sl_dist)

                    active_positions.append(
                        _OpenPosition(
                            trade_id=trade_counter,
                            signal_time=order["signal_time"],
                            entry_time=bar_index[t],
                            entry_bar_idx=t,
                            vertical_bar_idx=order["vertical_bar_idx"],
                            side=order["side"],
                            bet_size=bet_size,
                            meta_prob=order["meta_prob"],
                            vol_at_signal=order["vol_at_signal"],
                            entry_price=open_t,
                            shares=shares,
                            entry_notional=target_notional,
                            entry_cost=entry_cost,
                            pt_price=pt_price,
                            sl_price=sl_price,
                            avg_price=open_t,
                            peak_notional=target_notional,
                        )
                    )

        # PHA 2: TRONG PHIÊN & ĐÓNG CỬA (High[t], Low[t], Close[t])
        # Quy tắc bảo thủ: Nếu cả SL và PT cùng nằm trong biên [Low[t], High[t]],
        # giả định chạm SL trước!
        
        still_open_at_close: List[_OpenPosition] = []
        for pos in active_positions:
            if pos.side == 1:
                hit_sl = low_t <= pos.sl_price
                hit_pt = high_t >= pos.pt_price
            else:
                hit_sl = high_t >= pos.sl_price
                hit_pt = low_t <= pos.pt_price

            if hit_sl:
                traded_notional_today += _close_position(pos, t, pos.sl_price, "sl")
            elif hit_pt:
                traded_notional_today += _close_position(pos, t, pos.pt_price, "pt")
            elif t >= pos.vertical_bar_idx:
                traded_notional_today += _close_position(pos, t, close_t, "vertical")
            else:
                still_open_at_close.append(pos)
        active_positions = still_open_at_close

        # PHA 3: HẠCH TOÁN MARK-TO-MARKET CUỐI NGÀY (Close[t])

        mtm_value = sum(p.shares * close_t for p in active_positions)
        gross_val = sum(abs(p.shares) * close_t for p in active_positions)
        eq_t = cash + mtm_value

        daily_brake[t] = brake
        peak_equity = max(peak_equity, eq_t)
        brake = config.drawdown_brake(1.0 - eq_t / peak_equity)

        daily_equity[t] = eq_t
        daily_cash[t] = cash
        daily_gross_exp[t] = gross_val / eq_t if eq_t > 0 else 0.0
        daily_net_exp[t] = mtm_value / eq_t if eq_t > 0 else 0.0
        daily_active_count[t] = sum(p.shares != 0.0 for p in active_positions)
        daily_traded_notional[t] = traded_notional_today

    daily_df = pd.DataFrame(
        {
            "close": closes,
            "equity": daily_equity,
            "cash": daily_cash,
            "gross_exposure": daily_gross_exp,
            "net_exposure": daily_net_exp,
            "active_positions": daily_active_count,
            "traded_notional": daily_traded_notional,
            "drawdown_brake": daily_brake,
        },
        index=bar_index,
    )
    daily_df["strategy_ret"] = daily_df["equity"].pct_change().fillna(0.0)
    prev_eq = daily_df["equity"].shift(1).fillna(config.initial_capital)
    daily_df["daily_turnover"] = daily_df["traded_notional"] / prev_eq.replace(0.0, np.nan)
    daily_df["daily_turnover"] = daily_df["daily_turnover"].fillna(0.0)

    trades_df = pd.DataFrame(completed_trades)
    return daily_df, trades_df


def compute_buy_and_hold_series(
    bars_df: pd.DataFrame,
    config: BacktestConfig,
) -> pd.DataFrame:
    """
    Tính đường cong vốn Buy-and-Hold tài sản cơ sở (AAPL) trên cùng giai đoạn
    và cùng mức vốn ban đầu + chi phí mua một chiều tại Open phiên đầu tiên.
    """
    bars = bars_df.sort_index().copy()
    entry_open = float(bars["Open"].iloc[0])
    one_way_cost = config.one_way_cost_rate

    investable_capital = config.initial_capital / (1.0 + one_way_cost)
    shares = investable_capital / entry_open

    bh_equity = shares * bars["Close"].astype(float)
    bh_df = pd.DataFrame({"bh_equity": bh_equity}, index=bars.index)
    bh_df["bh_ret"] = bh_df["bh_equity"].pct_change()
    bh_df.iloc[0, bh_df.columns.get_loc("bh_ret")] = (bh_equity.iloc[0] / config.initial_capital) - 1.0
    return bh_df


def evaluate_backtest_performance(
    daily_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    bh_df: pd.DataFrame,
    config: BacktestConfig,
    trial_sr_variance: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Tổng hợp toàn bộ các thước đo hiệu năng chuẩn & đối chiếu Buy-and-Hold:
    - Total Return, CAGR, Annualized Volatility
    - Daily Sharpe, Annualized Sharpe, Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR)
    - Max Drawdown, 95th-percentile Drawdown, 95th-percentile Time under Water (TuW)
    - Turnover (Daily Avg, Annualized, Total) & Return on Execution Costs
    - Trade Hit Rate, Profit Factor, Payoff Ratio, Barrier Breakdown (PT / SL / Vertical)
    - HHI concentration: h+ (positive returns), h- (negative returns), h[t] (bet timing)
    - Benchmark Comparison vs. Buy-and-Hold AAPL (Alpha, Beta, Information Ratio, Excess Return)
    """
    ann = float(config.annualization_factor)
    strat_ret = daily_df["strategy_ret"].astype(float)
    bh_ret = bh_df["bh_ret"].astype(float)
    n_days = len(daily_df)
    years = max(n_days / ann, 1e-6)

    init_cap = float(config.initial_capital)
    final_eq = float(daily_df["equity"].iloc[-1])
    total_return = (final_eq / init_cap) - 1.0
    cagr = (final_eq / init_cap) ** (1.0 / years) - 1.0

    daily_mean = float(strat_ret.mean())
    daily_std = float(strat_ret.std(ddof=1)) if n_days > 1 else 0.0
    ann_vol = daily_std * np.sqrt(ann)
    daily_sr = (daily_mean / daily_std) if daily_std > 1e-12 else 0.0
    ann_sr = daily_sr * np.sqrt(ann)

    psr = compute_probabilistic_sharpe_ratio(strat_ret, benchmark_sr=config.benchmark_sr)
    dsr, sr_star_daily = compute_deflated_sharpe_ratio(
        strat_ret,
        n_trials=config.n_trials,
        trial_sr_variance=trial_sr_variance,
    )

    dd_series, tuw_series = compute_drawdown_and_tuw(daily_df["equity"])
    max_dd = float(dd_series.max()) if not dd_series.empty else 0.0
    dd_95 = float(np.percentile(dd_series, 95)) if not dd_series.empty else 0.0
    tuw_95_years = float(np.percentile(tuw_series, 95)) if not tuw_series.empty else 0.0
    calmar = (cagr / max_dd) if max_dd > 1e-12 else float("nan")

    avg_daily_turnover = float(daily_df["daily_turnover"].mean())
    ann_turnover = avg_daily_turnover * ann
    total_turnover = float(daily_df["daily_turnover"].sum())

    # Thống kê cấp độ giao dịch (Trade-level) & HHI 
    n_trades = int(len(trades_df))
    if n_trades > 0:
        t_rets = trades_df["net_ret"].astype(float)
        wins = t_rets[t_rets > 0.0]
        losses = t_rets[t_rets <= 0.0]
        hit_rate = float((t_rets > 0.0).mean())
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        payoff_ratio = abs(avg_win / avg_loss) if abs(avg_loss) > 1e-12 else float("nan")
        gross_profit_sum = float(trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"].sum())
        gross_loss_sum = abs(float(trades_df.loc[trades_df["net_pnl"] <= 0, "net_pnl"].sum()))
        profit_factor = (gross_profit_sum / gross_loss_sum) if gross_loss_sum > 1e-12 else float("nan")
        total_costs = float(trades_df["total_cost"].sum())
        net_dollar_pnl = final_eq - init_cap
        return_on_exec_costs = (net_dollar_pnl / total_costs) if total_costs > 1e-12 else float("nan")
        avg_holding_bars = float(trades_df["holding_bars"].mean())

        hhi_pos_trades = compute_hhi(t_rets[t_rets > 0.0])
        hhi_neg_trades = compute_hhi(t_rets[t_rets < 0.0].abs())
        monthly_counts = trades_df.set_index("entry_time")["trade_id"].resample("ME").count()
        hhi_bet_timing = compute_hhi(monthly_counts)
        exit_breakdown = trades_df["exit_reason"].value_counts(normalize=True).round(4).to_dict()
    else:
        hit_rate = 0.0
        avg_win = 0.0
        avg_loss = 0.0
        payoff_ratio = float("nan")
        profit_factor = float("nan")
        total_costs = 0.0
        net_dollar_pnl = 0.0
        return_on_exec_costs = float("nan")
        avg_holding_bars = 0.0
        hhi_pos_trades = float("nan")
        hhi_neg_trades = float("nan")
        hhi_bet_timing = float("nan")
        exit_breakdown = {}

    # HHI trên chuỗi lợi suất ngày 
    hhi_pos_daily = compute_hhi(strat_ret[strat_ret > 0.0])
    hhi_neg_daily = compute_hhi(strat_ret[strat_ret < 0.0].abs())

    # Thống kê Benchmark Buy-and-Hold AAPL
    bh_final_eq = float(bh_df["bh_equity"].iloc[-1])
    bh_total_return = (bh_final_eq / init_cap) - 1.0
    bh_cagr = (bh_final_eq / init_cap) ** (1.0 / years) - 1.0
    bh_daily_std = float(bh_ret.std(ddof=1)) if n_days > 1 else 0.0
    bh_ann_vol = bh_daily_std * np.sqrt(ann)
    bh_daily_sr = (float(bh_ret.mean()) / bh_daily_std) if bh_daily_std > 1e-12 else 0.0
    bh_ann_sr = bh_daily_sr * np.sqrt(ann)
    bh_psr = compute_probabilistic_sharpe_ratio(bh_ret, benchmark_sr=config.benchmark_sr)
    bh_dd_series, _ = compute_drawdown_and_tuw(bh_df["bh_equity"])
    bh_max_dd = float(bh_dd_series.max()) if not bh_dd_series.empty else 0.0

    # Phân tích tương đối so với Buy-and-Hold (Active Return, Beta, Annualized Alpha, Information Ratio)
    active_ret = strat_ret - bh_ret
    tracking_error = float(active_ret.std(ddof=1)) * np.sqrt(ann) if n_days > 1 else 0.0
    info_ratio = (float(active_ret.mean()) * ann / tracking_error) if tracking_error > 1e-12 else 0.0
    bh_var = float(np.var(bh_ret, ddof=1)) if n_days > 1 else 0.0
    beta = float(np.cov(strat_ret, bh_ret, ddof=1)[0, 1] / bh_var) if bh_var > 1e-12 else 0.0
    ann_alpha = (float(strat_ret.mean()) - beta * float(bh_ret.mean())) * ann

    def _clean(val: float) -> Optional[float]:
        return None if (val is None or not np.isfinite(val)) else round(float(val), 6)

    return {
        "period": {
            "start": str(daily_df.index[0]),
            "end": str(daily_df.index[-1]),
            "trading_days": n_days,
            "years": round(years, 3),
        },
        "strategy_performance": {
            "initial_capital": round(init_cap, 2),
            "final_equity": round(final_eq, 2),
            "net_dollar_pnl": round(net_dollar_pnl, 2),
            "total_return": _clean(total_return),
            "cagr": _clean(cagr),
            "annualized_volatility": _clean(ann_vol),
            "daily_sharpe": _clean(daily_sr),
            "annualized_sharpe": _clean(ann_sr),
            "psr": _clean(psr),
            "dsr": _clean(dsr),
            "dsr_n_trials_counted": int(config.n_trials),
            "dsr_sr_star_annualized": _clean(sr_star_daily * np.sqrt(ann)),
            "max_drawdown": _clean(max_dd),
            "dd_95_percentile": _clean(dd_95),
            "tuw_95_percentile_years": _clean(tuw_95_years),
            "calmar_ratio": _clean(calmar),
            "avg_gross_exposure": _clean(float(daily_df["gross_exposure"].mean())),
            "max_gross_exposure": _clean(float(daily_df["gross_exposure"].max())),
            "avg_concurrent_positions": _clean(float(daily_df["active_positions"].mean())),
        },
        "turnover_and_costs": {
            "one_way_cost_bps": round(config.commission_bps + config.slippage_bps, 2),
            "total_transaction_costs": round(total_costs, 2),
            "avg_daily_turnover": _clean(avg_daily_turnover),
            "annualized_turnover": _clean(ann_turnover),
            "total_turnover": _clean(total_turnover),
            "return_on_execution_costs": _clean(return_on_exec_costs),
        },
        "trade_and_hhi_statistics": {
            "n_trades": n_trades,
            "hit_rate": _clean(hit_rate),
            "avg_win_ret": _clean(avg_win),
            "avg_loss_ret": _clean(avg_loss),
            "payoff_ratio": _clean(payoff_ratio),
            "profit_factor": _clean(profit_factor),
            "avg_holding_bars": _clean(avg_holding_bars),
            "hhi_positive_trade_returns": _clean(hhi_pos_trades),
            "hhi_negative_trade_returns": _clean(hhi_neg_trades),
            "hhi_monthly_bet_timing": _clean(hhi_bet_timing),
            "hhi_positive_daily_returns": _clean(hhi_pos_daily),
            "hhi_negative_daily_returns": _clean(hhi_neg_daily),
            "exit_reason_breakdown": exit_breakdown,
        },
        "buy_and_hold_benchmark": {
            "final_equity": round(bh_final_eq, 2),
            "total_return": _clean(bh_total_return),
            "cagr": _clean(bh_cagr),
            "annualized_volatility": _clean(bh_ann_vol),
            "annualized_sharpe": _clean(bh_ann_sr),
            "psr": _clean(bh_psr),
            "max_drawdown": _clean(bh_max_dd),
        },
        "relative_vs_buy_and_hold": {
            "excess_total_return": _clean(total_return - bh_total_return),
            "excess_cagr": _clean(cagr - bh_cagr),
            "sharpe_diff": _clean(ann_sr - bh_ann_sr),
            "max_dd_reduction": _clean(bh_max_dd - max_dd),
            "beta_to_aapl": _clean(beta),
            "annualized_alpha": _clean(ann_alpha),
            "information_ratio": _clean(info_ratio),
        },
    }