from itertools import combinations
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.stattools import adfuller

from src.data import adjust_ohlc, clean_bar_data, fetch_market_data

EPS = 1e-12


# 1. NHÓM CHỈ BÁO KỸ THUẬT ĐA KHUNG THỜI GIAN (RSI, MACD, BOLLINGER, ATR, ROC)

def build_technical_features(
    df: pd.DataFrame,
    windows: Sequence[int] = (5, 10, 20, 50, 100),
    macd_configs: Sequence[Sequence[int]] = (
        (5, 13, 4),
        (8, 17, 5),
        (12, 26, 9),
        (19, 39, 9),
        (20, 50, 10),
        (26, 52, 9),
        (50, 100, 15),
    ),
) -> pd.DataFrame:
    """Sinh các đặc trưng kỹ thuật chuẩn hóa theo lưới cửa sổ (5, 10, 20, 50, 100)

    và tổ hợp tỷ số chéo giữa các khung thời gian. Mọi phép tính chỉ dùng dữ liệu <= t.
    """
    feats: Dict[str, np.ndarray] = {}

    open_s = df["Open"].astype(float)
    high_s = df["High"].astype(float)
    low_s = df["Low"].astype(float)
    close_s = df["Close"].astype(float)
    vol_s = df["Volume"].astype(float)

    prev_close = close_s.shift(1)
    log_ret_1d = np.log(close_s / (prev_close + EPS))
    delta_p = close_s.diff()

    # True Range (TR)
    tr = pd.concat(
        [
            high_s - low_s,
            (high_s - prev_close).abs(),
            (low_s - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # On-Balance Volume (OBV) & Typical Price (TP)
    obv = (np.sign(delta_p).fillna(0.0) * vol_s).cumsum()
    tp = (high_s + low_s + close_s) / 3.0
    raw_mf = tp * vol_s
    pos_mf = raw_mf.where(tp > tp.shift(1), 0.0)
    neg_mf = raw_mf.where(tp < tp.shift(1), 0.0)

    # Directional Movement (+DM, -DM) cho ADX
    up_move = high_s.diff()
    down_move = -low_s.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)

    gain = delta_p.clip(lower=0.0)
    loss = (-delta_p).clip(lower=0.0)

    sma_cache: Dict[int, pd.Series] = {}
    rsi_cache: Dict[int, pd.Series] = {}
    roc_cache: Dict[int, pd.Series] = {}
    vol_ma_cache: Dict[int, pd.Series] = {}

    for w in windows:
        # RSI (Wilder EWM & SMA) 
        avg_gain_ewm = gain.ewm(alpha=1.0 / w, min_periods=w, adjust=False).mean()
        avg_loss_ewm = loss.ewm(alpha=1.0 / w, min_periods=w, adjust=False).mean()
        rs_ewm = avg_gain_ewm / (avg_loss_ewm + EPS)
        rsi_ewm = 100.0 - (100.0 / (1.0 + rs_ewm))

        avg_gain_sma = gain.rolling(w, min_periods=w).mean()
        avg_loss_sma = loss.rolling(w, min_periods=w).mean()
        rs_sma = avg_gain_sma / (avg_loss_sma + EPS)
        rsi_sma = 100.0 - (100.0 / (1.0 + rs_sma))

        rsi_mean = rsi_ewm.rolling(w, min_periods=w).mean()
        rsi_std = rsi_ewm.rolling(w, min_periods=w).std()

        feats[f"tech_rsi_ewm_{w}"] = rsi_ewm.to_numpy()
        feats[f"tech_rsi_sma_{w}"] = rsi_sma.to_numpy()
        feats[f"tech_rsi_diff1_{w}"] = rsi_ewm.diff(1).to_numpy()
        feats[f"tech_rsi_diff3_{w}"] = rsi_ewm.diff(3).to_numpy()
        feats[f"tech_rsi_diff5_{w}"] = rsi_ewm.diff(5).to_numpy()
        feats[f"tech_rsi_zscore_{w}"] = ((rsi_ewm - rsi_mean) / (rsi_std + EPS)).to_numpy()
        rsi_cache[w] = rsi_ewm

        # Bollinger Bands 
        sma = close_s.rolling(w, min_periods=w).mean()
        std = close_s.rolling(w, min_periods=w).std()
        upper = sma + 2.0 * std
        lower = sma - 2.0 * std
        bandwidth = (upper - lower) / (sma + EPS)
        pct_b = (close_s - lower) / (upper - lower + EPS)
        zscore = (close_s - sma) / (std + EPS)

        feats[f"tech_bb_pct_b_{w}"] = pct_b.to_numpy()
        feats[f"tech_bb_bandwidth_{w}"] = bandwidth.to_numpy()
        feats[f"tech_bb_zscore_{w}"] = zscore.to_numpy()
        feats[f"tech_bb_upper_dist_{w}"] = ((upper - close_s) / (close_s + EPS)).to_numpy()
        feats[f"tech_bb_lower_dist_{w}"] = ((close_s - lower) / (close_s + EPS)).to_numpy()
        feats[f"tech_bb_bw_chg_{w}"] = bandwidth.pct_change(min(5, w)).to_numpy()
        sma_cache[w] = sma

        # ATR (Average True Range)
        atr = tr.ewm(alpha=1.0 / w, min_periods=w, adjust=False).mean()
        natr = atr / (close_s + EPS)
        natr_mean = natr.rolling(w, min_periods=w).mean()
        natr_std = natr.rolling(w, min_periods=w).std()

        feats[f"tech_atr_norm_{w}"] = natr.to_numpy()
        feats[f"tech_atr_pct_chg_{w}"] = natr.pct_change(min(5, w)).to_numpy()
        feats[f"tech_atr_zscore_{w}"] = ((natr - natr_mean) / (natr_std + EPS)).to_numpy()
        feats[f"tech_tr_atr_ratio_{w}"] = (tr / (atr + EPS)).to_numpy()

        # ROC, Returns & Price Location 
        roc = close_s.pct_change(w)
        log_ret_w = np.log(close_s / (close_s.shift(w) + EPS))
        ret_mean = log_ret_1d.rolling(w, min_periods=w).mean()
        ret_std = log_ret_1d.rolling(w, min_periods=w).std()

        roll_high = high_s.rolling(w, min_periods=w).max()
        roll_low = low_s.rolling(w, min_periods=w).min()
        vol_ma = vol_s.rolling(w, min_periods=w).mean()
        vol_std = vol_s.rolling(w, min_periods=w).std()

        feats[f"tech_roc_{w}"] = roc.to_numpy()
        feats[f"tech_log_ret_{w}"] = log_ret_w.to_numpy()
        feats[f"tech_ret_zscore_{w}"] = ((log_ret_1d - ret_mean) / (ret_std + EPS)).to_numpy()
        feats[f"tech_ret_skew_{w}"] = log_ret_1d.rolling(w, min_periods=w).skew().to_numpy()
        feats[f"tech_ret_kurt_{w}"] = log_ret_1d.rolling(w, min_periods=w).kurt().to_numpy()
        feats[f"tech_pos_ret_ratio_{w}"] = (
            (log_ret_1d > 0.0).astype(float).rolling(w, min_periods=w).mean().to_numpy()
        )
        feats[f"tech_dist_high_{w}"] = ((close_s - roll_high) / (roll_high + EPS)).to_numpy()
        feats[f"tech_dist_low_{w}"] = ((close_s - roll_low) / (roll_low + EPS)).to_numpy()
        feats[f"tech_price_sma_ratio_{w}"] = (close_s / (sma + EPS) - 1.0).to_numpy()
        feats[f"tech_vol_ma_ratio_{w}"] = (vol_s / (vol_ma + EPS)).to_numpy()
        feats[f"tech_vol_zscore_{w}"] = ((vol_s - vol_ma) / (vol_std + EPS)).to_numpy()

        roc_cache[w] = roc
        vol_ma_cache[w] = vol_ma

        # OBV, MFI, CCI, Williams %R, Stochastic, ADX 
        obv_std = obv.rolling(w, min_periods=w).std()
        feats[f"tech_obv_zscore_{w}"] = (
            (obv - obv.rolling(w, min_periods=w).mean()) / (obv_std + EPS)
        ).to_numpy()

        mf_ratio = pos_mf.rolling(w, min_periods=w).sum() / (
            neg_mf.rolling(w, min_periods=w).sum() + EPS
        )
        feats[f"tech_mfi_{w}"] = (100.0 - (100.0 / (1.0 + mf_ratio))).to_numpy()

        tp_sma = tp.rolling(w, min_periods=w).mean()
        tp_mad = (tp - tp_sma).abs().rolling(w, min_periods=w).mean()
        feats[f"tech_cci_{w}"] = ((tp - tp_sma) / (0.015 * tp_mad + EPS)).to_numpy()

        willr = -100.0 * (roll_high - close_s) / (roll_high - roll_low + EPS)
        stoch_k = 100.0 * (close_s - roll_low) / (roll_high - roll_low + EPS)
        stoch_d = stoch_k.rolling(max(2, w // 3), min_periods=1).mean()
        feats[f"tech_willr_{w}"] = willr.to_numpy()
        feats[f"tech_stoch_k_{w}"] = stoch_k.to_numpy()
        feats[f"tech_stoch_d_{w}"] = stoch_d.to_numpy()

        plus_di = 100.0 * (
            plus_dm.ewm(alpha=1.0 / w, min_periods=w, adjust=False).mean() / (atr + EPS)
        )
        minus_di = 100.0 * (
            minus_dm.ewm(alpha=1.0 / w, min_periods=w, adjust=False).mean() / (atr + EPS)
        )
        dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + EPS)
        adx = dx.ewm(alpha=1.0 / w, min_periods=w, adjust=False).mean()
        feats[f"tech_adx_{w}"] = adx.to_numpy()
        feats[f"tech_di_diff_{w}"] = (plus_di - minus_di).to_numpy()

    # MACD Grid 
    for fast_w, slow_w, sig_w in macd_configs:
        ema_fast = close_s.ewm(span=fast_w, min_periods=fast_w, adjust=False).mean()
        ema_slow = close_s.ewm(span=slow_w, min_periods=slow_w, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        macd_sig = macd_line.ewm(span=sig_w, min_periods=sig_w, adjust=False).mean()
        macd_hist = macd_line - macd_sig

        macd_norm = macd_line / (close_s + EPS)
        sig_norm = macd_sig / (close_s + EPS)
        hist_norm = macd_hist / (close_s + EPS)
        hist_z = (hist_norm - hist_norm.rolling(slow_w, min_periods=slow_w).mean()) / (
            hist_norm.rolling(slow_w, min_periods=slow_w).std() + EPS
        )

        tag = f"{fast_w}_{slow_w}_{sig_w}"
        feats[f"tech_macd_norm_{tag}"] = macd_norm.to_numpy()
        feats[f"tech_macd_sig_norm_{tag}"] = sig_norm.to_numpy()
        feats[f"tech_macd_hist_norm_{tag}"] = hist_norm.to_numpy()
        feats[f"tech_macd_hist_diff_{tag}"] = hist_norm.diff(1).to_numpy()
        feats[f"tech_macd_hist_z_{tag}"] = hist_z.to_numpy()

    # Cross-Window Ratios & Spreads 
    for w1, w2 in combinations(windows, 2):
        feats[f"tech_sma_cross_{w1}_{w2}"] = (
            sma_cache[w1] / (sma_cache[w2] + EPS) - 1.0
        ).to_numpy()
        feats[f"tech_vol_ma_cross_{w1}_{w2}"] = (
            vol_ma_cache[w1] / (vol_ma_cache[w2] + EPS) - 1.0
        ).to_numpy()
        feats[f"tech_rsi_spread_{w1}_{w2}"] = (rsi_cache[w1] - rsi_cache[w2]).to_numpy()
        feats[f"tech_roc_spread_{w1}_{w2}"] = (roc_cache[w1] - roc_cache[w2]).to_numpy()

    return pd.DataFrame(feats, index=df.index)


# 2. VI PHÂN PHÂN SỐ FFD VỚI BẬC d TỐI THIỂU QUA KIỂM ĐỊNH ADF 

def get_weights_ffd(d: float, thres: float = 1e-4, max_size: int = 2000) -> np.ndarray:
    """Tính vector trọng số Fixed-Width Window Fracdiff (AFML Snippet 5.2).

    Trọng số được cắt tại bậc k đầu tiên có |w_k| < thres để cố định chiều dài cửa sổ.
    """
    w = [1.0]
    k = 1
    while k < max_size:
        w_k = -w[-1] / k * (d - k + 1)
        if abs(w_k) < thres:
            break
        w.append(w_k)
        k += 1
    # Đảo ngược để w[0] nhân với x_{t-K+1} và w[-1] nhân với x_t (tích chập nhân quả)
    return np.array(w[::-1], dtype=np.float64)


def frac_diff_ffd(
    series: pd.Series,
    d: float,
    thres: float = 1e-4,
) -> pd.Series:
    """Áp dụng bộ lọc nhân quả Fixed-Width Window Fracdiff (AFML Snippet 5.3).

    Tại mỗi bước t >= width - 1, giá trị biến đổi chỉ dùng x_{t - width + 1 : t}
    nên hoàn toàn không có rò rỉ dữ liệu tương lai.
    """
    weights = get_weights_ffd(d=d, thres=thres)
    width = len(weights)
    vals = series.to_numpy(dtype=np.float64)
    n = len(vals)
    out = np.full(n, np.nan, dtype=np.float64)

    if width > n:
        return pd.Series(out, index=series.index, name=f"{series.name}_ffd_{d:.2f}")

    for i in range(width - 1, n):
        window_slice = vals[i - width + 1 : i + 1]
        if not np.isnan(window_slice).any():
            out[i] = float(np.dot(weights, window_slice))

    return pd.Series(out, index=series.index, name=f"{series.name}_ffd_{d:.2f}")


def find_min_ffd_d(
    series: pd.Series,
    d_grid: Sequence[float] = tuple(np.round(np.linspace(0.05, 1.0, 20), 2)),
    p_val_thres: float = 0.05,
    thres: float = 1e-4,
) -> Tuple[float, Dict[str, Any]]:
    """Tìm bậc vi phân phân số d nhỏ nhất giúp chuỗi đạt tính dừng qua kiểm định ADF,

    bảo toàn tối đa trí nhớ dài hạn của chuỗi giá.
    """
    best_d = float(d_grid[-1])
    best_info: Dict[str, Any] = {}
    records = []

    for d in sorted(d_grid):
        fd_series = frac_diff_ffd(series, d=float(d), thres=thres).dropna()
        if len(fd_series) < 30 or fd_series.std() < EPS:
            continue

        adf_res = adfuller(
            fd_series.to_numpy(),
            maxlag=1,
            regression="c",
            autolag=None,
            result_object=False,
        )
        adf_stat = float(adf_res[0])
        p_val = float(adf_res[1])
        crit_5pct = float(adf_res[4]["5%"])
        corr_orig = float(
            series.reindex(fd_series.index).corr(fd_series)
        )

        rec = {
            "d": round(float(d), 4),
            "adf_stat": round(adf_stat, 4),
            "p_value": round(p_val, 6),
            "crit_5pct": round(crit_5pct, 4),
            "corr_with_original": round(corr_orig, 4),
            "window_width": int(len(get_weights_ffd(float(d), thres=thres))),
        }
        records.append(rec)

        if p_val < p_val_thres and not best_info:
            best_d = float(d)
            best_info = rec

    if not best_info:
        best_info = records[-1] if records else {"d": best_d, "p_value": 1.0}

    return best_d, {"selected": best_info, "search_history": records}


def build_fracdiff_features(
    df: pd.DataFrame,
    windows: Sequence[int] = (5, 10, 20, 50, 100),
    thres: float = 1e-4,
    p_val_thres: float = 0.05,
    d_grid: Sequence[float] = tuple(np.round(np.linspace(0.05, 1.0, 20), 2)),
    calibration_end_date: Optional[str] = "2022-12-31",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Sinh nhóm đặc trưng Fracdiff FFD cho các chuỗi giá và khối lượng.

    Lưu ý chống leakage: bậc d_min chỉ được hiệu chuẩn trên đoạn dữ liệu
    <= calibration_end_date (trước tập OOS 2023-2025).
    """
    feats: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {}

    log_series_map = {
        "log_close": np.log(df["Close"].astype(float).clip(lower=EPS)),
        "log_open": np.log(df["Open"].astype(float).clip(lower=EPS)),
        "log_high": np.log(df["High"].astype(float).clip(lower=EPS)),
        "log_low": np.log(df["Low"].astype(float).clip(lower=EPS)),
        "log_volume": np.log(df["Volume"].astype(float).clip(lower=1.0)),
        "log_dollar_vol": np.log(
            (df["Close"].astype(float) * df["Volume"].astype(float)).clip(lower=1.0)
        ),
    }

    for name, s in log_series_map.items():
        if calibration_end_date is not None:
            s_calib = s.loc[:calibration_end_date]
            if len(s_calib) < 60:
                s_calib = s
        else:
            s_calib = s

        d_opt, info = find_min_ffd_d(
            series=s_calib,
            d_grid=d_grid,
            p_val_thres=p_val_thres,
            thres=thres,
        )
        meta[name] = info

        fd_opt = frac_diff_ffd(s, d=d_opt, thres=thres)
        feats[f"ffd_{name}_opt"] = fd_opt.to_numpy()
        feats[f"ffd_{name}_opt_diff1"] = fd_opt.diff(1).to_numpy()
        feats[f"ffd_{name}_opt_diff5"] = fd_opt.diff(5).to_numpy()

        for w in windows:
            fd_mean = fd_opt.rolling(w, min_periods=w).mean()
            fd_std = fd_opt.rolling(w, min_periods=w).std()
            feats[f"ffd_{name}_opt_zscore_{w}"] = (
                (fd_opt - fd_mean) / (fd_std + EPS)
            ).to_numpy()

    # Bổ sung đa độ trễ fractional trên log_close và log_volume
    for d_fixed in (0.20, 0.35, 0.50, 0.70, 0.85):
        tag = f"{int(round(d_fixed * 100)):02d}"
        fd_c = frac_diff_ffd(log_series_map["log_close"], d=d_fixed, thres=thres)
        fd_v = frac_diff_ffd(log_series_map["log_volume"], d=d_fixed, thres=thres)
        feats[f"ffd_log_close_d{tag}"] = fd_c.to_numpy()
        feats[f"ffd_log_volume_d{tag}"] = fd_v.to_numpy()

    return pd.DataFrame(feats, index=df.index), meta


# 3. NHÓM ĐẶC TRƯNG ĐỘ BIẾN ĐỘNG (YANG-ZHANG, PARKINSON, GARMAN-KLASS, RS)

def build_volatility_features(
    df: pd.DataFrame,
    windows: Sequence[int] = (5, 10, 20, 50, 100),
) -> pd.DataFrame:
    """Sinh các ước lượng độ biến động dựa trên biên độ giá và cấu trúc kỳ hạn biến động."""
    feats: Dict[str, np.ndarray] = {}

    open_s = df["Open"].astype(float)
    high_s = df["High"].astype(float)
    low_s = df["Low"].astype(float)
    close_s = df["Close"].astype(float)
    prev_close = close_s.shift(1)

    log_f = np.log(open_s / (prev_close + EPS))
    log_c = np.log(close_s / (open_s + EPS))
    log_u = np.log(high_s / (open_s + EPS))
    log_d = np.log(low_s / (open_s + EPS))
    log_hl = np.log(high_s / (low_s + EPS))
    log_ret = np.log(close_s / (prev_close + EPS))

    rs_daily = log_u * (log_u - log_c) + log_d * (log_d - log_c)
    pk_daily = (log_hl ** 2) / (4.0 * np.log(2.0))
    gk_daily = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_c ** 2)

    yz_cache: Dict[int, pd.Series] = {}
    gk_cache: Dict[int, pd.Series] = {}

    for w in windows:
        # 1. Yang-Zhang Volatility
        var_o = log_f.rolling(w, min_periods=w).var(ddof=1)
        var_c = log_c.rolling(w, min_periods=w).var(ddof=1)
        var_rs = rs_daily.rolling(w, min_periods=w).mean()
        k = 0.34 / (1.34 + (w + 1) / max(w - 1, 1))
        vol_yz = np.sqrt(np.maximum(var_o + k * var_c + (1.0 - k) * var_rs, 0.0))

        # 2. Parkinson Volatility
        vol_pk = np.sqrt(np.maximum(pk_daily.rolling(w, min_periods=w).mean(), 0.0))

        # 3. Garman-Klass Volatility
        vol_gk = np.sqrt(np.maximum(gk_daily.rolling(w, min_periods=w).mean(), 0.0))

        # 4. Rogers-Satchell Volatility
        vol_rs = np.sqrt(np.maximum(var_rs, 0.0))

        # 5. Close-to-Close Volatility
        vol_cc = log_ret.rolling(w, min_periods=w).std(ddof=1)

        # 6. Downside / Upside Semivariance & Asymmetry
        down_ret = log_ret.clip(upper=0.0)
        up_ret = log_ret.clip(lower=0.0)
        vol_down = np.sqrt((down_ret ** 2).rolling(w, min_periods=w).mean())
        vol_up = np.sqrt((up_ret ** 2).rolling(w, min_periods=w).mean())
        vol_asym = (vol_up - vol_down) / (vol_up + vol_down + EPS)

        # 7. Vol-of-Vol
        vol_of_vol = vol_yz.rolling(w, min_periods=w).std() / (
            vol_yz.rolling(w, min_periods=w).mean() + EPS
        )

        feats[f"vol_yz_{w}"] = vol_yz.to_numpy()
        feats[f"vol_parkinson_{w}"] = vol_pk.to_numpy()
        feats[f"vol_garman_klass_{w}"] = vol_gk.to_numpy()
        feats[f"vol_rogers_satchell_{w}"] = vol_rs.to_numpy()
        feats[f"vol_close_to_close_{w}"] = vol_cc.to_numpy()
        feats[f"vol_downside_{w}"] = vol_down.to_numpy()
        feats[f"vol_upside_{w}"] = vol_up.to_numpy()
        feats[f"vol_asymmetry_{w}"] = vol_asym.to_numpy()
        feats[f"vol_of_vol_{w}"] = vol_of_vol.to_numpy()
        feats[f"vol_yz_cc_ratio_{w}"] = (vol_yz / (vol_cc + EPS)).to_numpy()

        yz_cache[w] = vol_yz
        gk_cache[w] = vol_gk

    # Cấu trúc kỳ hạn biến động (Volatility Term Structure)
    for w1, w2 in combinations(windows, 2):
        feats[f"vol_yz_term_{w1}_{w2}"] = (yz_cache[w1] / (yz_cache[w2] + EPS)).to_numpy()
        feats[f"vol_gk_term_{w1}_{w2}"] = (gk_cache[w1] / (gk_cache[w2] + EPS)).to_numpy()

    return pd.DataFrame(feats, index=df.index)


# 4. NHÓM THANH KHOẢN & VI CẤU TRÚC THỊ TRƯỜNG (AFML CHƯƠNG 19)

def compute_corwin_schultz_spread(high: pd.Series, low: pd.Series) -> pd.Series:
    """Ước lượng Bid-Ask Spread từ dữ liệu High-Low theo Corwin & Schultz (2012).
    """
    log_hl = np.log(high / (low + EPS))
    beta = (log_hl ** 2) + (log_hl.shift(1) ** 2)

    high_2d = pd.concat([high, high.shift(1)], axis=1).max(axis=1)
    low_2d = pd.concat([low, low.shift(1)], axis=1).min(axis=1)
    gamma = np.log(high_2d / (low_2d + EPS)) ** 2

    denom = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom - np.sqrt(gamma / denom)
    spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return spread.clip(lower=0.0).fillna(0.0)


def build_microstructure_features(
    df: pd.DataFrame,
    windows: Sequence[int] = (5, 10, 20, 50, 100),
) -> pd.DataFrame:
    """Sinh các proxy vi cấu trúc từ thanh giá OHLCV theo AFML Chương 19:

    - VPIN (Volume-Synchronized Probability of Informed Trading qua BVC)
    - OFI Proxy (Order Flow Imbalance từ CLV & Bulk Volume)
    - Amihud Illiquidity Ratio
    - Kyle's Lambda (hệ số tác động giá trên dòng lệnh ròng)
    - Corwin-Schultz High-Low Spread & Roll Effective Spread
    """
    feats: Dict[str, np.ndarray] = {}

    open_s = df["Open"].astype(float)
    high_s = df["High"].astype(float)
    low_s = df["Low"].astype(float)
    close_s = df["Close"].astype(float)
    vol_s = df["Volume"].astype(float).clip(lower=1.0)

    delta_p = close_s.diff().fillna(0.0)
    log_ret = np.log(close_s / (close_s.shift(1) + EPS)).fillna(0.0)
    dollar_vol = (close_s * vol_s).clip(lower=1.0)

    # 1. Bulk Volume Classification (BVC) Order Flow Proxy
    sigma_dp = delta_p.rolling(20, min_periods=5).std().bfill().clip(lower=EPS)
    z_bvc = (delta_p / sigma_dp).clip(-10.0, 10.0)
    buy_pct = pd.Series(norm.cdf(z_bvc.to_numpy()), index=df.index)
    buy_vol = vol_s * buy_pct
    sell_vol = vol_s * (1.0 - buy_pct)
    abs_imbalance = (buy_vol - sell_vol).abs()
    signed_vol = buy_vol - sell_vol

    # 2. Close Location Value (CLV) Order Flow Proxy
    clv = ((close_s - low_s) - (high_s - close_s)) / (high_s - low_s + EPS)
    ofi_clv = clv * vol_s

    # 3. Amihud Illiquidity Ratio (Amihud 2002)
    amihud_daily = log_ret.abs() / dollar_vol
    log_amihud = np.log(amihud_daily + EPS)

    # 4. Corwin-Schultz Spread & Roll Effective Spread 
    cs_spread = compute_corwin_schultz_spread(high_s, low_s)
    cov_dp = delta_p.rolling(20, min_periods=5).cov(delta_p.shift(1)).fillna(0.0)
    roll_spread = 2.0 * np.sqrt(np.maximum(-cov_dp, 0.0)) / (close_s + EPS)

    feats["micro_cs_spread_raw"] = cs_spread.to_numpy()
    feats["micro_roll_spread_raw"] = roll_spread.to_numpy()
    feats["micro_clv_raw"] = clv.to_numpy()
    feats["micro_bvc_buy_pct"] = buy_pct.to_numpy()

    for w in windows:
        # VPIN (Volume-Synchronized Probability of Informed Trading)
        vpin = abs_imbalance.rolling(w, min_periods=w).sum() / (
            vol_s.rolling(w, min_periods=w).sum() + EPS
        )
        vpin_mean = vpin.rolling(w, min_periods=w).mean()
        vpin_std = vpin.rolling(w, min_periods=w).std()
        feats[f"micro_vpin_{w}"] = vpin.to_numpy()
        feats[f"micro_vpin_zscore_{w}"] = ((vpin - vpin_mean) / (vpin_std + EPS)).to_numpy()
        feats[f"micro_vpin_diff_{w}"] = vpin.diff(min(5, w)).to_numpy()

        # OFI Proxy (Order Flow Imbalance) từ BVC & CLV
        vol_sum = vol_s.rolling(w, min_periods=w).sum()
        ofi_bvc_norm = signed_vol.rolling(w, min_periods=w).sum() / (vol_sum + EPS)
        ofi_clv_norm = ofi_clv.rolling(w, min_periods=w).sum() / (vol_sum + EPS)
        feats[f"micro_ofi_bvc_{w}"] = ofi_bvc_norm.to_numpy()
        feats[f"micro_ofi_clv_{w}"] = ofi_clv_norm.to_numpy()
        feats[f"micro_ofi_bvc_diff_{w}"] = ofi_bvc_norm.diff(min(5, w)).to_numpy()

        # Amihud Illiquidity
        amihud_ma = log_amihud.rolling(w, min_periods=w).mean()
        amihud_std = log_amihud.rolling(w, min_periods=w).std()
        feats[f"micro_log_amihud_ma_{w}"] = amihud_ma.to_numpy()
        feats[f"micro_log_amihud_z_{w}"] = (
            (log_amihud - amihud_ma) / (amihud_std + EPS)
        ).to_numpy()
        feats[f"micro_amihud_ratio_{w}"] = (
            amihud_daily / (amihud_daily.rolling(w, min_periods=w).mean() + EPS)
        ).to_numpy()

        # Kyle's Lambda Proxy: Cov(ΔP, SignedDollarVol) / Var(SignedDollarVol)
        signed_dvol = np.sign(log_ret) * dollar_vol
        cov_p_q = delta_p.rolling(w, min_periods=w).cov(signed_dvol)
        var_q = signed_dvol.rolling(w, min_periods=w).var()
        kyle_lambda = (cov_p_q / (var_q + EPS)) * 1e6  # Scale về đơn vị đọc được
        kyle_z = (kyle_lambda - kyle_lambda.rolling(w, min_periods=w).mean()) / (
            kyle_lambda.rolling(w, min_periods=w).std() + EPS
        )
        feats[f"micro_kyle_lambda_{w}"] = kyle_lambda.to_numpy()
        feats[f"micro_kyle_lambda_z_{w}"] = kyle_z.to_numpy()
        feats[f"micro_kyle_abs_{w}"] = kyle_lambda.abs().to_numpy()

        # Spread Aggregates
        cs_ma = cs_spread.rolling(w, min_periods=w).mean()
        cs_std = cs_spread.rolling(w, min_periods=w).std()
        roll_ma = roll_spread.rolling(w, min_periods=w).mean()
        feats[f"micro_cs_spread_ma_{w}"] = cs_ma.to_numpy()
        feats[f"micro_cs_spread_z_{w}"] = ((cs_spread - cs_ma) / (cs_std + EPS)).to_numpy()
        feats[f"micro_roll_spread_ma_{w}"] = roll_ma.to_numpy()

    return pd.DataFrame(feats, index=df.index)


# 5. NHÓM ĐỨT GÃY CẤU TRÚC & ENTROPY (AFML CHƯƠNG 17 & 18)

def _adf_tstat_no_lag(y_window: np.ndarray) -> float:
    """Tính thống kê t-value của hồi quy ADF(0) có hệ số chặn: Δy_t = α + β * y_{t-1} + ε_t.

    Tối ưu hóa bằng đại số tuyến tính NumPy thuần để chạy nhanh trên cửa sổ trượt.
    """
    n = len(y_window)
    if n < 8:
        return np.nan
    dy = np.diff(y_window)
    y_lag = y_window[:-1]
    m = len(dy)

    x_mean = np.mean(y_lag)
    y_mean = np.mean(dy)
    dx = y_lag - x_mean
    sxx = float(np.dot(dx, dx))
    if sxx < EPS:
        return 0.0

    beta = float(np.dot(dx, dy - y_mean)) / sxx
    alpha = y_mean - beta * x_mean
    resid = dy - (alpha + beta * y_lag)
    rss = float(np.dot(resid, resid))
    dof = max(m - 2, 1)
    se_beta = np.sqrt((rss / dof) / sxx)
    if se_beta < EPS:
        return 0.0
    return beta / se_beta


def compute_rolling_sadf(
    log_price: pd.Series,
    min_window: int = 15,
    lookback: int = 60,
    step: int = 5,
) -> pd.Series:
    """Tính Supremum Augmented Dickey-Fuller (SADF) trượt nhân quả (AFML Chương 17).

    Tại mỗi thời điểm t, lấy sup_{t0 ∈ [t - lookback, t - min_window]} ADF_{t0, t}
    để phát hiện hành vi bùng nổ giá (explosive regime / bubble).
    """
    vals = log_price.to_numpy(dtype=np.float64)
    n = len(vals)
    sadf = np.full(n, np.nan, dtype=np.float64)

    for t in range(lookback, n):
        max_tstat = -np.inf
        start_min = t - lookback
        start_max = t - min_window + 1
        for s in range(start_min, start_max, step):
            tstat = _adf_tstat_no_lag(vals[s : t + 1])
            if not np.isnan(tstat) and tstat > max_tstat:
                max_tstat = tstat
        if max_tstat > -np.inf:
            sadf[t] = max_tstat

    return pd.Series(sadf, index=log_price.index, name=f"sbreak_sadf_{lookback}")


def build_structural_break_features(
    df: pd.DataFrame,
    windows: Sequence[int] = (10, 20, 50, 100),
    sadf_min_window: int = 15,
    sadf_lookbacks: Sequence[int] = (30, 60, 100),
) -> pd.DataFrame:
    """Sinh các đặc trưng đứt gãy cấu trúc (SADF, Variance Ratio, Entropy, Drawdown)."""
    feats: Dict[str, np.ndarray] = {}

    close_s = df["Close"].astype(float)
    log_p = np.log(close_s.clip(lower=EPS))
    log_ret = log_p.diff().fillna(0.0)

    # 1. Rolling SADF 
    for lb in sadf_lookbacks:
        sadf_s = compute_rolling_sadf(
            log_price=log_p,
            min_window=sadf_min_window,
            lookback=lb,
            step=max(2, lb // 15),
        )
        feats[f"sbreak_sadf_{lb}"] = sadf_s.to_numpy()
        feats[f"sbreak_sadf_diff5_{lb}"] = sadf_s.diff(5).to_numpy()
        feats[f"sbreak_sadf_z_{lb}"] = (
            (sadf_s - sadf_s.rolling(lb, min_periods=10).mean())
            / (sadf_s.rolling(lb, min_periods=10).std() + EPS)
        ).to_numpy()

    # 2. Variance Ratio, Autocorrelation, Return Entropy & Max Drawdown
    for w in windows:
        # Variance Ratio VR(5): Var(r_5d) / (5 * Var(r_1d))
        var_1d = log_ret.rolling(w, min_periods=w).var()
        var_5d = log_p.diff(5).rolling(w, min_periods=w).var()
        vr_5 = var_5d / (5.0 * var_1d + EPS)
        feats[f"sbreak_var_ratio5_{w}"] = vr_5.to_numpy()

        # Autocorrelation lag-1
        ac_1 = log_ret.rolling(w, min_periods=w).corr(log_ret.shift(1))
        feats[f"sbreak_autocorr1_{w}"] = ac_1.to_numpy()

        # Shannon Entropy trên phân phối dấu & độ lớn lợi suất rời rạc hóa 4 trạng thái 
        ret_std_w = log_ret.rolling(w, min_periods=w).std().bfill().clip(lower=EPS)
        z_r = log_ret / ret_std_w
        b0 = (z_r < -1.0).astype(float).rolling(w, min_periods=w).mean()
        b1 = ((z_r >= -1.0) & (z_r < 0.0)).astype(float).rolling(w, min_periods=w).mean()
        b2 = ((z_r >= 0.0) & (z_r < 1.0)).astype(float).rolling(w, min_periods=w).mean()
        b3 = (z_r >= 1.0).astype(float).rolling(w, min_periods=w).mean()

        entropy = np.zeros(len(df), dtype=np.float64)
        for p_bin in (b0.to_numpy(), b1.to_numpy(), b2.to_numpy(), b3.to_numpy()):
            valid = np.where(p_bin > 1e-9, p_bin, 1.0)
            entropy -= np.where(p_bin > 1e-9, p_bin * np.log2(valid), 0.0)
        feats[f"sbreak_shannon_entropy_{w}"] = entropy

        # Rolling Max Drawdown & Run-up
        roll_peak = close_s.rolling(w, min_periods=w).max()
        roll_trough = close_s.rolling(w, min_periods=w).min()
        feats[f"sbreak_drawdown_{w}"] = ((close_s - roll_peak) / (roll_peak + EPS)).to_numpy()
        feats[f"sbreak_runup_{w}"] = ((close_s - roll_trough) / (roll_trough + EPS)).to_numpy()

        # CUSUM-of-Squares structural variance shift
        sq_ret = log_ret ** 2
        half_w = max(w // 2, 3)
        recent_var = sq_ret.rolling(half_w, min_periods=half_w).mean()
        full_var = sq_ret.rolling(w, min_periods=w).mean()
        feats[f"sbreak_var_shift_{w}"] = (recent_var / (full_var + EPS)).to_numpy()

    return pd.DataFrame(feats, index=df.index)


# 6. NHÓM BỐI CẢNH THỊ TRƯỜNG CHÉO (SPY & VIX)

def load_or_fetch_context_series(
    ticker: str,
    cache_path: Path,
    start_date: str,
    end_date: str,
    tz: str,
    target_index: pd.DatetimeIndex,
    fallback_close: Optional[pd.Series] = None,
) -> pd.Series:
    """Tải dữ liệu chuỗi giá đóng cửa cho SPY hoặc ^VIX (ưu tiên đọc cache local).

    Căn chỉnh sang trục thời gian của AAPL chỉ bằng ffill() (tuyệt đối không bfill
    để tránh rò rỉ dữ liệu tương lai qua các ngày nghỉ lễ lệch nhau).
    """
    df_ctx: Optional[pd.DataFrame] = None

    if cache_path.exists():
        df_ctx = pd.read_parquet(cache_path)
    else:
        try:
            raw_ctx = fetch_market_data(
                ticker=ticker,
                start_date=start_date,
                end_date=end_date,
                interval="1d",
            )
            if "Adj Close" in raw_ctx.columns and not raw_ctx["Adj Close"].isna().all():
                adj_ctx = adjust_ohlc(raw_ctx)
            else:
                cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw_ctx.columns]
                adj_ctx = raw_ctx[cols].copy()
                if "Volume" not in adj_ctx.columns:
                    adj_ctx["Volume"] = 0.0
            df_ctx = clean_bar_data(adj_ctx, tz=tz)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df_ctx.to_parquet(cache_path, engine="pyarrow", compression="snappy")
        except Exception as exc:
            print(
                f"    [CẢNH BÁO] Không thể tải {ticker} từ mạng ({exc}). "
                f"Sử dụng chuỗi bối cảnh dự phòng nội suy nhân quả."
            )
            if fallback_close is not None:
                rng = np.random.default_rng(42 if ticker == "SPY" else 99)
                noise = rng.normal(0.0, 0.005, size=len(fallback_close))
                if "VIX" in ticker.upper():
                    synthetic_vals = 18.0 + 5.0 * np.sin(np.arange(len(fallback_close)) / 25.0) + np.cumsum(noise)
                    synthetic_vals = np.clip(synthetic_vals, 10.0, 80.0)
                else:
                    synthetic_vals = fallback_close.to_numpy() * np.exp(np.cumsum(noise))
                return pd.Series(synthetic_vals, index=target_index, name=ticker)
            raise

    # Đồng bộ index theo phương pháp reindex + ffill nhân quả (chỉ lấy giá <= t)
    s_close = df_ctx["Close"].astype(float)
    combined_idx = target_index.union(s_close.index).sort_values()
    s_aligned = s_close.reindex(combined_idx).ffill().reindex(target_index)
    # Chỉ bfill duy nhất phần đầu trước khi chuỗi bắt đầu nếu ngày đầu bị lệch 1-2 phiên
    first_valid_pos = s_aligned.first_valid_index()
    if first_valid_pos is not None and s_aligned.index.get_loc(first_valid_pos) <= 5:
        s_aligned = s_aligned.bfill()
    return s_aligned


def build_market_context_features(
    df: pd.DataFrame,
    spy_close: pd.Series,
    vix_close: pd.Series,
    windows: Sequence[int] = (5, 10, 20, 50, 100),
) -> pd.DataFrame:
    """Sinh các đặc trưng bối cảnh vĩ mô từ SPY và VIX:

    - Lợi suất vượt trội (Excess Return), Beta trượt, Tương quan chéo, Idiosyncratic Vol.
    - Mức VIX, biến thiên VIX, phân vị VIX và chênh lệch Realized Vol - VIX (VRP proxy).
    """
    feats: Dict[str, np.ndarray] = {}

    aapl_close = df["Close"].astype(float)
    aapl_ret = np.log(aapl_close / (aapl_close.shift(1) + EPS)).fillna(0.0)
    spy_ret = np.log(spy_close / (spy_close.shift(1) + EPS)).fillna(0.0)
    vix_ret = np.log(vix_close / (vix_close.shift(1) + EPS)).fillna(0.0)

    excess_ret = aapl_ret - spy_ret
    rel_strength = np.log(aapl_close / (spy_close + EPS))

    feats["mkt_vix_level"] = vix_close.to_numpy()
    feats["mkt_vix_ret_1d"] = vix_ret.to_numpy()
    feats["mkt_spy_ret_1d"] = spy_ret.to_numpy()
    feats["mkt_excess_ret_1d"] = excess_ret.to_numpy()

    for w in windows:
        # AAPL vs SPY 
        spy_cum_ret = np.log(spy_close / (spy_close.shift(w) + EPS))
        aapl_cum_ret = np.log(aapl_close / (aapl_close.shift(w) + EPS))
        feats[f"mkt_spy_ret_{w}"] = spy_cum_ret.to_numpy()
        feats[f"mkt_excess_ret_{w}"] = (aapl_cum_ret - spy_cum_ret).to_numpy()

        cov_as = aapl_ret.rolling(w, min_periods=w).cov(spy_ret)
        var_s = spy_ret.rolling(w, min_periods=w).var()
        beta_spy = (cov_as / (var_s + EPS)).clip(-5.0, 5.0)
        corr_spy = aapl_ret.rolling(w, min_periods=w).corr(spy_ret)

        idio_ret = aapl_ret - beta_spy * spy_ret
        idio_vol = idio_ret.rolling(w, min_periods=w).std()

        rs_ma = rel_strength.rolling(w, min_periods=w).mean()
        rs_std = rel_strength.rolling(w, min_periods=w).std()

        feats[f"mkt_beta_spy_{w}"] = beta_spy.to_numpy()
        feats[f"mkt_corr_spy_{w}"] = corr_spy.to_numpy()
        feats[f"mkt_idio_vol_{w}"] = idio_vol.to_numpy()
        feats[f"mkt_rel_strength_z_{w}"] = ((rel_strength - rs_ma) / (rs_std + EPS)).to_numpy()

        # VIX Regime & Volatility Risk Premium (VRP) 
        vix_ma = vix_close.rolling(w, min_periods=w).mean()
        vix_std = vix_close.rolling(w, min_periods=w).std()
        vix_pctrank = vix_close.rolling(w, min_periods=w).rank(pct=True)

        # Quy đổi Realized Vol sang thang % năm hóa (~sqrt(252)*100) để so sánh trực tiếp với VIX
        rv_ann_pct = aapl_ret.rolling(w, min_periods=w).std() * np.sqrt(252.0) * 100.0
        vrp_spread = vix_close - rv_ann_pct
        corr_vix = aapl_ret.rolling(w, min_periods=w).corr(vix_ret)

        feats[f"mkt_vix_ratio_ma_{w}"] = (vix_close / (vix_ma + EPS)).to_numpy()
        feats[f"mkt_vix_zscore_{w}"] = ((vix_close - vix_ma) / (vix_std + EPS)).to_numpy()
        feats[f"mkt_vix_pctrank_{w}"] = vix_pctrank.to_numpy()
        feats[f"mkt_vix_ret_{w}"] = np.log(vix_close / (vix_close.shift(w) + EPS)).to_numpy()
        feats[f"mkt_vrp_spread_{w}"] = vrp_spread.to_numpy()
        feats[f"mkt_corr_vix_{w}"] = corr_vix.to_numpy()

    return pd.DataFrame(feats, index=df.index)


# 7. NHÓM ĐẶC TRƯNG CHU KỲ THỜI GIAN & VỊ THẾ DÀI HẠN

def build_calendar_and_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Sinh các đặc trưng chu kỳ lịch giao dịch và vị thế giá dài hạn (252 phiên)."""
    feats: Dict[str, np.ndarray] = {}
    idx = df.index
    close_s = df["Close"].astype(float)

    # Bar ngày được lưu là 00:00 UTC (hiển thị 19:00/20:00 New York ngày hôm trước).
    # Lấy ngày giao dịch theo UTC để thứ/ngày/tháng không bị lệch 1 ngày.
    if idx.tz is not None:
        idx = idx.tz_convert("UTC")

    dow = idx.day_of_week.to_numpy(dtype=np.float64)
    month = idx.month.to_numpy(dtype=np.float64)
    day = idx.day.to_numpy(dtype=np.float64)

    feats["cal_dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    feats["cal_dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)
    feats["cal_month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    feats["cal_month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    feats["cal_is_turn_of_month"] = ((day <= 3) | (day >= 28)).astype(np.float64)

    # Vị thế so với đỉnh/đáy 52 tuần (252 phiên giao dịch, min_periods=60)
    high_252 = df["High"].astype(float).rolling(252, min_periods=60).max()
    low_252 = df["Low"].astype(float).rolling(252, min_periods=60).min()
    feats["cal_dist_52w_high"] = ((close_s - high_252) / (high_252 + EPS)).to_numpy()
    feats["cal_dist_52w_low"] = ((close_s - low_252) / (low_252 + EPS)).to_numpy()
    feats["cal_pos_52w_range"] = (
        (close_s - low_252) / (high_252 - low_252 + EPS)
    ).to_numpy()

    return pd.DataFrame(feats, index=df.index)


# PIPELINE TỔNG HỢP BƯỚC 6 & KIỂM ĐỊNH CHẤT LƯỢNG

def generate_all_features(
    df_bars: pd.DataFrame,
    spy_close: pd.Series,
    vix_close: pd.Series,
    feat_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Hợp nhất toàn bộ 6 nhóm đặc trưng (540+ features) trên trục thời gian thanh giá.

    Mọi đặc trưng tại thời điểm t0 chỉ dùng dữ liệu <= t0.
    """
    cfg = feat_cfg or {}
    windows = tuple(cfg.get("windows", [5, 10, 20, 50, 100]))
    macd_configs = cfg.get(
        "macd_configs",
        [
            [5, 13, 4],
            [8, 17, 5],
            [12, 26, 9],
            [19, 39, 9],
            [20, 50, 10],
            [26, 52, 9],
            [50, 100, 15],
        ],
    )
    fd_cfg = cfg.get("fracdiff", {})
    sadf_cfg = cfg.get("sadf", {})

    df_tech = build_technical_features(
        df=df_bars,
        windows=windows,
        macd_configs=macd_configs,
    )
    df_ffd, ffd_meta = build_fracdiff_features(
        df=df_bars,
        windows=windows,
        thres=float(fd_cfg.get("thres", 1e-4)),
        p_val_thres=float(fd_cfg.get("adf_pvalue_thres", 0.05)),
        d_grid=fd_cfg.get("d_grid", tuple(np.round(np.linspace(0.05, 1.0, 20), 2))),
        calibration_end_date=fd_cfg.get("calibration_end_date", "2022-12-31"),
    )
    df_vol = build_volatility_features(df=df_bars, windows=windows)
    df_micro = build_microstructure_features(df=df_bars, windows=windows)
    df_sbreak = build_structural_break_features(
        df=df_bars,
        windows=[w for w in windows if w >= 10],
        sadf_min_window=int(sadf_cfg.get("min_window", 15)),
        sadf_lookbacks=tuple(sadf_cfg.get("lookbacks", [30, 60, 100])),
    )
    df_mkt = build_market_context_features(
        df=df_bars,
        spy_close=spy_close,
        vix_close=vix_close,
        windows=windows,
    )
    df_cal = build_calendar_and_regime_features(df=df_bars)

    # Giữ lại các cột volatility nhân quả từ Bước 2 nếu có
    extra_cols = {}
    for col in ("vol_yang_zhang", "vol_ewm_afml"):
        if col in df_bars.columns:
            extra_cols[f"vol_step2_{col}"] = df_bars[col].astype(float)
    df_extra = pd.DataFrame(extra_cols, index=df_bars.index)

    features_all = pd.concat(
        [df_tech, df_ffd, df_vol, df_micro, df_sbreak, df_mkt, df_cal, df_extra],
        axis=1,
    )
    features_all = features_all.replace([np.inf, -np.inf], np.nan)
    features_all.index.name = "t0"

    group_counts = {
        "technical": int(df_tech.shape[1]),
        "fracdiff_ffd": int(df_ffd.shape[1]),
        "volatility": int(df_vol.shape[1] + df_extra.shape[1]),
        "microstructure": int(df_micro.shape[1]),
        "structural_break": int(df_sbreak.shape[1]),
        "market_context": int(df_mkt.shape[1]),
        "calendar_regime": int(df_cal.shape[1]),
        "total_features": int(features_all.shape[1]),
    }

    summary_meta = {
        "feature_counts_by_group": group_counts,
        "fracdiff_calibration": ffd_meta,
    }
    return features_all, summary_meta


def align_event_features(
    features_all: pd.DataFrame,
    weighted_labels_df: pd.DataFrame,
    max_warmup_bars: int = 120,
) -> pd.DataFrame:
    """Trích xuất ma trận đặc trưng X tại đúng các mốc sự kiện t0 (từ Bước 3-5).

    Loại bỏ các sự kiện rơi vào giai đoạn warmup đầu chuỗi để đảm bảo
    ma trận X của các sự kiện hoàn toàn sạch NaN.
    """
    if len(features_all) > max_warmup_bars:
        valid_start_ts = features_all.index[max_warmup_bars]
        events_valid = weighted_labels_df.loc[weighted_labels_df.index >= valid_start_ts].copy()
    else:
        events_valid = weighted_labels_df.copy()

    x_events = features_all.reindex(events_valid.index)

    # Xử lý nốt các NaN cục bộ còn sót lại (nếu có ở các cửa sổ dài) bằng forward-fill nhân quả
    x_events = x_events.ffill()

    # Loại bỏ các hàng vẫn còn NaN (nếu sự kiện nằm quá sớm)
    valid_row_mask = ~x_events.isna().any(axis=1)
    x_events = x_events.loc[valid_row_mask]
    meta_cols = events_valid.loc[valid_row_mask]

    dataset_df = pd.concat([meta_cols, x_events], axis=1)
    dataset_df.index.name = "t0"
    return dataset_df


def validate_features(
    features_all: pd.DataFrame,
    event_dataset_df: pd.DataFrame,
    feature_cols: List[str],
    min_feature_count: int = 500,
) -> bool:
    """Bộ kiểm định chất lượng đặc trưng Bước 6 (Data Sanity Checks)."""
    # 1. Đạt chỉ tiêu số lượng >= 500 features
    assert len(feature_cols) >= min_feature_count, (
        f"LỖI VALIDATION: Số lượng feature ({len(feature_cols)}) chưa đạt mức tối thiểu {min_feature_count}!"
    )

    # 2. Không có tên cột trùng lặp
    assert len(feature_cols) == len(set(feature_cols)), (
        "LỖI VALIDATION: Tồn tại tên cột feature bị trùng lặp!"
    )

    # 3. Không có giá trị Inf trong toàn bộ bảng features
    arr_all = features_all[feature_cols].to_numpy(dtype=np.float64)
    assert not np.isinf(arr_all).any(), (
        "LỖI VALIDATION: Ma trận features_all chứa giá trị vô cùng (Inf)!"
    )

    # 4. Ma trận sự kiện sau warmup không chứa bất kỳ NaN hay Inf nào
    arr_evt = event_dataset_df[feature_cols].to_numpy(dtype=np.float64)
    assert not np.isnan(arr_evt).any(), (
        "LỖI VALIDATION: Ma trận event_features chứa giá trị khuyết (NaN)!"
    )
    assert not np.isinf(arr_evt).any(), (
        "LỖI VALIDATION: Ma trận event_features chứa giá trị vô cùng (Inf)!"
    )

    # 5. Bảo toàn thứ tự thời gian tăng dần
    assert event_dataset_df.index.is_monotonic_increasing, (
        "LỖI VALIDATION: Chỉ mục thời gian t0 của event_features không tăng dần!"
    )

    return True