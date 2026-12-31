from typing import Dict, Union, Sequence, Optional
import numpy as np
import pandas as pd


def get_t_events_cusum(
    close: pd.Series,
    threshold: Union[float, pd.Series],
    use_log_returns: bool = True,
) -> pd.DatetimeIndex:
    """Bộ lọc lấy mẫu sự kiện Symmetric CUSUM Filter.

    Theo dõi tổng tích lũy biến động dương (S_pos) và âm (S_neg):
        S_t^+ = max(0, S_{t-1}^+ + y_t)
        S_t^- = min(0, S_{t-1}^- + y_t)
    Khi S_t^+ > h_t hoặc S_t^- < -h_t, hệ thống ghi nhận một sự kiện tại t
    và đặt lại bộ tích lũy tương ứng về 0.

    Tham số:
    --------
    close : pd.Series
        Chuỗi giá đóng cửa đã điều chỉnh (Adjusted Close) có DatetimeIndex.
    threshold : float hoặc pd.Series
        Ngưỡng kích hoạt h_t. Nếu là pd.Series (ví dụ: k * vol_yang_zhang),
        ngưỡng sẽ tự động thích ứng theo độ biến động động tại từng phiên.
    use_log_returns : bool
        Nếu True, tính y_t = ln(P_t / P_{t-1}) để đồng nhất đơn vị với
        Yang-Zhang Volatility (vốn tính trên log-return).

    Trả về:
    -------
    pd.DatetimeIndex : Chỉ mục thời gian (t0) của các sự kiện được chọn.
    """
    events_df = get_cusum_events_df(
        close=close,
        threshold=threshold,
        use_log_returns=use_log_returns,
    )
    return pd.DatetimeIndex(events_df.index, name="t0")


def get_cusum_events_df(
    close: pd.Series,
    threshold: Union[float, pd.Series],
    use_log_returns: bool = True,
    min_threshold: float = 1e-6,
) -> pd.DataFrame:
    """Thực thi Symmetric CUSUM Filter và trả về DataFrame chi tiết các sự kiện

    (bao gồm mốc thời gian t0, giá đóng cửa, ngưỡng h_t và hướng kích hoạt).
    """
    if close.empty:
        raise ValueError("Chuỗi giá 'close' đầu vào đang rỗng.")

    # 1. Tính biến thiên giá y_t (log-return hoặc chênh lệch giá tuyệt đối)
    if use_log_returns:
        diff = np.log(close).diff()
    else:
        diff = close.diff()

    # 2. Chuẩn hóa chuỗi ngưỡng h_t theo đúng index của close
    if isinstance(threshold, pd.Series):
        h_series = threshold.reindex(close.index)
    else:
        h_series = pd.Series(float(threshold), index=close.index)

    diff_vals = diff.to_numpy(dtype=np.float64)
    h_vals = h_series.to_numpy(dtype=np.float64)
    close_vals = close.to_numpy(dtype=np.float64)

    event_locs = []
    event_sides = []
    event_thresholds = []
    event_cusum_vals = []

    s_pos = 0.0
    s_neg = 0.0

    # 3. Vòng lặp tuần tự nhân quả (chỉ dùng thông tin đến thời điểm i)
    for i in range(len(diff_vals)):
        r_t = diff_vals[i]
        h_t = h_vals[i]

        # Bỏ qua giai đoạn khởi động (warmup) khi chưa có return hoặc chưa có σ_t
        if np.isnan(r_t) or np.isnan(h_t) or h_t < min_threshold:
            continue

        s_pos = max(0.0, s_pos + r_t)
        s_neg = min(0.0, s_neg + r_t)

        if s_neg < -h_t:
            event_locs.append(i)
            event_sides.append(-1)
            event_thresholds.append(h_t)
            event_cusum_vals.append(s_neg)
            s_neg = 0.0
        elif s_pos > h_t:
            event_locs.append(i)
            event_sides.append(1)
            event_thresholds.append(h_t)
            event_cusum_vals.append(s_pos)
            s_pos = 0.0

    event_index = pd.DatetimeIndex(close.index[event_locs], name="t0")

    events_df = pd.DataFrame(
        {
            "close_at_t0": close_vals[event_locs],
            "threshold_h": event_thresholds,
            "cusum_trigger_side": event_sides,
            "cusum_stat": event_cusum_vals,
        },
        index=event_index,
    )
    return events_df


def evaluate_cusum_sampling(
    df: pd.DataFrame, events_df: pd.DataFrame, vol_col: str = "vol_yang_zhang"
) -> Dict[str, float]:
    """Đánh giá chất lượng và mật độ lấy mẫu sự kiện của bộ lọc CUSUM:

    - Tổng số bar hợp lệ (sau warmup của volatility).
    - Số lượng sự kiện được chọn (kiểm tra kỳ vọng vài trăm -> vài nghìn).
    - Tỷ lệ lấy mẫu (%) và khoảng cách trung bình giữa 2 sự kiện liên tiếp.
    - Tỷ lệ cân bằng giữa sự kiện kích hoạt tăng (+1) và giảm (-1).
    """
    valid_df = df.dropna(subset=[vol_col])
    total_valid_bars = len(valid_df)
    num_events = len(events_df)

    if num_events == 0:
        raise ValueError(
            "Không có sự kiện nào được kích hoạt! Hãy giảm 'threshold_multiplier'."
        )

    sampling_ratio = num_events / total_valid_bars if total_valid_bars > 0 else 0.0

    # Tính khoảng cách theo số phiên giao dịch giữa các sự kiện liên tiếp
    bar_positions = df.index.get_indexer(events_df.index)
    bar_diffs = np.diff(bar_positions)

    avg_spacing = float(np.mean(bar_diffs)) if len(bar_diffs) > 0 else 0.0
    median_spacing = float(np.median(bar_diffs)) if len(bar_diffs) > 0 else 0.0
    max_spacing = int(np.max(bar_diffs)) if len(bar_diffs) > 0 else 0

    up_events = int((events_df["cusum_trigger_side"] == 1).sum())
    down_events = int((events_df["cusum_trigger_side"] == -1).sum())

    return {
        "total_valid_bars": total_valid_bars,
        "num_events": num_events,
        "sampling_ratio_pct": round(sampling_ratio * 100, 2),
        "avg_bars_between_events": round(avg_spacing, 2),
        "median_bars_between_events": round(median_spacing, 2),
        "max_bars_between_events": max_spacing,
        "up_triggers": up_events,
        "down_triggers": down_events,
    }

def add_vertical_barrier(
    close_index: pd.DatetimeIndex,
    t_events: pd.DatetimeIndex,
    num_trading_days: int = 20,
) -> pd.Series:
    """Xác định đường rào dọc (Vertical Barrier) tại t0 + num_trading_days phiên giao dịch.

    Nếu t0 + num_trading_days vượt quá ngày cuối cùng của chuỗi dữ liệu,
    giá trị trả về là pd.NaT để loại bỏ các sự kiện chưa đủ chu kỳ quan sát.
    """
    if num_trading_days <= 0:
        raise ValueError("num_trading_days phải là số nguyên dương (> 0).")

    t_events = pd.DatetimeIndex(t_events)
    start_locs = close_index.searchsorted(t_events)
    end_locs = start_locs + num_trading_days

    valid_mask = end_locs < len(close_index)

    # Chuyển đổi bảo toàn timezone của close_index
    t1_series = pd.Series(pd.NaT, index=t_events, dtype=close_index.dtype)
    if np.any(valid_mask):
        t1_series.iloc[valid_mask] = close_index[end_locs[valid_mask]]

    t1_series.name = "t1"
    return t1_series


def apply_pt_sl_on_t1(
    close: pd.Series,
    events: pd.DataFrame,
    pt_sl: Sequence[float],
    molecule: Optional[pd.Index] = None,
) -> pd.DataFrame:
    """Tìm mốc thời gian chạm rào đầu tiên trên quỹ đạo [t0, t1].

    Tham số:
    --------
    close : pd.Series
        Chuỗi giá đóng cửa đã điều chỉnh (Adjusted Close).
    events : pd.DataFrame
        DataFrame chứa các cột ['t1', 'trgt', 'side'].
    pt_sl : Sequence[float] gồm 2 phần tử [pt_mult, sl_mult]
        - pt_sl[0]: Hệ số nhân với trgt cho đường rào chốt lời (0 = vô hiệu hóa).
        - pt_sl[1]: Hệ số nhân với trgt cho đường rào cắt lỗ (0 = vô hiệu hóa).
    molecule : pd.Index, optional
        Tập con chỉ mục sự kiện cần xử lý (hỗ trợ xử lý song song theo AFML).

    Trả về:
    -------
    pd.DataFrame với các cột ['t1', 'pt', 'sl'] ghi nhận thời điểm chạm từng rào.
    """
    if molecule is not None:
        events_ = events.loc[molecule]
    else:
        events_ = events

    out = events_[["t1"]].copy(deep=True)

    # Khởi tạo sẵn cột pt và sl cùng kiểu DatetimeTZDtype với close.index
    out["pt"] = pd.Series(pd.NaT, index=events_.index, dtype=close.index.dtype)
    out["sl"] = pd.Series(pd.NaT, index=events_.index, dtype=close.index.dtype)

    if pt_sl[0] > 0:
        pt = pt_sl[0] * events_["trgt"]
    else:
        pt = pd.Series(np.nan, index=events_.index)

    if pt_sl[1] > 0:
        sl = -pt_sl[1] * events_["trgt"]
    else:
        sl = pd.Series(np.nan, index=events_.index)

    # Dùng .items() tương thích Pandas 2.x+
    for loc, t1 in events_["t1"].fillna(close.index[-1]).items():
        path_prices = close.loc[loc:t1]
        path_returns = (path_prices / close.loc[loc] - 1.0) * events_.at[loc, "side"]

        sl_thresh = sl.loc[loc]
        pt_thresh = pt.loc[loc]

        if pd.notna(sl_thresh):
            sl_hits = path_returns[path_returns <= sl_thresh]
            if not sl_hits.empty:
                out.loc[loc, "sl"] = sl_hits.index.min()

        if pd.notna(pt_thresh):
            pt_hits = path_returns[path_returns >= pt_thresh]
            if not pt_hits.empty:
                out.loc[loc, "pt"] = pt_hits.index.min()

    return out


def apply_pt_sl_next_open(
    ohlc: pd.DataFrame,
    events: pd.DataFrame,
    pt_sl: Sequence[float],
) -> pd.DataFrame:
    """Triple-Barrier theo đúng quy ước khớp lệnh của backtest Bước 11.

    - Tín hiệu tại Close[t0] -> vào lệnh tại Open[t0 + 1].
    - PT/SL đặt quanh giá vào lệnh với trgt = σ tại t0.
    - Từ phiên thứ 2 trở đi: kiểm tra gap qua rào tại Open trước.
    - Trong phiên: quét High/Low; nếu SL và PT cùng chạm trong 1 phiên -> giả định SL trước.
    - Rào dọc: đóng tại Close của phiên t1 (vertical).
    Khi không có cột 'side' (nhãn Primary), side = +1: rào trên = PT, rào dưới = SL.

    Trả về DataFrame (index t0) gồm: t1, barrier_type, entry_price, exit_price.
    Sự kiện không có phiên kế tiếp để vào lệnh bị loại.
    """
    idx = ohlc.index
    opens = ohlc["Open"].to_numpy(dtype=np.float64)
    highs = ohlc["High"].to_numpy(dtype=np.float64)
    lows = ohlc["Low"].to_numpy(dtype=np.float64)
    closes = ohlc["Close"].to_numpy(dtype=np.float64)
    n = len(idx)
    pos_lookup = {ts: i for i, ts in enumerate(idx)}

    rows = []
    for t0, ev in events.iterrows():
        i0 = pos_lookup.get(t0)
        if i0 is None or i0 + 1 >= n:
            continue
        ie = i0 + 1
        if pd.notna(ev["t1"]):
            iv = pos_lookup.get(ev["t1"], int(idx.searchsorted(ev["t1"])))
        else:
            iv = n - 1
        iv = min(max(iv, ie), n - 1)
        side = float(ev["side"]) if "side" in ev and pd.notna(ev["side"]) else 1.0
        trgt = float(ev["trgt"])
        entry = opens[ie]
        pt_d = pt_sl[0] * trgt if pt_sl[0] > 0 else np.inf
        sl_d = pt_sl[1] * trgt if pt_sl[1] > 0 else np.inf
        if side > 0:
            pt_px, sl_px = entry * (1.0 + pt_d), entry * (1.0 - sl_d)
        else:
            pt_px, sl_px = entry * (1.0 - pt_d), entry * (1.0 + sl_d)

        exit_j, exit_px, b_type = iv, closes[iv], "vertical"
        for j in range(ie, iv + 1):
            if j > ie:
                o = opens[j]
                if (side > 0 and o <= sl_px) or (side < 0 and o >= sl_px):
                    exit_j, exit_px, b_type = j, o, "sl"
                    break
                if (side > 0 and o >= pt_px) or (side < 0 and o <= pt_px):
                    exit_j, exit_px, b_type = j, o, "pt"
                    break
            if side > 0:
                hit_sl, hit_pt = lows[j] <= sl_px, highs[j] >= pt_px
            else:
                hit_sl, hit_pt = highs[j] >= sl_px, lows[j] <= pt_px
            if hit_sl:
                exit_j, exit_px, b_type = j, sl_px, "sl"
                break
            if hit_pt:
                exit_j, exit_px, b_type = j, pt_px, "pt"
                break
        rows.append((t0, idx[exit_j], b_type, entry, exit_px))

    out = pd.DataFrame(rows, columns=["t0", "t1", "barrier_type", "entry_price", "exit_price"])
    out = out.set_index("t0")
    out.index = pd.DatetimeIndex(out.index, name="t0")
    return out


def get_events(
    close: pd.Series,
    t_events: pd.DatetimeIndex,
    pt_sl: Sequence[float],
    trgt: pd.Series,
    min_ret: float = 0.0,
    t1: Optional[Union[pd.Series, bool]] = None,
    side: Optional[pd.Series] = None,
    ohlc: Optional[pd.DataFrame] = None,
    execution: str = "close",
) -> pd.DataFrame:
    """Xác định thời điểm chạm rào đầu tiên t1.

    - Nếu side is None: Gán side_ = 1.0 (học hướng giao dịch {-1, 0, 1}).
      Đường rào trên = +pt_sl[0] * trgt, đường rào dưới = -pt_sl[1] * trgt.
    - Nếu side is not None: Chế độ Meta-labeling (học kích thước cược {0, 1}).
      Chốt lời theo hướng side (+pt_sl[0] * trgt), cắt lỗ ngược side (-pt_sl[1] * trgt).

    Trả về:
    -------
    pd.DataFrame indexed by t0 với các cột:
        - 't1': Thời điểm chạm rào đầu tiên (bắt buộc cho Purging ở Bước 9).
        - 'trgt': Độ biến động σ tại t0 dùng để dựng barrier.
        - 'barrier_type': Loại rào chạm đầu tiên ('pt', 'sl', hoặc 'vertical').
        - 'side': (Chỉ xuất hiện nếu truyền vào tham số side).
    """
    if len(pt_sl) < 2 or pt_sl[0] < 0 or pt_sl[1] < 0:
        raise ValueError("pt_sl phải gồm 2 số thực không âm [pt_mult, sl_mult].")

    # 1. Lọc target volatility theo tập sự kiện t0 và ngưỡng sàn min_ret
    trgt_filtered = trgt.reindex(t_events).dropna()
    trgt_filtered = trgt_filtered[trgt_filtered > min_ret]

    if trgt_filtered.empty:
        raise ValueError(
            "Không còn sự kiện nào thỏa mãn trgt > min_ret. Hãy kiểm tra chuỗi volatility."
        )

    # 2. Xử lý đường rào dọc t1
    has_vertical = True
    if t1 is None or t1 is False:
        has_vertical = False
        t1_series = pd.Series(pd.NaT, index=trgt_filtered.index, dtype=close.index.dtype)
    else:
        t1_series = t1.reindex(trgt_filtered.index)

    # 3. Chuẩn bị side và hệ số pt_sl
    if side is None:
        side_series = pd.Series(1.0, index=trgt_filtered.index)
        pt_sl_eff = [float(pt_sl[0]), float(pt_sl[1])]
    else:
        side_series = side.reindex(trgt_filtered.index)
        pt_sl_eff = [float(pt_sl[0]), float(pt_sl[1])]

    events = pd.DataFrame(
        {
            "t1": t1_series,
            "trgt": trgt_filtered,
            "side": side_series,
        },
        index=trgt_filtered.index,
    ).dropna(subset=["trgt", "side"])

    # Nếu bật đường rào dọc, loại bỏ các sự kiện ở đuôi dữ liệu không đủ 20 ngày giao dịch
    if has_vertical:
        events = events.dropna(subset=["t1"])

    if events.empty:
        raise ValueError("Tập sự kiện rỗng sau khi căn chỉnh t1 và trgt.")

    if execution not in {"close", "next_open"}:
        raise ValueError("execution chỉ hỗ trợ 'close' hoặc 'next_open'.")
    if execution == "next_open":
        # Nhãn khớp đúng quy ước backtest: vào Open[t0+1], rào theo High/Low, ưu tiên SL
        if ohlc is None:
            raise ValueError("execution='next_open' cần truyền ohlc (Open/High/Low/Close).")
        exec_df = apply_pt_sl_next_open(ohlc=ohlc, events=events, pt_sl=pt_sl_eff)
        events = events.loc[exec_df.index].copy()
        events["t1"] = exec_df["t1"]
        events["barrier_type"] = exec_df["barrier_type"]
        events["entry_price"] = exec_df["entry_price"]
        events["exit_price"] = exec_df["exit_price"]
    else:
        # 4. Tìm thời điểm chạm từng barrier trên quỹ đạo giá
        barrier_touches = apply_pt_sl_on_t1(
            close=close,
            events=events,
            pt_sl=pt_sl_eff,
        )

        # 5. Xác định thời điểm chạm rào sớm nhất và loại rào chạm đầu tiên
        earliest_t1 = barrier_touches[["t1", "pt", "sl"]].min(axis=1)

        barrier_type = pd.Series("vertical", index=events.index, dtype="object")
        pt_first_mask = barrier_touches["pt"].notna() & (
            barrier_touches["pt"] == earliest_t1
        )
        sl_first_mask = (
            barrier_touches["sl"].notna()
            & (barrier_touches["sl"] == earliest_t1)
            & (~pt_first_mask)
        )
        barrier_type.loc[pt_first_mask] = "pt"
        barrier_type.loc[sl_first_mask] = "sl"

        events["t1"] = earliest_t1
        events["barrier_type"] = barrier_type

    if side is None:
        events = events.drop(columns=["side"])

    events.index.name = "t0"
    return events


def get_bins(
    events: pd.DataFrame,
    close: pd.Series,
    vertical_barrier_zero: bool = True,
) -> pd.DataFrame:
    """Sinh nhãn (Labels) từ kết quả Triple-Barrier.

    - Khi 'side' KHÔNG có trong events (chưa có Primary Model):
        Nhãn thuộc tập {-1, 0, 1}:
        * +1: Chạm rào trên (Profit-Taking) đầu tiên.
        * -1: Chạm rào dưới (Stop-Loss) đầu tiên.
        *  0: Chạm rào dọc (Vertical timeout) đầu tiên (nếu vertical_barrier_zero=True),
              hoặc sign(ret) nếu vertical_barrier_zero=False.
    - Khi 'side' CÓ trong events (Meta-Labeling):
        Nhãn thuộc tập {0, 1}:
        *  1: Lệnh theo hướng 'side' của Primary có lãi / chạm PT.
        *  0: Lệnh lỗ / chạm SL / hết hạn (timeout).
    """
    events_ = events.dropna(subset=["t1"]).copy()
    if events_.empty:
        raise ValueError("Không có sự kiện hợp lệ (t1 không null) để gán nhãn.")

    # Căn chỉnh giá tại t0 và t1 (dùng DatetimeIndex trực tiếp để giữ nguyên timezone)
    t1_idx = pd.DatetimeIndex(events_["t1"])
    all_dates = events_.index.union(t1_idx).drop_duplicates()
    px = close.reindex(all_dates, method="bfill")

    side_vals = events_["side"].to_numpy(dtype=np.float64) if "side" in events_.columns else 1.0
    ret_vals = (
        px.loc[t1_idx].to_numpy(dtype=np.float64)
        / px.loc[events_.index].to_numpy(dtype=np.float64)
        - 1.0
    ) * side_vals

    out = pd.DataFrame(index=events_.index)
    out.index.name = "t0"
    out["t1"] = events_["t1"]
    out["trgt"] = events_["trgt"]
    if "side" in events_.columns:
        out["side"] = events_["side"]
    if "barrier_type" in events_.columns:
        out["barrier_type"] = events_["barrier_type"]
    if {"entry_price", "exit_price"}.issubset(events_.columns):
        # Lợi suất theo giá khớp thực tế (Open[t0+1] -> giá thoát lệnh)
        ret_vals = (
            events_["exit_price"].to_numpy(dtype=np.float64)
            / events_["entry_price"].to_numpy(dtype=np.float64)
            - 1.0
        ) * side_vals
    out["ret"] = ret_vals

    # Gán nhãn bin theo chế độ
    if "side" not in events_.columns:
        # Chế độ chưa có Primary Model -> nhãn {-1, 0, 1}
        if vertical_barrier_zero and "barrier_type" in events_.columns:
            bins = np.zeros(len(out), dtype=np.int64)
            bins[out["barrier_type"] == "pt"] = 1
            bins[out["barrier_type"] == "sl"] = -1
            out["bin"] = bins
        else:
            out["bin"] = np.sign(out["ret"]).astype(np.int64)
    else:
        # Chế độ Meta-Labeling -> nhãn {0, 1}
        if vertical_barrier_zero and "barrier_type" in events_.columns:
            is_profitable = (out["barrier_type"] == "pt") | (
                (out["barrier_type"] != "vertical") & (out["ret"] > 0.0)
            )
            out["bin"] = is_profitable.astype(np.int64)
        else:
            out["bin"] = (out["ret"] > 0.0).astype(np.int64)

    return out


def evaluate_triple_barrier_labels(
    labels_df: pd.DataFrame,
    close_index: pd.DatetimeIndex,
    timeout_warn_threshold: float = 0.50,
) -> Dict[str, object]:
    """Kiểm định chất lượng & phân phối nhãn Triple-Barrier (Bước 4 Sanity Check):

    - Kiểm tra tính hợp lệ nhân quả t1 >= t0 và không có NaN.
    - Thống kê tỷ lệ chạm từng rào: PT (+1), SL (-1), Vertical Timeout (0).
    - Tính thời gian nắm giữ trung bình (số phiên giao dịch từ t0 đến t1).
    - Đưa ra cảnh báo nếu tỷ lệ timeout vượt ngưỡng (dấu hiệu barrier quá rộng).
    """
    assert not labels_df[["t1", "trgt", "ret", "bin"]].isna().any().any(), (
        "LỖI VALIDATION: Kết quả Triple-Barrier chứa giá trị NaN!"
    )
    assert (labels_df["t1"] >= labels_df.index).all(), (
        "LỖI VALIDATION: Tồn tại sự kiện có t1 < t0 (vi phạm nhân quả)!"
    )

    total = len(labels_df)
    class_counts = labels_df["bin"].value_counts().sort_index().to_dict()
    class_pcts = {
        int(k): round(float(v) / total * 100.0, 2) for k, v in class_counts.items()
    }

    if "barrier_type" in labels_df.columns:
        barrier_counts = labels_df["barrier_type"].value_counts().to_dict()
        timeout_count = int(barrier_counts.get("vertical", 0))
        pt_count = int(barrier_counts.get("pt", 0))
        sl_count = int(barrier_counts.get("sl", 0))
    else:
        timeout_count = int((labels_df["bin"] == 0).sum())
        pt_count = int((labels_df["bin"] == 1).sum())
        sl_count = int((labels_df["bin"] == -1).sum())

    timeout_ratio = timeout_count / total if total > 0 else 0.0

    # Tính thời gian nắm giữ thực tế bằng số phiên giao dịch
    idx_t0 = close_index.get_indexer(labels_df.index)
    idx_t1 = close_index.get_indexer(pd.DatetimeIndex(labels_df["t1"]))
    holding_bars = idx_t1 - idx_t0

    is_barrier_too_wide = timeout_ratio > timeout_warn_threshold

    return {
        "total_labeled_events": total,
        "class_counts": {int(k): int(v) for k, v in class_counts.items()},
        "class_pcts": class_pcts,
        "pt_hits": pt_count,
        "sl_hits": sl_count,
        "vertical_timeouts": timeout_count,
        "timeout_pct": round(timeout_ratio * 100.0, 2),
        "avg_holding_bars": round(float(np.mean(holding_bars)), 2),
        "median_holding_bars": round(float(np.median(holding_bars)), 2),
        "is_barrier_too_wide": is_barrier_too_wide,
    }