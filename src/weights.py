from typing import Dict, Tuple
import numpy as np
import pandas as pd


def get_num_concurrent_events(
    close_index: pd.DatetimeIndex,
    t1: pd.Series,
) -> pd.Series:
    """Tính số lượng sự kiện đồng thời c_t tại mỗi thanh giá t.

    Với mỗi sự kiện i có khoảng tồn tại [t_{i,0}, t_{i,1}], hàm đánh dấu
    chỉ số I_{t,i} = 1 với mọi thanh giá t ∈ [t_{i,0}, t_{i,1}] và tính tổng:
        c_t = sum_{i=1}^{I} I_{t,i}

    Tham số:
    --------
    close_index : pd.DatetimeIndex
        Trục thời gian liên tục của toàn bộ chuỗi thanh giá (bars).
    t1 : pd.Series
        Chuỗi thời điểm kết thúc (chạm rào đầu tiên) được lập chỉ mục theo t0.

    Trả về:
    -------
    pd.Series : Số lượng sự kiện đồng thời c_t tại mỗi mốc thời gian trong close_index.
    """
    t1_clean = t1.dropna()
    if t1_clean.empty:
        raise ValueError("Chuỗi 't1' không có giá trị hợp lệ (toàn bộ là NaT).")

    t0_idx = pd.DatetimeIndex(t1_clean.index)
    t1_idx = pd.DatetimeIndex(t1_clean.array)

    start_locs = close_index.searchsorted(t0_idx, side="left")
    end_locs = close_index.searchsorted(t1_idx, side="left")

    # Sử dụng mảng hiệu phân (difference array) để đạt độ phức tạp O(N + M)
    n_bars = len(close_index)
    diff_counts = np.zeros(n_bars + 1, dtype=np.int64)

    for s, e in zip(start_locs, end_locs):
        if s >= n_bars:
            continue
        e_clamped = min(e, n_bars - 1)
        if e_clamped >= s:
            diff_counts[s] += 1
            diff_counts[e_clamped + 1] -= 1

    counts = np.cumsum(diff_counts[:-1])
    out = pd.Series(counts, index=close_index, name="num_concurrent_events")
    return out


def get_sample_uniqueness(
    t1: pd.Series,
    num_co_events: pd.Series,
) -> pd.Series:
    """Tính độ duy nhất trung bình (Average Uniqueness) ū_i cho từng nhãn.

    Tại mỗi thanh giá t mà sự kiện i đang hoạt động, độ duy nhất tức thời là u_{t,i} = 1 / c_t.
    Độ duy nhất trung bình của sự kiện i trên toàn bộ vòng đời [t_{i,0}, t_{i,1}] là:
        ū_i = mean_{t ∈ [t_{i,0}, t_{i,1}]} (1 / c_t)

    Giá trị trung bình toàn cục avgU = mean(ū_i) được dùng làm tham số max_samples
    cho thuật toán Random Forest ở Bước 8 để tránh lấy mẫu lặp dư thừa.
    """
    t1_clean = t1.dropna()
    if t1_clean.empty:
        raise ValueError("Chuỗi 't1' rỗng, không thể tính Average Uniqueness.")

    close_index = num_co_events.index
    c_vals = num_co_events.to_numpy(dtype=np.float64)

    t0_idx = pd.DatetimeIndex(t1_clean.index)
    t1_idx = pd.DatetimeIndex(t1_clean.array)

    start_locs = close_index.searchsorted(t0_idx, side="left")
    end_locs = close_index.searchsorted(t1_idx, side="left")

    uniqueness_vals = np.empty(len(t1_clean), dtype=np.float64)
    n_bars = len(close_index)

    for i, (s, e) in enumerate(zip(start_locs, end_locs)):
        e_clamped = min(e, n_bars - 1)
        span_c = c_vals[s : e_clamped + 1]
        if len(span_c) == 0 or np.any(span_c <= 0):
            raise ValueError(
                f"Phát hiện thanh giá có concurrency <= 0 trong khoảng sự kiện tại {t0_idx[i]}."
            )
        uniqueness_vals[i] = np.mean(1.0 / span_c)

    out = pd.Series(uniqueness_vals, index=t1_clean.index, name="avg_uniqueness")
    out.index.name = "t0"
    return out


def get_weights_by_return(
    t1: pd.Series,
    num_co_events: pd.Series,
    close: pd.Series,
    normalize: bool = True,
) -> pd.Series:
    """Tính trọng số mẫu dựa trên đóng góp lợi suất tuyệt đối.

    Sự kiện nào diễn ra trong giai đoạn biến động giá lớn và ít bị chia sẻ bởi
    các sự kiện đồng thời khác sẽ nhận trọng số thông tin cao hơn:
        w̃_i = | sum_{t=t_{i,0}}^{t_{i,1}} (r_t / c_t) |
    với r_t = ln(P_t / P_{t-1}).
    """
    t1_clean = t1.dropna()
    if t1_clean.empty:
        raise ValueError("Chuỗi 't1' rỗng, không thể tính trọng số theo lợi suất.")

    close_aligned = close.reindex(num_co_events.index)
    log_ret = np.log(close_aligned).diff().fillna(0.0).to_numpy(dtype=np.float64)
    c_vals = num_co_events.to_numpy(dtype=np.float64)

    close_index = num_co_events.index
    t0_idx = pd.DatetimeIndex(t1_clean.index)
    t1_idx = pd.DatetimeIndex(t1_clean.array)

    start_locs = close_index.searchsorted(t0_idx, side="left")
    end_locs = close_index.searchsorted(t1_idx, side="left")

    raw_weights = np.empty(len(t1_clean), dtype=np.float64)
    n_bars = len(close_index)

    for i, (s, e) in enumerate(zip(start_locs, end_locs)):
        e_clamped = min(e, n_bars - 1)
        span_ret = log_ret[s : e_clamped + 1]
        span_c = c_vals[s : e_clamped + 1]
        if len(span_c) == 0 or np.any(span_c <= 0):
            raise ValueError(
                f"Phát hiện concurrency <= 0 khi tính return attribution tại {t0_idx[i]}."
            )
        raw_weights[i] = np.abs(np.sum(span_ret / span_c))

    wght = pd.Series(raw_weights, index=t1_clean.index, name="ret_weight")
    wght.index.name = "t0"

    if normalize:
        total_w = float(wght.sum())
        if total_w > 0.0:
            wght = wght * (len(wght) / total_w)
        else:
            wght = pd.Series(1.0, index=t1_clean.index, name="ret_weight")

    return wght


def get_time_decay(
    t_w: pd.Series,
    clf_last_w: float = 1.0,
) -> pd.Series:
    """Áp dụng hệ số suy giảm theo thời gian tuyến tính từng khúc trên độ duy nhất tích lũy.

    Tham số:
    --------
    t_w : pd.Series
        Chuỗi average uniqueness ū_i của từng mẫu (được lập chỉ mục theo t0).
    clf_last_w : float ∈ (-1, 1]
        Trọng số suy giảm của quan sát cũ nhất (quan sát mới nhất luôn có trọng số = 1.0):
        - clf_last_w = 1.0: Không suy giảm theo thời gian (mọi mẫu đều có decay = 1.0).
        - 0 <= clf_last_w < 1.0: Suy giảm tuyến tính từ 1.0 về clf_last_w.
        - -1.0 < clf_last_w < 0: Các mẫu cũ nhất bị triệt tiêu về 0 trước khi hết chuỗi;
          chỉ phần dữ liệu mới nhất chiếm tỷ lệ (1 + clf_last_w) tổng uniqueness nhận trọng số > 0.
    """
    if clf_last_w <= -1.0 or clf_last_w > 1.0:
        raise ValueError(
            f"clf_last_w phải nằm trong khoảng (-1.0, 1.0], nhận được: {clf_last_w}"
        )
    if t_w.empty:
        raise ValueError("Chuỗi uniqueness 't_w' rỗng.")

    t_w_sorted = t_w.sort_index()
    cum_u = t_w_sorted.cumsum()
    total_u = float(cum_u.iloc[-1])

    if total_u <= 0.0:
        raise ValueError("Tổng độ duy nhất tích lũy phải > 0.")

    if clf_last_w >= 0.0:
        slope = (1.0 - clf_last_w) / total_u
    else:
        slope = 1.0 / ((clf_last_w + 1.0) * total_u)

    const = 1.0 - slope * total_u
    decay = const + slope * cum_u
    decay = decay.clip(lower=0.0)

    # Trả về đúng thứ tự index ban đầu của t_w
    decay = decay.reindex(t_w.index)
    decay.name = "time_decay"
    return decay


def compute_sample_weights(
    close: pd.Series,
    labels_df: pd.DataFrame,
    clf_last_w: float = 0.5,
    normalize: bool = True,
    min_weight: float = 1e-8,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, float]]:
    """Pipeline tổng hợp Bước 5: Tính concurrency, average uniqueness, return attribution

    và time decay, sau đó kết hợp thành sample_weight cuối cùng.

    Trả về:
    -------
    - weighted_df : pd.DataFrame chứa toàn bộ cột nhãn từ Bước 4 + các cột trọng số Bước 5.
    - num_co_events : pd.Series chuỗi số sự kiện đồng thời c_t trên toàn bộ trục thanh giá.
    - stats : Dict[str, float] các chỉ số chẩn đoán (bao gồm avg_uniqueness_rf_max_samples).
    """
    if "t1" not in labels_df.columns:
        raise KeyError("DataFrame nhãn đầu vào thiếu cột 't1' từ Bước 4.")

    df_out = labels_df.dropna(subset=["t1"]).copy()
    if df_out.empty:
        raise ValueError("Không có sự kiện hợp lệ trong labels_df.")

    # 1. Tính số lượng sự kiện đồng thời c_t tại mỗi phiên giao dịch
    num_co_events = get_num_concurrent_events(
        close_index=close.index,
        t1=df_out["t1"],
    )

    # 2. Tính độ duy nhất trung bình ū_i cho từng sự kiện và avgU toàn cục
    avg_u_series = get_sample_uniqueness(
        t1=df_out["t1"],
        num_co_events=num_co_events,
    )

    # 3. Tính trọng số theo đóng góp lợi suất tuyệt đối (Return Attribution)
    ret_w_series = get_weights_by_return(
        t1=df_out["t1"],
        num_co_events=num_co_events,
        close=close,
        normalize=normalize,
    )

    # 4. Tính hệ số suy giảm theo thời gian (Time Decay)
    decay_series = get_time_decay(
        t_w=avg_u_series,
        clf_last_w=clf_last_w,
    )

    # 5. Kết hợp trọng số return attribution và time decay
    raw_combined = ret_w_series * decay_series

    # Áp dụng sàn min_weight cho các mẫu vẫn còn hiệu lực (decay > 0)
    active_mask = decay_series > 0.0
    if min_weight > 0.0 and active_mask.any():
        raw_combined.loc[active_mask] = np.maximum(
            raw_combined.loc[active_mask], min_weight
        )

    if normalize:
        total_combined = float(raw_combined.sum())
        if total_combined > 0.0:
            sample_weight = raw_combined * (len(raw_combined) / total_combined)
        else:
            sample_weight = pd.Series(1.0, index=df_out.index)
    else:
        sample_weight = raw_combined

    df_out["avg_uniqueness"] = avg_u_series
    df_out["ret_weight"] = ret_w_series
    df_out["time_decay"] = decay_series
    df_out["sample_weight"] = sample_weight
    df_out.index.name = "t0"

    # Tính các chỉ số chẩn đoán chất lượng mẫu
    avg_u_scalar = float(avg_u_series.mean())
    w_arr = sample_weight.to_numpy(dtype=np.float64)
    w_sq_sum = float(np.sum(w_arr ** 2))
    kish_ess = float((np.sum(w_arr) ** 2) / w_sq_sum) if w_sq_sum > 0.0 else 0.0

    active_bars_c = num_co_events[num_co_events > 0]
    stats: Dict[str, float] = {
        "num_samples": int(len(df_out)),
        "avg_uniqueness_rf_max_samples": round(avg_u_scalar, 6),
        "min_uniqueness": round(float(avg_u_series.min()), 6),
        "max_uniqueness": round(float(avg_u_series.max()), 6),
        "mean_concurrency_active_bars": round(float(active_bars_c.mean()), 2)
        if not active_bars_c.empty
        else 0.0,
        "max_concurrency": int(num_co_events.max()),
        "zero_weight_samples": int((sample_weight == 0.0).sum()),
        "min_sample_weight": round(float(sample_weight.min()), 6),
        "max_sample_weight": round(float(sample_weight.max()), 6),
        "effective_sample_size_ess": round(kish_ess, 2),
        "ess_ratio_pct": round(kish_ess / len(df_out) * 100.0, 2),
    }

    return df_out, num_co_events, stats


def validate_sample_weights(
    weighted_df: pd.DataFrame,
    num_co_events: pd.Series,
) -> bool:
    """Bộ kiểm định chất lượng dữ liệu Bước 5 (Data Sanity Checks)."""
    req_cols = ["avg_uniqueness", "ret_weight", "time_decay", "sample_weight"]
    for col in req_cols:
        assert col in weighted_df.columns, f"LỖI VALIDATION: Thiếu cột '{col}'!"

    # 1. Không chứa NaN hoặc Inf
    assert not weighted_df[req_cols].isna().any().any(), (
        "LỖI VALIDATION: Trọng số mẫu chứa giá trị khuyết (NaN)!"
    )
    assert not np.isinf(weighted_df[req_cols].to_numpy(dtype=np.float64)).any(), (
        "LỖI VALIDATION: Trọng số mẫu chứa giá trị vô cùng (Inf)!"
    )

    # 2. Giá trị độ duy nhất nằm trong (0, 1]
    assert (weighted_df["avg_uniqueness"] > 0.0).all() and (
        weighted_df["avg_uniqueness"] <= 1.0 + 1e-12
    ).all(), "LỖI VALIDATION: avg_uniqueness phải nằm trong khoảng (0, 1]!"

    # 3. Concurrency không âm
    assert (num_co_events >= 0).all(), (
        "LỖI VALIDATION: Tồn tại bar có số sự kiện đồng thời < 0!"
    )

    # 4. Trọng số không âm và tổng > 0
    assert (weighted_df["sample_weight"] >= 0.0).all(), (
        "LỖI VALIDATION: Tồn tại sample_weight bị âm (< 0)!"
    )
    assert weighted_df["sample_weight"].sum() > 0.0, (
        "LỖI VALIDATION: Tổng trọng số mẫu bằng 0!"
    )

    # 5. Time decay phải đơn điệu không giảm theo trình tự thời gian t0
    decay_sorted = weighted_df["time_decay"].sort_index().to_numpy(dtype=np.float64)
    assert np.all(np.diff(decay_sorted) >= -1e-12), (
        "LỖI VALIDATION: time_decay vi phạm tính đơn điệu tăng theo thời gian!"
    )

    return True