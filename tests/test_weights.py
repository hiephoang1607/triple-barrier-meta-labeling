from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.weights import (
    compute_sample_weights,
    get_num_concurrent_events,
    get_sample_uniqueness,
    get_time_decay,
    get_weights_by_return,
    validate_sample_weights,
)


def test_concurrency_and_uniqueness_exact_math():
    """Kiểm định tính chính xác toán học của Concurrency c_t và Average Uniqueness ū_i."""
    dates = pd.bdate_range("2023-01-02", periods=5, tz="America/New_York")
    # Sự kiện 1: [dates[0], dates[2]] -> phủ các thanh 0, 1, 2
    # Sự kiện 2: [dates[1], dates[3]] -> phủ các thanh 1, 2, 3
    # Thanh 4 không có sự kiện nào
    t1 = pd.Series([dates[2], dates[3]], index=[dates[0], dates[1]], name="t1")

    c_t = get_num_concurrent_events(close_index=dates, t1=t1)
    assert list(c_t.values) == [1, 2, 2, 1, 0]

    u_i = get_sample_uniqueness(t1=t1, num_co_events=c_t)
    # Sự kiện 1: mean(1/1, 1/2, 1/2) = 2/3
    # Sự kiện 2: mean(1/2, 1/2, 1/1) = 2/3
    assert u_i.iloc[0] == pytest.approx(2.0 / 3.0)
    assert u_i.iloc[1] == pytest.approx(2.0 / 3.0)
    assert float(u_i.mean()) == pytest.approx(2.0 / 3.0)


def test_return_attribution_weights():
    """Kiểm định sự kiện gắn với biến động giá lớn nhận trọng số return attribution cao hơn."""
    dates = pd.bdate_range("2023-01-02", periods=6, tz="America/New_York")
    # Phiên 0->1 tăng mạnh +10%, phiên 3->4 tăng nhẹ +1%
    close = pd.Series([100.0, 110.0, 110.0, 110.0, 111.1, 111.1], index=dates)
    t1 = pd.Series([dates[2], dates[5]], index=[dates[1], dates[4]], name="t1")

    c_t = get_num_concurrent_events(close_index=dates, t1=t1)
    w_ret = get_weights_by_return(
        t1=t1, num_co_events=c_t, close=close, normalize=True
    )

    assert len(w_ret) == 2
    assert float(w_ret.sum()) == pytest.approx(2.0)
    # Sự kiện đầu tiên bắt được nhịp tăng +10% nên trọng số phải lớn hơn nhiều sự kiện 2
    assert w_ret.iloc[0] > w_ret.iloc[1]


def test_time_decay_positive_and_negative_clf_last_w():
    """Kiểm định thuật toán suy giảm theo thời gian AFML Snippet 4.11."""
    dates = pd.bdate_range("2023-01-02", periods=4, tz="America/New_York")
    u_i = pd.Series([0.5, 0.5, 0.5, 0.5], index=dates)

    # 1. clf_last_w = 1.0 -> Không suy giảm
    d_none = get_time_decay(u_i, clf_last_w=1.0)
    assert np.allclose(d_none.values, [1.0, 1.0, 1.0, 1.0])

    # 2. clf_last_w = 0.5 -> Quan sát cuối = 1.0, quan sát đầu = 0.5 + 0.5*(0.5/2.0) = 0.625
    d_pos = get_time_decay(u_i, clf_last_w=0.5)
    assert d_pos.iloc[-1] == pytest.approx(1.0)
    assert d_pos.iloc[0] == pytest.approx(0.625)
    assert np.all(np.diff(d_pos.values) > 0)

    # 3. clf_last_w = -0.5 -> Nửa cũ bị triệt tiêu về 0, nửa mới tăng tuyến tính tới 1.0
    d_neg = get_time_decay(u_i, clf_last_w=-0.5)
    assert d_neg.iloc[0] == pytest.approx(0.0)
    assert d_neg.iloc[1] == pytest.approx(0.0)
    assert d_neg.iloc[2] == pytest.approx(0.5)
    assert d_neg.iloc[3] == pytest.approx(1.0)

    # 4. clf_last_w <= -1.0 -> Báo lỗi ValueError
    with pytest.raises(ValueError):
        get_time_decay(u_i, clf_last_w=-1.0)


def test_compute_sample_weights_end_to_end():
    """Kiểm định toàn bộ luồng Bước 5 bảo toàn timezone và chuẩn hóa tổng trọng số."""
    dates = pd.bdate_range("2023-01-02", periods=10, tz="America/New_York")
    close = pd.Series(
        [100.0, 102.0, 101.0, 104.0, 103.0, 107.0, 106.0, 109.0, 108.0, 112.0],
        index=dates,
    )
    labels_df = pd.DataFrame(
        {
            "t1": [dates[3], dates[5], dates[8]],
            "trgt": [0.015, 0.015, 0.015],
            "ret": [0.04, 0.058, 0.048],
            "bin": [1, 1, 1],
        },
        index=pd.DatetimeIndex([dates[0], dates[2], dates[5]], name="t0"),
    )

    weighted_df, num_co_events, stats = compute_sample_weights(
        close=close,
        labels_df=labels_df,
        clf_last_w=0.5,
        normalize=True,
    )

    assert str(weighted_df.index.tz) == "America/New_York"
    assert float(weighted_df["sample_weight"].sum()) == pytest.approx(3.0)
    assert 0.0 < stats["avg_uniqueness_rf_max_samples"] <= 1.0
    assert validate_sample_weights(weighted_df, num_co_events)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))