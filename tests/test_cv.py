from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv import (
    PurgedKFold,
    audit_purged_splits,
    compare_standard_vs_purged_cv,
    get_embargo_times,
    get_train_times,
    lock_oos_holdout_split,
    purged_cv_score,
)


@pytest.fixture
def synthetic_overlapping_events():
    """
    Khởi tạo chuỗi sự kiện có khoảng nhãn [t0, t1] chồng lấn nặng (horizon 20 phiên)
    và trải dài qua ranh giới 2022 -> 2023 để kiểm thử toàn bộ cơ chế Bước 9.
    """
    rng = np.random.default_rng(42)
    bar_dates = pd.bdate_range("2021-01-04", "2024-06-28", tz="America/New_York")

    # Lấy sự kiện mỗi 3 phiên giao dịch, mỗi sự kiện kéo dài 20 phiên -> ~6-7 sự kiện chồng lấn đồng thời
    event_positions = np.arange(0, len(bar_dates) - 25, 3)
    t0 = bar_dates[event_positions]
    t1 = pd.Series(bar_dates[event_positions + 20], index=t0, name="t1")

    n_samples = len(t0)
    X_vals = rng.normal(0, 1, size=(n_samples, 8))
    latent = 0.8 * X_vals[:, 0] - 0.7 * X_vals[:, 1] + rng.normal(0, 0.8, size=n_samples)

    y_vals = np.zeros(n_samples, dtype=int)
    y_vals[latent > 0.4] = 1
    y_vals[latent < -0.4] = -1
    y = pd.Series(y_vals, index=t0, name="bin")

    weights = pd.Series(rng.uniform(0.4, 1.8, size=n_samples), index=t0, name="sample_weight")
    X = pd.DataFrame(X_vals, index=t0, columns=[f"f_{i}" for i in range(8)])
    labels_df = pd.DataFrame({"t1": t1, "bin": y}, index=t0)
    weights_df = pd.DataFrame({"sample_weight": weights}, index=t0)

    return X, y, t1, weights, labels_df, weights_df, bar_dates


def test_get_train_times_three_overlap_conditions():
    """Kiểm tra hàm get_train_times loại bỏ đúng cả 3 điều kiện chồng lấn."""
    dates = pd.bdate_range("2022-01-03", periods=15, tz="America/New_York")
    # Khoảng test từ dates[5] đến dates[8]
    test_times = pd.Series([dates[8]], index=[dates[5]])

    t1 = pd.Series(
        [
            dates[4],   # 0: kết thúc trước test -> GIỮ
            dates[6],   # 1: kết thúc bên trong test (điều kiện 2) -> XÓA
            dates[7],   # 2: bắt đầu bên trong test (điều kiện 1) -> XÓA
            dates[10],  # 3: bao trùm toàn bộ test (điều kiện 3) -> XÓA
            dates[12],  # 4: bắt đầu sau test -> GIỮ
        ],
        index=[dates[1], dates[3], dates[6], dates[4], dates[9]],
    )

    clean_train = get_train_times(t1, test_times)
    assert list(clean_train.index) == [dates[1], dates[9]]


def test_get_embargo_times_minimum_bars():
    """Kiểm tra get_embargo_times áp dụng đúng bước max(pct_embargo, min_embargo_bars)."""
    dates = pd.bdate_range("2022-01-03", periods=100, tz="America/New_York")
    mbrg = get_embargo_times(dates, pct_embargo=0.01, min_embargo_bars=20)
    assert mbrg.loc[dates[0]] == dates[20]
    assert mbrg.loc[dates[79]] == dates[99]
    assert mbrg.loc[dates[95]] == dates[99]


def test_purged_kfold_audit_zero_leakage_and_embargo(synthetic_overlapping_events):
    """Kiểm tra PurgedKFold + Embargo vượt qua kiểm toán 0 vi phạm trên mọi fold."""
    X, y, t1, _, _, _, bar_dates = synthetic_overlapping_events
    pkf = PurgedKFold(
        n_splits=5,
        t1=t1,
        pct_embargo=0.015,
        min_embargo_bars=20,
        bar_index=bar_dates,
    )
    report = audit_purged_splits(X=X, t1=t1, cv_gen=pkf)
    assert report.passed is True
    assert report.total_overlap_violations == 0
    assert report.total_embargo_violations == 0
    assert report.effective_embargo_size >= 20
    assert len(report.folds) == 5


def test_lock_oos_holdout_split_2023_2025(synthetic_overlapping_events):
    """Kiểm tra khóa cứng tập test cuối (2023–2025) và purge các mẫu cuối 2022 vắt sang 2023."""
    X, _, _, _, labels_df, weights_df, _ = synthetic_overlapping_events
    dev_bundle, oos_bundle, summary = lock_oos_holdout_split(
        X=X,
        labels_df=labels_df,
        weights_df=weights_df,
        oos_start_date="2023-01-01",
    )

    cutoff = pd.Timestamp("2023-01-01", tz="America/New_York")
    assert summary.zero_boundary_overlap is True
    assert summary.boundary_purged_events > 0
    assert (dev_bundle["X"].index < cutoff).all()
    assert (dev_bundle["t1"] < cutoff).all()
    assert (oos_bundle["X"].index >= cutoff).all()
    assert summary.dev_events_kept + summary.boundary_purged_events + summary.oos_events_locked == len(X)


def test_purged_cv_score_respects_sample_weights_and_pipeline(synthetic_overlapping_events):
    """
    Kiểm tra purged_cv_score truyền sample_weight vào cả fit lẫn scoring
    và hoạt động chính xác với sklearn Pipeline để ngăn rò rỉ chuẩn hóa.
    """
    X, y, t1, weights, _, _, _ = synthetic_overlapping_events
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=300, random_state=42)),
        ]
    )

    scores_weighted = purged_cv_score(
        clf=pipe,
        X=X,
        y=y,
        sample_weight=weights,
        scoring="neg_log_loss",
        t1=t1,
        cv=4,
        pct_embargo=0.01,
        min_embargo_bars=10,
    )
    scores_uniform = purged_cv_score(
        clf=pipe,
        X=X,
        y=y,
        sample_weight=None,
        scoring="neg_log_loss",
        t1=t1,
        cv=4,
        pct_embargo=0.01,
        min_embargo_bars=10,
    )

    assert len(scores_weighted) == 4
    assert np.all(np.isfinite(scores_weighted))
    assert not np.allclose(scores_weighted, scores_uniform)


def test_standard_vs_purged_cv_comparison(synthetic_overlapping_events):
    """Xác minh Standard K-Fold dính chồng lấn nhãn trong khi PurgedKFold loại bỏ hoàn toàn."""
    X, y, t1, weights, _, _, bar_dates = synthetic_overlapping_events
    comp_df = compare_standard_vs_purged_cv(
        X=X,
        y=y,
        t1=t1,
        sample_weight=weights,
        k_values=[3, 6],
        pct_embargo=0.015,
        min_embargo_bars=20,
        bar_index=bar_dates,
    )
    assert len(comp_df) == 2
    assert (comp_df["std_kf_leaked_overlaps"] > 0).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))