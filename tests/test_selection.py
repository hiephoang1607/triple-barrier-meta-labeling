from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cv import PurgedKFold
from src.selection import (
    cluster_features_onc,
    compute_feature_distance_matrix,
    pre_filter_features,
    run_feature_selection_pipeline,
    split_train_test_purged,
    validate_feature_selection,
)


def _make_synthetic_event_dataset(n_events: int = 160, n_features: int = 80, seed: int = 42):
    """Tạo dữ liệu sự kiện giả lập trải dài từ 2020 đến 2024 (có cả Train & OOS 2023-2024),

    bao gồm các cụm đặc trưng tương quan, nhiễu hằng số, nhiễu NaN và tín hiệu thật.
    """
    rng = np.random.default_rng(seed)
    t0_idx = pd.bdate_range("2020-01-06", periods=n_events, freq="7B", tz="America/New_York")
    t1_idx = t0_idx + pd.Timedelta(days=14)

    # 3 nhân tố ẩn tạo tín hiệu thật cho nhãn y ∈ {-1, 0, 1}
    z1 = rng.normal(0.0, 1.0, size=n_events)
    z2 = rng.normal(0.0, 1.0, size=n_events)
    z3 = rng.normal(0.0, 1.0, size=n_events)
    score = 1.4 * z1 - 1.1 * z2 + 0.9 * z3 + rng.normal(0.0, 0.6, size=n_events)
    y_bin = np.where(score > 0.6, 1, np.where(score < -0.6, -1, 0))

    data = {
        "t1": t1_idx,
        "trgt": np.full(n_events, 0.015),
        "ret": score * 0.01,
        "bin": y_bin,
        "avg_uniqueness": np.full(n_events, 0.45),
        "sample_weight": rng.uniform(0.5, 1.5, size=n_events),
    }

    # Tạo 80 features:
    # - 15 feature bám theo z1 (cụm 1)
    # - 15 feature bám theo z2 (cụm 2)
    # - 15 feature bám theo z3 (cụm 3)
    # - 30 feature nhiễu ngẫu nhiên
    # - 3 feature hằng số + 2 feature nhiều NaN
    for i in range(n_features):
        if i < 15:
            data[f"feat_sig1_{i}"] = z1 + rng.normal(0.0, 0.25, size=n_events)
        elif i < 30:
            data[f"feat_sig2_{i}"] = z2 + rng.normal(0.0, 0.25, size=n_events)
        elif i < 45:
            data[f"feat_sig3_{i}"] = z3 + rng.normal(0.0, 0.25, size=n_events)
        elif i < 75:
            data[f"feat_noise_{i}"] = rng.normal(0.0, 1.0, size=n_events)
        elif i < 78:
            data[f"feat_const_{i}"] = np.ones(n_events) * 7.0
        else:
            col = rng.normal(0.0, 1.0, size=n_events)
            col[: int(0.3 * n_events)] = np.nan
            data[f"feat_nan_{i}"] = col

    df = pd.DataFrame(data, index=t0_idx)
    df.index.name = "t0"
    feat_cols = [c for c in df.columns if c.startswith("feat_")]
    return df, feat_cols


def test_purged_kfold_no_overlap_and_embargo():
    """Kiểm định PurgedKFold loại bỏ triệt để chồng lấn [t0, t1] và áp dụng Embargo."""
    t0 = pd.bdate_range("2022-01-03", periods=50, tz="America/New_York")
    # Mỗi sự kiện kéo dài 5 phiên giao dịch -> chồng lấn mạnh
    t1_vals = [t0[min(i + 5, 49)] for i in range(50)]
    t1 = pd.Series(t1_vals, index=t0)
    X = pd.DataFrame({"f1": np.arange(50, dtype=float)}, index=t0)
    y = pd.Series(np.tile([0, 1], 25), index=t0)

    pkf = PurgedKFold(n_splits=5, t1=t1, pct_embargo=0.04, min_embargo_bars=3)

    for trn_idx, val_idx in pkf.split(X, y):
        val_t0_min = t0[val_idx].min()
        val_t1_max = t1.iloc[val_idx].max()

        trn_before = trn_idx[trn_idx < val_idx[0]]
        trn_after = trn_idx[trn_idx > val_idx[-1]]

        # Train trước validation không được có t1 >= val_t0_min
        if len(trn_before) > 0:
            assert (t1.iloc[trn_before] < val_t0_min).all()

        # Train sau validation phải nằm sau val_t1_max + embargo
        if len(trn_after) > 0:
            assert (t0[trn_after] > val_t1_max).all()


def test_split_train_test_purges_boundary_leakage():
    """Kiểm định tách Train/Test tại 2022-12-31 loại bỏ mẫu Train có t1 tràn sang 2023."""
    df, _ = _make_synthetic_event_dataset(n_events=160, n_features=30)
    train_df, test_df = split_train_test_purged(df, train_end_date="2022-12-31")

    assert len(train_df) > 0
    assert len(test_df) > 0
    assert train_df["t1"].max() < test_df.index.min()


def test_pre_filter_and_onc_clustering():
    """Kiểm định lọc hằng số/NaN và phân cụm ONC trên ma trận khoảng cách hybrid."""
    df, feat_cols = _make_synthetic_event_dataset(n_events=120, n_features=80)
    X_raw = df[feat_cols]

    kept, audit = pre_filter_features(X_raw, max_nan_ratio=0.05)
    assert len(audit["dropped_constant"]) == 3
    assert len(audit["dropped_high_nan"]) == 2
    assert len(kept) == 75

    X_clean = X_raw[kept]
    dist_df = compute_feature_distance_matrix(X_clean, metric="hybrid")
    assert dist_df.shape == (75, 75)
    assert np.allclose(np.diag(dist_df.to_numpy()), 0.0)

    _, clusters, silh = cluster_features_onc(
        dist_df=dist_df,
        max_num_clusters=15,
        n_init=5,
        random_state=42,
    )
    assert len(clusters) >= 2
    assert sum(len(v) for v in clusters.values()) == 75
    assert len(silh) == 75


def test_end_to_end_selection_20_to_60_and_zero_test_leakage():
    """Kiểm định toàn bộ Bước 7 chọn ra đúng 20-60 features và KHÔNG bị ảnh hưởng

    khi dữ liệu tương lai (OOS 2023-2025) thay đổi.
    """
    df_orig, feat_cols = _make_synthetic_event_dataset(n_events=160, n_features=80, seed=42)

    sel_cfg = {
        "train_end_date": "2022-12-31",
        "distance_metric": "hybrid",
        "max_num_clusters": 15,
        "onc_n_init": 4,
        "rf_n_estimators": 40,
        "sfi_n_estimators": 20,
        "min_features": 20,
        "max_features": 60,
        "target_features": 25,
        "max_per_cluster": 3,
        "random_state": 42,
    }
    cv_cfg = {"n_splits": 4, "pct_embargo": 0.02, "min_embargo_bars": 2}

    tr1, te1, sel1, report1 = run_feature_selection_pipeline(
        event_dataset_df=df_orig,
        feature_cols=feat_cols,
        sel_cfg=sel_cfg,
        cv_cfg=cv_cfg,
        max_samples_avg_u=0.45,
    )

    assert 20 <= len(sel1) <= 60
    assert len(sel1) == 25
    assert validate_feature_selection(tr1, te1, sel1, min_features=20, max_features=60)

    # Sửa đổi mạnh toàn bộ tập test OOS (> 2022-12-31) -> danh sách feature chọn lọc PHẢI giống hệt 100%
    df_mod = df_orig.copy()
    oos_mask = df_mod.index > pd.Timestamp("2022-12-31", tz="America/New_York")
    df_mod.loc[oos_mask, feat_cols] = 999.0
    df_mod.loc[oos_mask, "bin"] = -1

    _, _, sel2, _ = run_feature_selection_pipeline(
        event_dataset_df=df_mod,
        feature_cols=feat_cols,
        sel_cfg=sel_cfg,
        cv_cfg=cv_cfg,
        max_samples_avg_u=0.45,
    )

    assert sel1 == sel2

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))