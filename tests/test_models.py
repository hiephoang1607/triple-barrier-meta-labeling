from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import (
    MetaLabelingSystem,
    PrimaryEnsembleClassifier,
    PurgedKFold,
    avg_active_signals,
    build_primary_rf,
    build_primary_xgb,
    build_meta_features,
    compute_bet_size_from_prob,
    derive_meta_labels,
    evaluate_primary_vs_meta,
    evaluate_primary_predictions,
    get_meta_bet_signals,
    generate_meta_oof_predictions,
    generate_oof_predictions,
    optimize_meta_threshold,
    predict_high_recall_side,
    purged_random_search,
)

from src.models import _fold_feature_view, get_meta_bet_signals

def test_fold_feature_view_selects_fold_specific_columns():
    idx = pd.bdate_range("2022-01-03", periods=6, tz="America/New_York")
    X = pd.DataFrame(np.ones((6, 4)), index=idx, columns=["a", "b", "c", "primary_prob_1"])
    fs = [
        {"test_start": str(idx[0]), "test_end": str(idx[2]), "selected_features": ["a"]},
        {"test_start": str(idx[3]), "test_end": str(idx[5]), "selected_features": ["b", "c"]},
    ]
    assert list(_fold_feature_view(X, np.array([0, 1, 2]), fs).columns) == ["a", "primary_prob_1"]
    assert list(_fold_feature_view(X, np.array([3, 4, 5]), fs).columns) == ["b", "c", "primary_prob_1"]
    # Biên fold lệch 1 mẫu (Meta ít mẫu hơn) vẫn khớp đúng fold; khoảng ngoài mọi fold -> lỗi
    assert list(_fold_feature_view(X, np.array([1, 2]), fs).columns) == ["a", "primary_prob_1"]
    X2 = X.copy()
    X2.index = X2.index + pd.Timedelta(days=30)
    with pytest.raises(ValueError):
        _fold_feature_view(X2, np.array([0, 1, 2]), fs)


@pytest.fixture
def synthetic_ml_dataset():
    """Tạo bộ dữ liệu mẫu mô phỏng đầu ra từ Bước 4, 5, 7 với múi giờ America/New_York."""
    rng = np.random.default_rng(42)
    n_samples = 180
    dates = pd.bdate_range("2020-01-02", periods=n_samples * 3, tz="America/New_York")

    # Lấy 180 sự kiện cách nhau ~2-3 phiên, mỗi sự kiện kéo dài 10 phiên -> có chồng lấn [t0, t1]
    event_positions = np.arange(0, n_samples * 2, 2)
    t0 = dates[event_positions]
    t1 = pd.Series(dates[event_positions + 10], index=t0, name="t1")

    # Tạo 15 đặc trưng có tín hiệu thật + nhiễu
    X_data = rng.normal(0, 1, size=(n_samples, 15))
    signal = 0.9 * X_data[:, 0] - 0.8 * X_data[:, 1] + rng.normal(0, 0.7, size=n_samples)

    y_vals = np.zeros(n_samples, dtype=int)
    y_vals[signal > 0.45] = 1
    y_vals[signal < -0.45] = -1
    y = pd.Series(y_vals, index=t0, name="bin")

    weights = pd.Series(rng.uniform(0.5, 1.5, size=n_samples), index=t0, name="sample_weight")
    X = pd.DataFrame(X_data, index=t0, columns=[f"feat_{i}" for i in range(15)])
    return X, y, t1, weights


def test_purged_kfold_no_overlap_and_embargo(synthetic_ml_dataset):
    """Kiểm tra PurgedKFold loại bỏ hoàn toàn chồng lấn [t0, t1] và áp dụng đúng vùng embargo."""
    X, y, t1, _ = synthetic_ml_dataset
    embargo_bars = 5
    pkf = PurgedKFold(n_splits=4, t1=t1, pct_embargo=0.0, min_embargo_bars=embargo_bars)

    for tr_idx, val_idx in pkf.split(X, y):
        assert len(np.intersect1d(tr_idx, val_idx)) == 0

        val_t0_min = X.index[val_idx[0]]
        val_t1_max = t1.iloc[val_idx].max()

        # Kiểm tra không có mẫu train nào có [t0, t1] giao với [val_t0_min, val_t1_max]
        tr_t0 = X.index[tr_idx]
        tr_t1 = t1.iloc[tr_idx]
        has_overlap = ((tr_t0 <= val_t1_max) & (tr_t1 >= val_t0_min)).any()
        assert not has_overlap, "Phát hiện rò rỉ dữ liệu: mẫu train có [t0, t1] chồng lên fold test!"

        # Kiểm tra vùng embargo ngay sau fold test không xuất hiện trong train
        embargo_range = np.arange(val_idx[-1] + 1, min(len(X), val_idx[-1] + 1 + embargo_bars))
        assert len(np.intersect1d(tr_idx, embargo_range)) == 0


def test_primary_rf_hyperparameters_and_avg_uniqueness(synthetic_ml_dataset):
    """Kiểm tra RF sử dụng max_samples=avgU, class_weight='balanced_subsample' và min_weight_fraction_leaf."""
    X, y, _, weights = synthetic_ml_dataset
    avg_u = 0.42
    rf = build_primary_rf(
        avg_uniqueness=avg_u,
        n_estimators=50,
        max_features="sqrt",
        min_weight_fraction_leaf=0.05,
        random_state=42,
    )
    assert rf.max_samples == pytest.approx(avg_u)
    assert rf.class_weight == "balanced_subsample"
    assert rf.min_weight_fraction_leaf == pytest.approx(0.05)

    rf.fit(X.to_numpy(), y.to_numpy(), sample_weight=weights.to_numpy())
    proba = rf.predict_proba(X.iloc[:10].to_numpy())
    assert proba.shape == (10, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_primary_xgb_early_stopping_and_conservative_depth(synthetic_ml_dataset):
    """Kiểm tra XGBoost cấu hình depth 3-4, lr ~0.02 và dừng sớm trên validation đã purge."""
    X, y, _, weights = synthetic_ml_dataset
    y_enc = y.map({-1: 0, 0: 1, 1: 2}).to_numpy()

    xgb = build_primary_xgb(
        n_classes=3,
        n_estimators=200,
        max_depth=3,
        learning_rate=0.02,
        early_stopping_rounds=10,
        random_state=42,
    )
    assert xgb.max_depth == 3
    assert xgb.learning_rate == pytest.approx(0.02)

    xgb.fit(
        X.iloc[:120].to_numpy(),
        y_enc[:120],
        sample_weight=weights.iloc[:120].to_numpy(),
        eval_set=[(X.iloc[140:].to_numpy(), y_enc[140:])],
        verbose=False,
    )
    assert hasattr(xgb, "best_iteration")
    assert xgb.best_iteration < 200


def test_high_recall_side_decision_rule():
    """Kiểm tra ngưỡng quyết định ưu tiên Recall cao bắt được các tín hiệu biên cho Meta-Model."""
    idx = pd.date_range("2022-01-01", periods=3, freq="D")
    proba_df = pd.DataFrame(
        {
            "prob_-1": [0.15, 0.36, 0.25],
            "prob_0": [0.47, 0.44, 0.52],  # Lớp 0 lớn nhất theo argmax, nhưng prob_1/prob_-1 > 0.32
            "prob_1": [0.38, 0.20, 0.23],
        },
        index=idx,
    )
    sides = predict_high_recall_side(proba_df, recall_threshold=0.32)
    assert list(sides) == [1, -1, 0]


def test_purged_random_search_and_oof_generation(synthetic_ml_dataset):
    """Kiểm tra toàn bộ luồng Random Search theo Log-Loss và sinh OOF probabilities sạch."""
    X, y, t1, weights = synthetic_ml_dataset

    tune_res = purged_random_search(
        X=X,
        y=y,
        t1=t1,
        sample_weights=weights,
        model_type="rf",
        avg_uniqueness=0.45,
        n_iter=3,
        n_splits=3,
        pct_embargo=0.02,
        min_embargo_bars=3,
        max_selected_features=10,
        random_state=42,
    )
    assert np.isfinite(tune_res.best_cv_log_loss)
    assert tune_res.best_cv_log_loss > 0.0

    oof_df = generate_oof_predictions(
        X=X,
        y=y,
        t1=t1,
        sample_weights=weights,
        avg_uniqueness=0.45,
        model_family="ensemble",
        rf_params=tune_res.best_params,
        xgb_params={"n_estimators": 80, "max_depth": 3, "learning_rate": 0.03, "early_stopping_rounds": 10},
        n_splits=3,
        pct_embargo=0.02,
        min_embargo_bars=3,
        max_selected_features=10,
        recall_threshold=0.30,
        random_state=42,
    )

    assert len(oof_df) == len(X)
    assert oof_df.index.tz == X.index.tz
    prob_cols = ["prob_-1", "prob_0", "prob_1"]
    assert not oof_df[prob_cols].isna().any().any()
    assert np.allclose(oof_df[prob_cols].sum(axis=1), 1.0)

    metrics = evaluate_primary_predictions(oof_df, sample_weights=weights, min_target_recall=0.50)
    assert metrics["oof_log_loss"] > 0.0
    assert 0.0 <= metrics["directional_recall"] <= 1.0

    clf = PrimaryEnsembleClassifier(
        avg_uniqueness=0.45,
        model_family="ensemble",
        rf_params=tune_res.best_params,
        xgb_params={"n_estimators": 80, "max_depth": 3, "learning_rate": 0.03, "early_stopping_rounds": 10},
        max_selected_features=10,
        recall_threshold=0.30,
    )
    clf.fit(X, y, t1=t1, sample_weights=weights)
    oos_sides = clf.predict_side(X.iloc[:5])
    assert set(oos_sides.unique()).issubset({-1, 0, 1})


def test_meta_labeling_features_and_bet_signals():
    dates = pd.bdate_range("2023-01-02", periods=10, tz="America/New_York")
    close = pd.Series(
        [100.0, 99.0, 97.0, 94.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0],
        index=dates,
    )
    primary_side = pd.Series([-1, 1], index=dates[:2])
    trgt = pd.Series(0.02, index=dates)

    meta_labels = derive_meta_labels(
        close=close,
        primary_side=primary_side,
        trgt=trgt,
        vertical_days=5,
    )
    assert list(meta_labels["meta_label"]) == [1, 0]

    X_base = pd.DataFrame({"feat_1": [0.1, 0.2]}, index=dates[:2])
    primary_proba = pd.DataFrame(
        {
            "prob_-1": [0.7, 0.1],
            "prob_0": [0.2, 0.1],
            "prob_1": [0.1, 0.8],
        },
        index=dates[:2],
    )
    X_meta = build_meta_features(X_base, primary_proba, primary_side)
    assert list(X_meta["primary_chosen_prob"]) == pytest.approx([0.7, 0.8])

    sizes = compute_bet_size_from_prob(
        prob=np.array([0.8, 0.7, 0.4]),
        side=np.array([-1, 1, 1]),
        prob_threshold=0.6,
    )
    assert sizes[0] < 0.0
    assert sizes[1] > 0.0
    assert sizes[2] == 0.0

    signals = get_meta_bet_signals(
        meta_prob=pd.Series([0.8, 0.7], index=dates[:2]),
        primary_side=primary_side,
        t1=meta_labels["t1"],
        prob_threshold=0.6,
        average_active=False,
    )
    assert signals["bet_signal"].iloc[0] < 0.0
    assert signals["bet_signal"].iloc[1] > 0.0

    active_idx = dates[:2]
    active_signals = pd.Series([1.0, -1.0], index=active_idx)
    active_t1 = pd.Series([dates[2], dates[2]], index=active_idx)
    averaged = avg_active_signals(active_signals, active_t1)
    assert list(averaged) == pytest.approx([1.0, 0.0])


def test_meta_threshold_evaluation_and_classifier():
    idx = pd.bdate_range("2022-01-03", periods=20, tz="America/New_York")
    y_meta = pd.Series([1] * 10 + [0] * 10, index=idx)
    meta_prob = pd.Series([0.9] * 10 + [0.1] * 10, index=idx)

    threshold_result = optimize_meta_threshold(
        y_true=y_meta,
        meta_prob=meta_prob,
        min_threshold=0.5,
        max_threshold=0.9,
        n_grid=5,
    )
    assert threshold_result["best_val_score"] == pytest.approx(1.0)

    evaluation = evaluate_primary_vs_meta(
        y_meta_true=y_meta,
        primary_chosen_prob=pd.Series(0.55, index=idx),
        meta_prob=meta_prob,
        threshold=0.5,
    )
    assert evaluation["n_candidate_trades"] == 20
    assert evaluation["primary_plus_meta"]["precision"] == pytest.approx(1.0)

    rng = np.random.default_rng(7)
    train_idx = pd.bdate_range("2020-01-02", periods=100, tz="America/New_York")
    X_meta = pd.DataFrame(rng.normal(size=(100, 4)), index=train_idx)
    y_values = (X_meta[0] > 0.0).astype(int)
    t1 = pd.Series(train_idx + pd.offsets.BDay(4), index=train_idx)
    weights = pd.Series(1.0, index=train_idx)

    model = MetaLabelingSystem(
        xgb_params={"n_estimators": 20, "early_stopping_rounds": 5},
        max_selected_features=3,
        random_state=7,
    ).fit(X_meta, y_values, t1=t1, sample_weights=weights)
    probabilities = model.predict_proba(X_meta.iloc[:8])
    assert probabilities.shape == (8, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    oof = generate_meta_oof_predictions(
        X_meta=X_meta,
        y_meta=y_values,
        t1=t1,
        sample_weights=weights,
        xgb_params={"n_estimators": 20, "early_stopping_rounds": 5},
        n_splits=3,
        pct_embargo=0.01,
        min_embargo_bars=2,
        max_selected_features=3,
        random_state=11,
    )
    valid_oof = oof["cv_fold"] >= 0
    assert valid_oof.any()
    assert oof.loc[valid_oof, "meta_prob"].between(0.0, 1.0).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))