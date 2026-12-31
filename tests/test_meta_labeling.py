from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import (
    MetaLabelingSystem,
    avg_active_signals,
    build_meta_features,
    compute_bet_size_from_prob,
    derive_meta_labels,
    discrete_signal,
    evaluate_primary_vs_meta,
    generate_meta_oof_predictions,
    get_meta_bet_signals,
    build_meta_training_weights,
    optimize_meta_threshold,
    optimize_meta_threshold_walkforward,
)

from src.labeling import add_vertical_barrier, get_bins, get_events

def test_size_mode_filter_gives_full_size_to_kept_trades():
    idx = pd.bdate_range("2022-01-03", periods=4, tz="America/New_York")
    t1 = pd.Series(idx[-1], index=idx)
    out = get_meta_bet_signals(
        meta_prob=pd.Series([0.52, 0.40, 0.53, 0.51], index=idx),
        primary_side=pd.Series([1, 1, -1, 1], index=idx),
        t1=t1, prob_threshold=0.515, step_size=0.05, size_mode="filter",
    )
    assert out["bet_signal"].tolist() == [1.0, 0.0, -1.0, 0.0]
    # Ngưỡng < 0.5: lệnh có p trong [ngưỡng, 0.5) vẫn phải được giữ với size đầy đủ
    out_low = get_meta_bet_signals(
        meta_prob=pd.Series([0.49, 0.40, 0.485, 0.47], index=idx),
        primary_side=pd.Series([1, 1, -1, 1], index=idx),
        t1=t1, prob_threshold=0.48, step_size=0.05, size_mode="filter",
    )
    assert out_low["bet_signal"].tolist() == [1.0, 0.0, -1.0, 0.0]


def test_derive_meta_labels_path_dependent_long_and_short():
    """
    Kiểm tra sinh nhãn Meta-Label {0, 1} theo hướng giao dịch của Primary:
    - Lệnh Long (+1) chạm PT trước -> meta_label = 1
    - Lệnh Long (+1) chạm SL trước -> meta_label = 0
    - Lệnh Short (-1) khi giá giảm chạm PT -> meta_label = 1
    - Tín hiệu primary_side == 0 (đứng ngoài) bị loại khỏi tập huấn luyện Meta.
    """
    dates = pd.bdate_range("2022-01-03", periods=15, tz="America/New_York")
    prices = np.array(
        [
            100.0, 102.0, 104.5, 101.0, 99.0,   # Event 0 (Long -> chạm PT +4.5% tại index 2)
            100.0, 98.5, 97.5, 103.0, 102.0,    # Event 5 (Long -> chạm SL -2.5% tại index 7)
            100.0, 98.0, 95.5, 96.0, 97.0,      # Event 10 (Short -> giảm -4.5%, chạm PT tại index 12)
        ]
    )
    close = pd.Series(prices, index=dates)
    trgt = pd.Series(0.02, index=dates)  # PT = +4%, SL = -2%

    primary_side = pd.Series(
        [1, 0, 1, -1],
        index=pd.DatetimeIndex([dates[0], dates[3], dates[5], dates[10]]),
    )

    meta_df = derive_meta_labels(
        close=close,
        primary_side=primary_side,
        trgt=trgt,
        pt_sl=[2.0, 1.0],
        vertical_days=4,
        min_ret=0.001,
    )

    assert len(meta_df) == 3
    assert dates[3] not in meta_df.index
    assert list(meta_df["meta_label"]) == [1, 0, 1]
    assert meta_df.loc[dates[0], "t1"] == dates[2]
    assert meta_df.loc[dates[5], "t1"] == dates[7]
    assert meta_df.loc[dates[10], "t1"] == dates[12]


def test_bet_sizing_afml_ch10_formula_and_discretization():
    """
    Kiểm tra công thức quy đổi xác suất -> bet size theo AFML Chương 10 (Snippet 10.1):
    z = (p - 0.5) / sqrt(p * (1 - p)), m = 2 * Phi(z) - 1, signal = side * m.
    """
    probs = pd.Series([0.50, 0.70, 0.85, 0.40])
    sides = pd.Series([1, 1, -1, 1])

    signals = compute_bet_size_from_prob(probs, sides, prob_threshold=0.50)

    # Tại p <= 0.50 -> bet size bằng 0
    assert signals[0] == pytest.approx(0.0)
    assert signals[3] == pytest.approx(0.0)

    # Kiểm tra giá trị giải tích tại p = 0.70 (Long) và p = 0.85 (Short)
    z_70 = (0.70 - 0.5) / np.sqrt(0.70 * 0.30)
    expected_70 = 1.0 * (2.0 * norm.cdf(z_70) - 1.0)
    assert signals[1] == pytest.approx(expected_70, rel=1e-6)

    z_85 = (0.85 - 0.5) / np.sqrt(0.85 * 0.15)
    expected_85 = -1.0 * (2.0 * norm.cdf(z_85) - 1.0)
    assert signals[2] == pytest.approx(expected_85, rel=1e-6)

    # Kiểm tra rời rạc hóa theo step_size = 0.10
    disc = discrete_signal(np.array([0.43, -0.67, 0.02]), step_size=0.10)
    assert np.allclose(disc, [0.40, -0.70, 0.00])


def test_avg_active_signals_concurrent_positions():
    """Kiểm tra trung bình hóa các tín hiệu đang mở đồng thời (AFML Mục 10.4)."""
    dates = pd.bdate_range("2022-01-03", periods=6, tz="America/New_York")
    # Lệnh 1 mở từ dates[0] đến dates[3] với tín hiệu +0.8
    # Lệnh 2 mở từ dates[1] đến dates[4] với tín hiệu +0.4
    # Tại dates[1], cả hai lệnh cùng mở -> trung bình = (0.8 + 0.4) / 2 = 0.6
    t0 = pd.DatetimeIndex([dates[0], dates[1]])
    t1 = pd.Series([dates[3], dates[4]], index=t0)
    sig = pd.Series([0.8, 0.4], index=t0)

    avg_sig = avg_active_signals(sig, t1=t1)
    assert avg_sig.loc[dates[0]] == pytest.approx(0.8)
    assert avg_sig.loc[dates[1]] == pytest.approx(0.6)


def test_threshold_optimization_and_evaluation_report():
    """Kiểm tra chọn ngưỡng trên validation (F1 & Sharpe) và báo cáo đối chiếu Primary vs Meta."""
    rng = np.random.default_rng(42)
    n = 120
    idx = pd.bdate_range("2021-01-04", periods=n, tz="America/New_York")

    # 50% tín hiệu Primary là thắng thật (meta_label=1), 50% là False Positive (meta_label=0)
    y_meta = pd.Series(rng.integers(0, 2, size=n), index=idx)
    # Meta probability phân tách rõ ràng giữa nhãn 1 và nhãn 0
    meta_prob = pd.Series(
        np.where(y_meta == 1, rng.uniform(0.62, 0.90, size=n), rng.uniform(0.20, 0.52, size=n)),
        index=idx,
    )
    trade_rets = pd.Series(
        np.where(y_meta == 1, rng.uniform(0.02, 0.05, size=n), rng.uniform(-0.03, -0.01, size=n)),
        index=idx,
    )
    prim_prob = pd.Series(rng.uniform(0.35, 0.65, size=n), index=idx)

    opt_f1 = optimize_meta_threshold(
        y_true=y_meta,
        meta_prob=meta_prob,
        trade_returns=trade_rets,
        metric="f1",
        min_threshold=0.45,
        max_threshold=0.75,
        n_grid=31,
    )
    assert 0.50 <= opt_f1["best_threshold"] <= 0.65

    opt_sharpe = optimize_meta_threshold(
        y_true=y_meta,
        meta_prob=meta_prob,
        trade_returns=trade_rets,
        metric="sharpe",
        min_threshold=0.45,
        max_threshold=0.75,
        n_grid=31,
    )
    assert 0.50 <= opt_sharpe["best_threshold"] <= 0.70

    report = evaluate_primary_vs_meta(
        y_meta_true=y_meta,
        primary_chosen_prob=prim_prob,
        meta_prob=meta_prob,
        threshold=opt_f1["best_threshold"],
        trade_returns=trade_rets,
    )
    assert report["primary_plus_meta"]["precision"] > report["primary_only"]["precision"]
    assert report["primary_plus_meta"]["f1_score"] > report["primary_only"]["f1_score"]
    assert report["improvements"]["false_positives_removed"] > 0


def test_end_to_end_meta_oof_and_system_inference():
    """Kiểm tra toàn bộ luồng OOF Meta-XGBoost -> Bet Sizing -> Suy luận OOS."""
    rng = np.random.default_rng(7)
    n = 140
    bar_dates = pd.bdate_range("2020-01-02", periods=n * 3, tz="America/New_York")
    t0 = bar_dates[np.arange(0, n * 2, 2)]
    t1 = pd.Series(bar_dates[np.arange(0, n * 2, 2) + 8], index=t0)

    X_base = pd.DataFrame(rng.normal(0, 1, size=(n, 10)), index=t0, columns=[f"f_{i}" for i in range(10)])
    prim_proba = pd.DataFrame(
        {
            "prob_-1": rng.uniform(0.1, 0.4, size=n),
            "prob_0": rng.uniform(0.2, 0.4, size=n),
            "prob_1": rng.uniform(0.35, 0.7, size=n),
        },
        index=t0,
    )
    prim_side = pd.Series(np.where(rng.random(n) > 0.3, 1, -1), index=t0)

    X_meta = build_meta_features(X_base, prim_proba, prim_side)
    signal_score = 0.9 * X_meta["f_0"] + 1.2 * X_meta["primary_chosen_prob"] + rng.normal(0, 0.5, size=n)
    y_meta = pd.Series((signal_score > np.median(signal_score)).astype(int), index=t0)
    weights = pd.Series(rng.uniform(0.6, 1.4, size=n), index=t0)

    oof_df = generate_meta_oof_predictions(
        X_meta=X_meta,
        y_meta=y_meta,
        t1=t1,
        sample_weights=weights,
        xgb_params={"n_estimators": 60, "max_depth": 2, "learning_rate": 0.05, "early_stopping_rounds": 10},
        n_splits=4,
        pct_embargo=0.02,
        min_embargo_bars=3,
        max_selected_features=12,
        random_state=7,
    )
    assert not oof_df["meta_prob"].isna().any()

    sys_model = MetaLabelingSystem(
        xgb_params={"n_estimators": 60, "max_depth": 2, "learning_rate": 0.05, "early_stopping_rounds": 10},
        max_selected_features=12,
        prob_threshold=0.55,
        step_size=0.05,
        average_active=True,
    )
    sys_model.fit(X_meta, y_meta, t1=t1, sample_weights=weights)
    oos_sigs = sys_model.predict_signals(X_meta.iloc[:10], primary_side=prim_side.iloc[:10], t1=t1.iloc[:10])
    assert "bet_signal" in oos_sigs.columns
    assert (oos_sigs["bet_size"] >= 0.0).all() and (oos_sigs["bet_size"] <= 1.0).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))

def test_build_meta_training_weights_drops_ret_weight():
    """uniqueness_decay bỏ ret_weight: hai mẫu cùng uniqueness/decay phải có cùng trọng số."""
    idx = pd.bdate_range("2020-01-01", periods=4, tz="America/New_York")
    df_w = pd.DataFrame(
        {
            "avg_uniqueness": [0.5, 0.5, 0.25, 0.25],
            "time_decay": [1.0, 1.0, 1.0, 1.0],
            "ret_weight": [3.0, 0.2, 1.0, 1.0],
            "sample_weight": [1.5, 0.1, 0.25, 0.25],
        },
        index=idx,
    )
    w = build_meta_training_weights(df_w, idx, mode="uniqueness_decay")
    assert w.iloc[0] == pytest.approx(w.iloc[1])
    assert w.iloc[0] == pytest.approx(2.0 * w.iloc[2])
    assert w.mean() == pytest.approx(1.0)
    w_old = build_meta_training_weights(df_w, idx, mode="sample_weight")
    assert w_old.tolist() == df_w["sample_weight"].tolist()
    with pytest.raises(ValueError):
        build_meta_training_weights(df_w, idx, mode="bad")


def test_optimize_meta_threshold_walkforward_uses_only_past_folds():
    """Ngưỡng walk-forward chọn trên fold < k và có lọc lệnh khi meta có tín hiệu."""
    rng = np.random.default_rng(7)
    n = 500
    idx = pd.bdate_range("2015-01-01", periods=n, tz="America/New_York")
    y = pd.Series(rng.integers(0, 2, size=n), index=idx)
    prob = pd.Series(
        np.where(y == 1, rng.uniform(0.55, 0.85, size=n), rng.uniform(0.40, 0.70, size=n)),
        index=idx,
    )
    rets = pd.Series(np.where(y == 1, 0.03, -0.015), index=idx, dtype=float)
    folds = pd.Series(np.repeat(np.arange(5), n // 5), index=idx)
    res = optimize_meta_threshold_walkforward(
        y_true=y, meta_prob=prob, cv_fold=folds, trade_returns=rets,
        metric="sharpe", min_threshold=0.45, max_threshold=0.90, n_grid=91,
        min_train_folds=2,
    )
    assert res["selection"] == "walk_forward_median"
    assert [wf["fold"] for wf in res["walk_forward"]] == [2, 3, 4]
    assert 0.45 <= res["best_threshold"] <= 0.90
    assert (prob >= res["best_threshold"]).sum() < n
    for wf in res["walk_forward"]:
        assert wf["n_kept"] < wf["n_fold"]
        assert wf["precision_kept"] > wf["precision_all"]


def test_meta_bet_signals_ignore_rejected_and_keep_own_side():
    """Hồi quy: lệnh bị meta loại không được giao dịch, lệnh được giữ không bị kéo về 0
    hay đảo chiều do trung bình với lệnh bị loại / lệnh ngược chiều."""
    from src.models import get_meta_bet_signals

    dates = pd.bdate_range("2022-01-03", periods=10, tz="America/New_York")
    t0 = pd.DatetimeIndex([dates[0], dates[1], dates[2], dates[3]])
    t1 = pd.Series([dates[6], dates[6], dates[6], dates[6]], index=t0)
    side = pd.Series([1, -1, 1, -1], index=t0)
    # Lệnh 0 và 1 được giữ (p cao), lệnh 2 và 3 bị loại (p thấp)
    prob = pd.Series([0.80, 0.60, 0.40, 0.45], index=t0)

    out = get_meta_bet_signals(
        meta_prob=prob, primary_side=side, t1=t1,
        prob_threshold=0.55, step_size=0.05, average_active=True,
    )
    # Lệnh bị loại -> 0
    assert (out.loc[t0[2:], "bet_signal"] == 0.0).all()
    # Lệnh được giữ -> khác 0 và cùng chiều với primary
    kept = out.loc[t0[:2]]
    assert (kept["bet_signal"] != 0.0).all()
    assert (np.sign(kept["bet_signal"]) == side.loc[t0[:2]]).all()
    # Lệnh short thứ 2 dùng trung bình |size| của 2 lệnh được giữ, không phải trung bình có dấu
    expected = (kept["raw_bet_size"].iloc[0] + kept["raw_bet_size"].iloc[1]) / 2.0
    assert kept["avg_active_signal"].iloc[1] == pytest.approx(-expected)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))