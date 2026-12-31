from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audit import (
    LeakageFreePreprocessor,
    audit_drop_top_feature,
    audit_label_permutation_sharpe,
    audit_one_bar_feature_lag,
    audit_scaler_train_only_fit,
    audit_train_test_interval_overlap,
    run_full_leakage_audit,
)


@pytest.fixture
def synthetic_quant_environment():
    """
    Tạo môi trường dữ liệu giao dịch tổng hợp có kiểm soát (500 phiên):
    - X_clean: đặc trưng hợp lệ chỉ dùng thông tin <= t0, có tính tự tương quan theo thời gian.
    - y: nhãn Triple-Barrier liên kết nhân quả với lợi suất tương lai thực tế.
    """
    rng = np.random.default_rng(42)
    n_bars = 500
    dates = pd.bdate_range("2020-01-02", periods=n_bars, tz="America/New_York")

    # Tạo quá trình động lượng có nhiễu (persistent signal + noise)
    latent_alpha = np.zeros(n_bars)
    eps = rng.normal(0, 1.0, size=n_bars)
    for t in range(1, n_bars):
        latent_alpha[t] = 0.85 * latent_alpha[t - 1] + 0.5 * eps[t]

    # Lợi suất ngày tiếp theo chịu tác động nhẹ từ latent_alpha[t]
    daily_ret = 0.0025 * np.tanh(latent_alpha) + rng.normal(0, 0.012, size=n_bars)
    close = 100.0 * np.exp(np.cumsum(daily_ret))
    open_p = np.roll(close, 1)
    open_p[0] = 100.0
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0, 0.004, size=n_bars)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0, 0.004, size=n_bars)))
    vol = pd.Series(0.015, index=dates)

    bars_df = pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "vol_yang_zhang": vol},
        index=dates,
    )

    # Tạo 6 đặc trưng độc lập, cân bằng tầm quan trọng (không có feature nào độc tôn)
    X_daily = pd.DataFrame(
        {
            "feat_mom_1": latent_alpha + rng.normal(0, 0.7, size=n_bars),
            "feat_mom_2": pd.Series(latent_alpha).rolling(3).mean().bfill().to_numpy()
            + rng.normal(0, 0.7, size=n_bars),
            "feat_mom_3": pd.Series(latent_alpha).rolling(5).mean().bfill().to_numpy()
            + rng.normal(0, 0.7, size=n_bars),
            "feat_noise_1": rng.normal(0, 1.0, size=n_bars),
            "feat_noise_2": rng.normal(0, 1.0, size=n_bars),
            "feat_noise_3": rng.normal(0, 1.0, size=n_bars),
        },
        index=dates,
    )

    # Lấy mẫu sự kiện cách nhau 5 phiên, horizon t1 = t0 + 4 phiên
    event_locs = np.arange(10, n_bars - 10, 5)
    t0 = dates[event_locs]
    t1 = pd.Series(dates[event_locs + 4], index=t0)

    fwd_ret = close[event_locs + 4] / close[event_locs + 1] - 1.0
    y = pd.Series(np.where(fwd_ret > 0.003, 1, np.where(fwd_ret < -0.003, -1, 0)), index=t0)

    # Chia Train (70%) và Test (30%) có khoảng cách không chồng lấn [t0, t1]
    split_pos = int(len(t0) * 0.70)
    train_idx = t0[:split_pos]
    # Đảm bảo train_idx có t1 < test_idx[0]
    test_start_t0 = t0[split_pos + 2]
    train_idx = train_idx[t1.loc[train_idx] < test_start_t0]
    test_idx = t0[t0 >= test_start_t0]

    return {
        "bars_df": bars_df,
        "X_daily": X_daily,
        "X_train": X_daily.loc[train_idx],
        "y_train": y.loc[train_idx],
        "t1_train": t1.loc[train_idx],
        "X_test": X_daily.loc[test_idx],
        "y_test": y.loc[test_idx],
        "t1_test": t1.loc[test_idx],
        "trgt": vol,
    }


def test_1_label_permutation_sharpe_collapses_to_zero(synthetic_quant_environment):
    """Kiểm tra 1: Hoán vị nhãn huấn luyện thì Sharpe ngoài mẫu phải hội tụ về ≈ 0."""
    env = synthetic_quant_environment
    res = audit_label_permutation_sharpe(
        X_train=env["X_train"],
        y_train=env["y_train"],
        X_test=env["X_test"],
        t1_test=env["t1_test"],
        bars_df=env["bars_df"],
        trgt=env["trgt"],
        n_permutations=12,
        max_abs_perm_sharpe=0.60,
        max_p_value=0.25,
        random_state=42,
    )
    assert abs(res.metrics["permuted_mean_sharpe"]) < 0.60
    assert res.passed is True


def test_2_one_bar_feature_lag_detects_same_bar_leakage(synthetic_quant_environment):
    """
    Kiểm tra 2:
    - Với feature sạch: trễ thêm 1 bar không làm sụp đổ kết quả (PASS).
    - Với feature bị cài look-ahead bias tại đúng timestamp sự kiện:
      trễ 1 bar loại bỏ thông tin nhãn và làm hiệu suất sụp đổ (FAIL).
    """
    env = synthetic_quant_environment

    # Trường hợp A: Feature sạch
    res_clean = audit_one_bar_feature_lag(
        X_train=env["X_train"],
        y_train=env["y_train"],
        X_test=env["X_test"],
        t1_test=env["t1_test"],
        bars_df=env["bars_df"],
        X_full_daily_bars=env["X_daily"],
        trgt=env["trgt"],
        random_state=42,
    )
    assert res_clean.passed is True

    # Trường hợp B: Feature tại t0 tiết lộ nhãn được tính từ lợi suất tương lai.
    bars = env["bars_df"]
    leaky_values = pd.Series(0.0, index=bars.index)
    leaky_values.loc[env["X_train"].index] = env["y_train"].astype(float) * 50.0
    leaky_values.loc[env["X_test"].index] = env["y_test"].astype(float) * 50.0
    X_daily_leaky = pd.DataFrame(
        np.repeat(leaky_values.to_numpy()[:, None], env["X_daily"].shape[1], axis=1),
        index=bars.index,
        columns=env["X_daily"].columns,
    )

    res_leaky = audit_one_bar_feature_lag(
        X_train=X_daily_leaky.loc[env["X_train"].index],
        y_train=env["y_train"],
        X_test=X_daily_leaky.loc[env["X_test"].index],
        t1_test=env["t1_test"],
        bars_df=bars,
        X_full_daily_bars=X_daily_leaky,
        trgt=env["trgt"],
        max_relative_sharpe_drop=0.50,
        random_state=42,
    )
    assert res_leaky.metrics["original_sharpe"] > res_leaky.metrics["lagged_1bar_sharpe"]
    assert res_leaky.passed is False


def test_3_top_feature_ablation_catches_single_leaky_feature(synthetic_quant_environment):
    """
    Kiểm tra 3: Bỏ feature quan trọng nhất. Nếu cài 1 cột giả mạo rò rỉ nhãn tương lai,
    khi bỏ cột đó hiệu suất sập và cột đó chiếm tỷ trọng importance áp đảo -> FAIL.
    """
    env = synthetic_quant_environment
    X_tr_bad = env["X_train"].copy()
    X_te_bad = env["X_test"].copy()

    # Cài 1 feature rò rỉ duy nhất cực mạnh
    X_tr_bad["sus_future_proxy"] = env["y_train"].astype(float) * 10.0
    X_te_bad["sus_future_proxy"] = env["y_test"].astype(float) * 10.0

    res_bad = audit_drop_top_feature(
        X_train=X_tr_bad,
        y_train=env["y_train"],
        X_test=X_te_bad,
        t1_test=env["t1_test"],
        bars_df=env["bars_df"],
        trgt=env["trgt"],
        max_single_feature_sharpe_drop=0.40,
        max_top1_importance_share=0.40,
        random_state=42,
    )
    assert res_bad.metrics["top_feature_dropped"] == "sus_future_proxy"
    assert res_bad.passed is False


def test_4_train_test_interval_overlap_detection():
    """Kiểm tra 4: Phát hiện chính xác chồng lấn [t0, t1] giữa Train và Test."""
    dates = pd.bdate_range("2022-01-03", periods=20, tz="America/New_York")

    t0_train = pd.DatetimeIndex([dates[0], dates[5]])
    t1_train_clean = pd.Series([dates[3], dates[8]], index=t0_train)

    t0_test = pd.DatetimeIndex([dates[10], dates[14]])
    t1_test = pd.Series([dates[13], dates[18]], index=t0_test)

    # Không chồng lấn -> PASS
    res_pass = audit_train_test_interval_overlap(t0_train, t1_train_clean, t0_test, t1_test)
    assert res_pass.passed is True
    assert res_pass.metrics["overlapping_pair_count"] == 0

    # Cố tình để mẫu train thứ 2 kéo dài t1 sang dates[11] (chồng vào dates[10] của test) -> FAIL
    t1_train_overlap = pd.Series([dates[3], dates[11]], index=t0_train)
    res_fail = audit_train_test_interval_overlap(t0_train, t1_train_overlap, t0_test, t1_test)
    assert res_fail.passed is False
    assert res_fail.metrics["overlapping_pair_count"] == 1


def test_5_scaler_train_only_fit_and_oos_perturbation_invariance(synthetic_quant_environment):
    """
    Kiểm tra 5:
    - Scaler fit trên Train: bất biến trước nhiễu ở nửa sau X_test (PASS).
    - Scaler fit sai trên toàn bộ X_train + X_test hoặc refit trên X_test: bị bắt ngay (FAIL).
    """
    env = synthetic_quant_environment
    X_tr, y_tr, X_te = env["X_train"], env["y_train"], env["X_test"]

    # Trường hợp A: Chuẩn hóa đúng chuẩn chỉ fit trên Train
    prep = LeakageFreePreprocessor(StandardScaler()).fit(X_tr)
    clf = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42)
    clf.fit(prep.transform(X_tr), y_tr)

    class CleanWrapper:
        def __init__(self, p, m):
            self.preprocessor = p
            self.model = m

        def predict_proba(self, df):
            return self.model.predict_proba(self.preprocessor.transform(df))

    clean_model = CleanWrapper(prep, clf)
    res_clean = audit_scaler_train_only_fit(clean_model, X_train=X_tr, X_test=X_te)
    assert res_clean.passed is True
    assert res_clean.metrics["oos_perturbation_max_drift"] == pytest.approx(0.0)

    # Trường hợp B: Lỗi rò rỉ phổ biến — refit scaler trên dữ liệu suy luận (test leakage)
    class LeakyRefitWrapper:
        def __init__(self, m):
            self.model = m

        def predict_proba(self, df):
            leaky_scaler = StandardScaler().fit(df)  # LỖI: fit lại trên tập test!
            scaled = pd.DataFrame(
                leaky_scaler.transform(df),
                index=df.index,
                columns=df.columns,
            )
            return self.model.predict_proba(scaled)

    leaky_model = LeakyRefitWrapper(clf)
    res_leaky = audit_scaler_train_only_fit(leaky_model, X_train=X_tr, X_test=X_te)
    assert res_leaky.passed is False
    assert res_leaky.metrics["oos_perturbation_max_drift"] > 1e-6


def test_end_to_end_full_leakage_audit_pipeline(synthetic_quant_environment):
    """Kiểm tra chạy tổng hợp toàn bộ 5 bài kiểm toán qua run_full_leakage_audit."""
    env = synthetic_quant_environment
    report = run_full_leakage_audit(
        X_train=env["X_train"],
        y_train=env["y_train"],
        t1_train=env["t1_train"],
        X_test=env["X_test"],
        t1_test=env["t1_test"],
        bars_df=env["bars_df"],
        trgt=env["trgt"],
        X_full_daily_bars=env["X_daily"],
        audit_cfg={"n_permutations": 8, "max_abs_perm_sharpe": 0.65, "max_p_value": 0.30},
        random_state=42,
    )
    assert report["n_checks_total"] == 5
    assert set(report["checks"].keys()) == {
        "1_label_permutation_sharpe_zero",
        "2_one_bar_feature_lag_stability",
        "3_top1_feature_ablation",
        "4_zero_train_test_interval_overlap",
        "5_scaler_fit_on_train_only",
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))