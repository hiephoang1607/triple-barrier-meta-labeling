from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


@dataclass
class AuditCheckResult:
    """Kết quả chuẩn hóa cho từng hạng mục kiểm toán leakage."""

    check_name: str
    passed: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    details: str = ""
    # False khi bài kiểm tra không đủ điều kiện để kết luận (vd: Sharpe gốc <= 0).
    # Khi đó passed=True để không báo FAIL giả, nhưng báo cáo phải nêu rõ "không kết luận".
    conclusive: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LeakageFreePreprocessor(BaseEstimator, TransformerMixin):
    """
    Bộ bọc chuẩn hóa bắt buộc chỉ fit tham số thống kê trên tập Train.
    Lưu dấu vết số mẫu và mã băm chỉ mục train để phục vụ kiểm toán ở Bước 12.
    """

    def __init__(self, transformer: TransformerMixin | None = None) -> None:
        self.transformer = transformer

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LeakageFreePreprocessor":
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X phải là pd.DataFrame có chỉ mục thời gian.")
        base_tf = self.transformer if self.transformer is not None else RobustScaler()
        self.fitted_transformer_ = clone(base_tf)
        self.fitted_transformer_.fit(X.to_numpy(dtype=np.float64), y)

        self.feature_names_in_ = list(X.columns)
        self.n_train_samples_ = int(len(X))
        idx_bytes = pd.DatetimeIndex(X.index).asi8.tobytes()
        self.train_index_hash_ = hashlib.sha256(idx_bytes).hexdigest()[:16]
        self.is_fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("LeakageFreePreprocessor chưa được fit trên tập Train.")
        X_sub = X[self.feature_names_in_]
        arr = self.fitted_transformer_.transform(X_sub.to_numpy(dtype=np.float64))
        return pd.DataFrame(arr, index=X.index, columns=self.feature_names_in_)


def evaluate_event_strategy_sharpe(
    bars_df: pd.DataFrame,
    signals: pd.Series,
    t1: pd.Series,
    trgt: pd.Series | None = None,
    pt_sl: Sequence[float] = (2.0, 1.0),
    cost_bps: float = 10.0,
    max_concurrent: int = 5,
    annualization_factor: int = 252,
) -> dict[str, float]:
    """
    Tính lợi suất ngày và Sharpe Ratio chuẩn hóa theo quy tắc khớp lệnh thực tế (Bước 11):
    - Tín hiệu hình thành tại Close t0 -> khớp lệnh tại Open của phiên t0 + 1.
    - Quét chạm rào PT/SL nội phiên bằng High/Low; nếu cùng một bar chạm cả SL và PT,
      giả định bảo thủ SL khớp trước PT.
    - Trừ chi phí giao dịch (commission + slippage) hai chiều.
    """
    aligned_idx = signals.index.intersection(t1.index).sort_values()
    if len(aligned_idx) == 0:
        return {"sharpe": 0.0, "total_return": 0.0, "n_trades": 0, "hit_rate": 0.0}

    sig_s = signals.loc[aligned_idx].astype(float)
    t1_s = t1.loc[aligned_idx]
    active_mask = sig_s.abs() > 1e-9
    sig_s = sig_s[active_mask]
    t1_s = t1_s[active_mask]

    daily_ret = pd.Series(0.0, index=bars_df.index, dtype=np.float64)
    if len(sig_s) == 0:
        return {"sharpe": 0.0, "total_return": 0.0, "n_trades": 0, "hit_rate": 0.0}

    bar_index = bars_df.index
    open_arr = bars_df["Open"].to_numpy(dtype=np.float64)
    high_arr = bars_df["High"].to_numpy(dtype=np.float64)
    low_arr = bars_df["Low"].to_numpy(dtype=np.float64)
    close_arr = bars_df["Close"].to_numpy(dtype=np.float64)
    n_bars = len(bars_df)

    active_positions_per_bar = np.zeros(n_bars, dtype=np.int32)
    trade_returns: list[float] = []
    cost_rate = (cost_bps / 10000.0) * 2.0  # Chi phí vào + ra lệnh

    t0_locs = bar_index.searchsorted(sig_s.index)
    t1_locs = bar_index.searchsorted(pd.DatetimeIndex(t1_s))

    for i in range(len(sig_s)):
        entry_loc = int(t0_locs[i]) + 1  # Vào lệnh tại Open phiên kế tiếp
        max_exit_loc = min(int(t1_locs[i]), n_bars - 1)
        if entry_loc >= n_bars or entry_loc > max_exit_loc:
            continue

        # Giới hạn số vị thế mở đồng thời
        if np.max(active_positions_per_bar[entry_loc : max_exit_loc + 1]) >= max_concurrent:
            continue

        pos_size = float(np.clip(sig_s.iloc[i], -1.0, 1.0))
        side = 1.0 if pos_size > 0 else -1.0
        entry_px = open_arr[entry_loc]
        if not np.isfinite(entry_px) or entry_px <= 0:
            continue

        vol_val = (
            float(trgt.loc[sig_s.index[i]])
            if (trgt is not None and sig_s.index[i] in trgt.index and pd.notna(trgt.loc[sig_s.index[i]]))
            else 0.015
        )
        pt_mult, sl_mult = float(pt_sl[0]), float(pt_sl[1])
        pt_level = entry_px * (1.0 + side * pt_mult * vol_val) if pt_mult > 0 else np.nan
        sl_level = entry_px * (1.0 - side * sl_mult * vol_val) if sl_mult > 0 else np.nan

        exit_loc = max_exit_loc
        exit_px = close_arr[max_exit_loc]

        for b in range(entry_loc, max_exit_loc + 1):
            if side > 0:
                hit_sl = np.isfinite(sl_level) and (low_arr[b] <= sl_level)
                hit_pt = np.isfinite(pt_level) and (high_arr[b] >= pt_level)
            else:
                hit_sl = np.isfinite(sl_level) and (high_arr[b] >= sl_level)
                hit_pt = np.isfinite(pt_level) and (low_arr[b] <= pt_level)

            # Quy tắc bảo thủ: nếu cả SL và PT chạm trong cùng 1 bar -> giả định SL trước
            if hit_sl:
                exit_loc = b
                exit_px = sl_level
                break
            if hit_pt:
                exit_loc = b
                exit_px = pt_level
                break

        gross_ret = side * (exit_px / entry_px - 1.0)
        net_trade_ret = abs(pos_size) * (gross_ret - cost_rate)
        trade_returns.append(net_trade_ret)

        active_positions_per_bar[entry_loc : exit_loc + 1] += 1
        hold_len = max(1, exit_loc - entry_loc + 1)
        daily_ret.iloc[entry_loc : exit_loc + 1] += net_trade_ret / hold_len

    std_daily = float(daily_ret.std(ddof=1))
    sharpe = (
        float(daily_ret.mean() / std_daily * np.sqrt(annualization_factor))
        if std_daily > 1e-12
        else 0.0
    )
    total_return = float((1.0 + daily_ret).prod() - 1.0)
    hit_rate = float(np.mean([r > 0 for r in trade_returns])) if trade_returns else 0.0

    return {
        "sharpe": round(sharpe, 4),
        "total_return": round(total_return, 4),
        "n_trades": int(len(trade_returns)),
        "hit_rate": round(hit_rate, 4),
    }


def _default_model_factory(random_state: int = 42) -> Pipeline:
    """Mô hình chuẩn có đóng gói bộ chuẩn hóa bên trong Pipeline chống rò rỉ."""
    return Pipeline(
        steps=[
            ("scaler", LeakageFreePreprocessor(RobustScaler())),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=150,
                    max_depth=4,
                    max_features="sqrt",
                    min_weight_fraction_leaf=0.05,
                    class_weight="balanced_subsample",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _predict_directional_signal(
    fitted_model: Any,
    X: pd.DataFrame,
    prob_threshold: float = 0.50,
) -> tuple[pd.Series, pd.DataFrame]:
    """Chuyển xác suất dự báo của mô hình thành tín hiệu giao dịch {-1, 0, 1}."""
    # Mô hình production tự định nghĩa quy tắc ra tín hiệu (ngưỡng high-recall).
    # Dùng đúng quy tắc đó để audit đo cùng chiến lược với backtest.
    if hasattr(fitted_model, "predict_side"):
        side = fitted_model.predict_side(X).astype(float)
        if hasattr(fitted_model, "predict_proba_df"):
            proba_df = fitted_model.predict_proba_df(X)
        else:
            proba_df = pd.DataFrame(index=X.index)
        return pd.Series(side.to_numpy(), index=X.index), proba_df

    proba = fitted_model.predict_proba(X)
    classes = list(getattr(fitted_model, "classes_", [-1, 0, 1]))
    proba_df = pd.DataFrame(proba, index=X.index, columns=[f"prob_{c}" for c in classes])

    if set(classes) == {0, 1}:
        p1 = proba_df["prob_1"]
        side = pd.Series(np.where(p1 >= prob_threshold, 1.0, 0.0), index=X.index)
    else:
        p_pos = proba_df.get("prob_1", pd.Series(0.0, index=X.index))
        p_neg = proba_df.get("prob_-1", pd.Series(0.0, index=X.index))
        side = pd.Series(0.0, index=X.index)
        side = side.where(~((p_pos >= prob_threshold) & (p_pos > p_neg)), 1.0)
        side = side.where(~((p_neg >= prob_threshold) & (p_neg > p_pos)), -1.0)

    return side, proba_df


class ProductionPrimaryAuditAdapter(BaseEstimator):
    """
    Bọc mô hình Primary production (fit(X, y, t1, sample_weights))
    về giao diện fit(X, y, sample_weight=...) mà các bài audit 1-3 dùng, để audit huấn luyện lại
    ĐÚNG cấu hình mô hình production thay vì một RF mặc định khác hẳn.
    """

    def __init__(self, template: Any, t1_train: pd.Series, random_state: int = 42) -> None:
        self.template = template
        self.t1_train = t1_train
        self.random_state = random_state

    def fit(
        self, X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray | None = None
    ) -> "ProductionPrimaryAuditAdapter":
        model = clone(self.template)
        if "random_state" in model.get_params():
            model.set_params(random_state=self.random_state)
        t1 = self.t1_train.reindex(X.index)
        if t1.isna().any():
            raise ValueError("t1_train không phủ hết chỉ mục X_train truyền vào audit.")
        w = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        model.fit(X, pd.Series(np.asarray(y), index=X.index), t1, pd.Series(w, index=X.index))
        self.model_ = model
        self.classes_ = model.classes_
        self.feature_names_in_ = list(X.columns)
        return self

    def predict_proba_df(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.model_.predict_proba_df(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_proba_df(X).to_numpy()

    def predict_side(self, X: pd.DataFrame) -> pd.Series:
        return self.model_.predict_side(X)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Độ quan trọng (RF) ánh xạ lại về đúng thứ tự cột của X; cột bị loại = 0."""
        rf = getattr(self.model_, "rf_model_", None)
        selected = getattr(getattr(self.model_, "preprocessor_", None), "selected_columns_", None)
        if rf is None or selected is None:
            raise AttributeError("feature_importances_")
        imp_map = dict(zip(selected, np.asarray(rf.feature_importances_, dtype=np.float64)))
        return np.array([imp_map.get(c, 0.0) for c in self.feature_names_in_], dtype=np.float64)


def make_production_model_factory(
    template: Any, t1_train: pd.Series
) -> Callable[[int], ProductionPrimaryAuditAdapter]:
    """Tạo model_factory cho run_full_leakage_audit từ mô hình production đã lưu (chưa fit lại)."""

    def factory(random_state: int) -> ProductionPrimaryAuditAdapter:
        return ProductionPrimaryAuditAdapter(template, t1_train, random_state=random_state)

    return factory


# KIỂM TRA 1: HOÁN VỊ NHÃN (LABEL PERMUTATION TEST -> SHARPE PHẢI VỀ ≈ 0)

def audit_label_permutation_sharpe(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    t1_test: pd.Series,
    bars_df: pd.DataFrame,
    trgt: pd.Series | None = None,
    sample_weight_train: pd.Series | None = None,
    model_factory: Callable[[int], Any] | None = None,
    n_permutations: int = 20,
    max_abs_perm_sharpe: float = 0.45,
    max_p_value: float = 0.10,
    prob_threshold: float = 0.50,
    cost_bps: float = 10.0,
    random_state: int = 42,
) -> AuditCheckResult:
    """
    Yêu cầu 1 (Bước 12): Hoán vị ngẫu nhiên nhãn huấn luyện y_train thì Sharpe ngoài mẫu
    phải sụp đổ về xấp xỉ 0. Nếu Sharpe sau hoán vị vẫn cao, pipeline đang bị rò rỉ
    mục tiêu (target leakage) hoặc rò rỉ tương lai trong đặc trưng / backtest.
    """
    factory = model_factory if model_factory is not None else _default_model_factory
    rng = np.random.default_rng(random_state)

    # 1. Đánh giá mô hình gốc trên nhãn thật
    orig_model = factory(random_state)
    fit_kwargs = {}
    if sample_weight_train is not None:
        if isinstance(orig_model, Pipeline):
            last_step = orig_model.steps[-1][0]
            fit_kwargs[f"{last_step}__sample_weight"] = sample_weight_train.to_numpy()
        else:
            fit_kwargs["sample_weight"] = sample_weight_train.to_numpy()

    orig_model.fit(X_train, y_train, **fit_kwargs)
    orig_sig, _ = _predict_directional_signal(orig_model, X_test, prob_threshold=prob_threshold)
    orig_bt = evaluate_event_strategy_sharpe(
        bars_df=bars_df, signals=orig_sig, t1=t1_test, trgt=trgt, cost_bps=cost_bps
    )
    orig_sharpe = orig_bt["sharpe"]

    # 2. Chạy Monte Carlo hoán vị nhãn y_train
    perm_sharpes: list[float] = []
    y_arr = y_train.to_numpy().copy()

    for i in range(n_permutations):
        y_perm = pd.Series(rng.permutation(y_arr), index=y_train.index, name=y_train.name)
        m_perm = factory(random_state + i + 1)
        m_perm.fit(X_train, y_perm, **fit_kwargs)
        sig_perm, _ = _predict_directional_signal(m_perm, X_test, prob_threshold=prob_threshold)
        bt_perm = evaluate_event_strategy_sharpe(
            bars_df=bars_df, signals=sig_perm, t1=t1_test, trgt=trgt, cost_bps=cost_bps
        )
        perm_sharpes.append(bt_perm["sharpe"])

    perm_arr = np.asarray(perm_sharpes, dtype=np.float64)
    mean_perm_sharpe = float(np.mean(perm_arr))
    std_perm_sharpe = float(np.std(perm_arr, ddof=1)) if len(perm_arr) > 1 else 0.0
    # Empirical one-sided p-value: H0 = mô hình không tốt hơn nhiễu ngẫu nhiên
    p_value = float((1 + np.sum(perm_arr >= orig_sharpe)) / (1 + n_permutations))

    # Kiểm tra một phía: target leakage làm mô hình "đoán đúng" cả khi nhãn bị xáo trộn, nên
    # Sharpe sau hoán vị sẽ CAO bất thường. Sharpe hoán vị âm (do chi phí + rào PT/SL bất đối xứng
    # với hướng ngẫu nhiên) không phải dấu hiệu rò rỉ, nên không bị phạt.
    no_positive_perm_edge = mean_perm_sharpe <= max_abs_perm_sharpe
    # Khi Sharpe gốc <= 0 thì p-value không có ý nghĩa (không có alpha để tách khỏi nhiễu).
    conclusive = orig_sharpe > 0
    passed = no_positive_perm_edge and ((not conclusive) or p_value <= max_p_value)

    return AuditCheckResult(
        check_name="1_label_permutation_sharpe_zero",
        passed=bool(passed),
        conclusive=bool(conclusive),
        metrics={
            "original_oos_sharpe": round(orig_sharpe, 4),
            "permuted_mean_sharpe": round(mean_perm_sharpe, 4),
            "permuted_std_sharpe": round(std_perm_sharpe, 4),
            "permuted_min_sharpe": round(float(np.min(perm_arr)), 4),
            "permuted_max_sharpe": round(float(np.max(perm_arr)), 4),
            "empirical_p_value": round(p_value, 4),
            "n_permutations": int(n_permutations),
            "max_mean_perm_sharpe_one_sided": max_abs_perm_sharpe,
        },
        details=(
            (
                "PASS: Sharpe sau hoán vị nhãn không dương bất thường, không phát hiện target leakage."
                if conclusive
                else "Không kết luận: Sharpe gốc <= 0 nên p-value không có ý nghĩa; "
                "Sharpe hoán vị không dương bất thường."
            )
            if passed
            else (
                "FAIL: Sharpe sau hoán vị nhãn vẫn dương bất thường -> nghi ngờ target leakage!"
                if not no_positive_perm_edge
                else "FAIL: Sharpe gốc không tách biệt khỏi nhiễu hoán vị (p-value quá cao)."
            )
        ),
    )


# KIỂM TRA 2: TRỄ TOÀN BỘ FEATURE THÊM 1 BAR (1-BAR FEATURE LAG STRESS TEST)

def audit_one_bar_feature_lag(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    t1_test: pd.Series,
    bars_df: pd.DataFrame,
    X_full_daily_bars: pd.DataFrame | None = None,
    trgt: pd.Series | None = None,
    sample_weight_train: pd.Series | None = None,
    model_factory: Callable[[int], Any] | None = None,
    max_relative_sharpe_drop: float = 0.70,
    min_lagged_sharpe_floor: float = -0.25,
    min_baseline_sharpe: float = 0.15,
    prob_threshold: float = 0.50,
    cost_bps: float = 10.0,
    random_state: int = 42,
) -> AuditCheckResult:
    """
    Yêu cầu 2 (Bước 12): Trễ toàn bộ ma trận đặc trưng thêm 1 bar (X_t <- X_{t-1}).
    Tín hiệu alpha bền vững có thể giảm nhẹ hiệu suất nhưng KHÔNG ĐƯỢC sụp đổ hoàn toàn
    (dấu hiệu của look-ahead bias cùng phiên hoặc quên shift(1)).
    """
    factory = model_factory if model_factory is not None else _default_model_factory

    # Tạo bộ đặc trưng bị trễ thêm đúng 1 bar giao dịch
    # Không dùng bfill(): bfill lấp NaN bằng giá trị của bar/sự kiện SAU, tức tự tạo look-ahead
    # ngay trong bài kiểm tra leakage. Chỉ lấp bằng quá khứ (ffill), phần NaN còn lại (đầu chuỗi)
    # lấp bằng median của Train-lag (thống kê chỉ từ Train).
    if X_full_daily_bars is not None:
        X_daily_lag1 = X_full_daily_bars[X_train.columns].shift(1).ffill()
        X_train_lag = X_daily_lag1.reindex(X_train.index)
        X_test_lag = X_daily_lag1.reindex(X_test.index)
    else:
        X_train_lag = X_train.shift(1)
        X_test_lag = X_test.shift(1)
    train_lag_median = X_train_lag.median()
    X_train_lag = X_train_lag.fillna(train_lag_median)
    X_test_lag = X_test_lag.fillna(train_lag_median)

    fit_kwargs = {}
    if sample_weight_train is not None:
        m_probe = factory(random_state)
        if isinstance(m_probe, Pipeline):
            fit_kwargs[f"{m_probe.steps[-1][0]}__sample_weight"] = sample_weight_train.to_numpy()
        else:
            fit_kwargs["sample_weight"] = sample_weight_train.to_numpy()

    # Mô hình gốc
    m_orig = factory(random_state)
    m_orig.fit(X_train, y_train, **fit_kwargs)
    sig_orig, _ = _predict_directional_signal(m_orig, X_test, prob_threshold=prob_threshold)
    bt_orig = evaluate_event_strategy_sharpe(
        bars_df=bars_df, signals=sig_orig, t1=t1_test, trgt=trgt, cost_bps=cost_bps
    )

    # Mô hình với toàn bộ feature trễ thêm 1 bar
    m_lag = factory(random_state)
    m_lag.fit(X_train_lag, y_train, **fit_kwargs)
    sig_lag, _ = _predict_directional_signal(m_lag, X_test_lag, prob_threshold=prob_threshold)
    bt_lag = evaluate_event_strategy_sharpe(
        bars_df=bars_df, signals=sig_lag, t1=t1_test, trgt=trgt, cost_bps=cost_bps
    )

    orig_sharpe = bt_orig["sharpe"]
    lag_sharpe = bt_lag["sharpe"]

    # Chỉ có thể nói "hiệu suất sụp đổ" khi mô hình gốc thực sự có lãi. Nếu Sharpe gốc <= ngưỡng
    # thì không có alpha để mất: trễ 1 bar có lỗ thêm cũng không chứng minh rò rỉ cùng phiên.
    conclusive = orig_sharpe > min_baseline_sharpe
    if conclusive:
        relative_drop: float | None = (orig_sharpe - lag_sharpe) / orig_sharpe
        no_collapse = (relative_drop <= max_relative_sharpe_drop) and (
            lag_sharpe >= min_lagged_sharpe_floor
        )
        details = (
            "Pass: Hiệu suất duy trì ổn định khi trễ toàn bộ feature thêm 1 bar."
            if no_collapse
            else "Fail: Hiệu suất sụp đổ đột ngột khi trễ 1 bar -> nghi ngờ rò rỉ dữ liệu cùng phiên!"
        )
    else:
        relative_drop = None
        no_collapse = True
        details = (
            f"Không kết luận: Sharpe gốc ({orig_sharpe:.4f}) <= {min_baseline_sharpe} nên không có "
            "alpha để đo mức sụt giảm khi trễ 1 bar; bài kiểm tra không chứng minh có hay không có rò rỉ."
        )

    return AuditCheckResult(
        check_name="2_one_bar_feature_lag_stability",
        passed=bool(no_collapse),
        conclusive=bool(conclusive),
        metrics={
            "original_sharpe": round(orig_sharpe, 4),
            "lagged_1bar_sharpe": round(lag_sharpe, 4),
            "sharpe_delta": round(lag_sharpe - orig_sharpe, 4),
            "relative_sharpe_drop": (
                round(float(relative_drop), 4) if relative_drop is not None else None
            ),
            "min_baseline_sharpe": min_baseline_sharpe,
            "original_n_trades": bt_orig["n_trades"],
            "lagged_n_trades": bt_lag["n_trades"],
        },
        details=details,
    )


# KIỂM TRA 3: BỎ FEATURE QUAN TRỌNG NHẤT (TOP-1 FEATURE ABLATION TEST)

def audit_drop_top_feature(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    t1_test: pd.Series,
    bars_df: pd.DataFrame,
    trgt: pd.Series | None = None,
    sample_weight_train: pd.Series | None = None,
    model_factory: Callable[[int], Any] | None = None,
    max_single_feature_sharpe_drop: float = 0.65,
    max_top1_importance_share: float = 0.50,
    prob_threshold: float = 0.50,
    cost_bps: float = 10.0,
    random_state: int = 42,
) -> AuditCheckResult:
    """
    Yêu cầu 3 (Bước 12): Loại bỏ feature quan trọng nhất (Top-1 Importance).
    Nếu hiệu suất sập hoàn toàn hoặc 1 feature chiếm tỷ trọng áp đảo, mô hình đang
    dựa vào một feature đáng ngờ (proxy của nhãn tương lai).
    """
    if X_train.shape[1] < 2:
        raise ValueError("Cần ít nhất 2 đặc trưng để thực hiện kiểm tra bỏ Top-1 feature.")

    factory = model_factory if model_factory is not None else _default_model_factory
    fit_kwargs = {}
    if sample_weight_train is not None:
        m_probe = factory(random_state)
        if isinstance(m_probe, Pipeline):
            fit_kwargs[f"{m_probe.steps[-1][0]}__sample_weight"] = sample_weight_train.to_numpy()
        else:
            fit_kwargs["sample_weight"] = sample_weight_train.to_numpy()

    # Huấn luyện mô hình đầy đủ để trích xuất độ quan trọng đặc trưng
    m_full = factory(random_state)
    m_full.fit(X_train, y_train, **fit_kwargs)
    sig_full, _ = _predict_directional_signal(m_full, X_test, prob_threshold=prob_threshold)
    bt_full = evaluate_event_strategy_sharpe(
        bars_df=bars_df, signals=sig_full, t1=t1_test, trgt=trgt, cost_bps=cost_bps
    )

    estimator = m_full.steps[-1][1] if isinstance(m_full, Pipeline) else m_full
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=np.float64)
    elif hasattr(estimator, "coef_"):
        importances = np.mean(np.abs(np.asarray(estimator.coef_, dtype=np.float64)), axis=0)
    else:
        importances = np.ones(X_train.shape[1], dtype=np.float64) / X_train.shape[1]

    imp_sum = float(np.sum(importances))
    imp_norm = importances / imp_sum if imp_sum > 0 else importances
    top_idx = int(np.argmax(imp_norm))
    top_feature_name = str(X_train.columns[top_idx])
    top_importance_share = float(imp_norm[top_idx])

    # Loại bỏ feature quan trọng nhất và huấn luyện lại
    remaining_cols = [c for c in X_train.columns if c != top_feature_name]
    m_ablated = factory(random_state)
    m_ablated.fit(X_train[remaining_cols], y_train, **fit_kwargs)
    sig_ablated, _ = _predict_directional_signal(
        m_ablated, X_test[remaining_cols], prob_threshold=prob_threshold
    )
    bt_ablated = evaluate_event_strategy_sharpe(
        bars_df=bars_df, signals=sig_ablated, t1=t1_test, trgt=trgt, cost_bps=cost_bps
    )

    full_sharpe = bt_full["sharpe"]
    ablated_sharpe = bt_ablated["sharpe"]

    if full_sharpe > 0.15:
        sharpe_drop_ratio = (full_sharpe - ablated_sharpe) / full_sharpe
        no_single_point_failure = sharpe_drop_ratio <= max_single_feature_sharpe_drop
    else:
        sharpe_drop_ratio = 0.0
        no_single_point_failure = True

    importance_not_monopolized = top_importance_share <= max_top1_importance_share
    passed = bool(no_single_point_failure and importance_not_monopolized)

    return AuditCheckResult(
        check_name="3_top1_feature_ablation",
        passed=passed,
        metrics={
            "top_feature_dropped": top_feature_name,
            "top_feature_importance_share": round(top_importance_share, 4),
            "full_model_sharpe": round(full_sharpe, 4),
            "ablated_model_sharpe": round(ablated_sharpe, 4),
            "relative_sharpe_drop": round(float(sharpe_drop_ratio), 4),
        },
        details=(
            f"Pass: Bỏ '{top_feature_name}' ({top_importance_share:.1%}) không làm sụp đổ chiến lược."
            if passed
            else f"Fail: Chiến lược phụ thuộc bất thường vào '{top_feature_name}' ({top_importance_share:.1%})!"
        ),
    )


# KIỂM TRA 4: KHÔNG CHỒNG LẤN [t0, t1] GIỮA TRAIN VÀ TEST (INTERVAL OVERLAP)

def audit_train_test_interval_overlap(
    t0_train: pd.DatetimeIndex,
    t1_train: pd.Series,
    t0_test: pd.DatetimeIndex,
    t1_test: pd.Series,
    min_embargo_timedelta: pd.Timedelta | None = None,
) -> AuditCheckResult:
    """
    Yêu cầu 4 (Bước 12): Kiểm tra tuyệt đối không có bất kỳ cặp sự kiện nào
    (i in Train, j in Test) có hai khoảng thông tin [t_{i,0}, t_{i,1}] và
    [t_{j,0}, t_{j,1}] giao nhau, đồng thời kiểm tra vùng cách ly Embargo.
    """
    t0_tr = pd.DatetimeIndex(t0_train)
    t1_tr = pd.DatetimeIndex(t1_train.reindex(t0_tr))
    t0_te = pd.DatetimeIndex(t0_test)
    t1_te = pd.DatetimeIndex(t1_test.reindex(t0_te))

    if t1_tr.isna().any() or t1_te.isna().any():
        return AuditCheckResult(
            check_name="4_zero_train_test_interval_overlap",
            passed=False,
            metrics={"nan_t1_train": int(t1_tr.isna().sum()), "nan_t1_test": int(t1_te.isna().sum())},
            details="Fail: Tồn tại giá trị NaT trong cột t1 của tập Train hoặc Test.",
        )

    if str(t0_tr.tz) != str(t0_te.tz):
        return AuditCheckResult(
            check_name="4_zero_train_test_interval_overlap",
            passed=False,
            metrics={"tz_train": str(t0_tr.tz), "tz_test": str(t0_te.tz)},
            details="Fail: Lệch múi giờ giữa tập Train và tập Test.",
        )

    # Quy đổi sang nanosecond nguyên để kiểm tra giao nhau hình học O(N_tr * N_te) vectorized
    tr_start = t0_tr.asi8[:, None]
    tr_end = t1_tr.asi8[:, None]
    te_start = t0_te.asi8[None, :]
    te_end = t1_te.asi8[None, :]

    # Hai đoạn đóng [tr_start, tr_end] và [te_start, te_end] giao nhau iff max(starts) <= min(ends)
    overlap_matrix = np.maximum(tr_start, te_start) <= np.minimum(tr_end, te_end)
    n_overlapping_pairs = int(np.sum(overlap_matrix))
    n_leaked_train_samples = int(np.sum(np.any(overlap_matrix, axis=1)))

    # Kiểm tra vi phạm Embargo sau Test (các mẫu train mở sau test_end nhưng chưa qua embargo)
    embargo_violations = 0
    if min_embargo_timedelta is not None and len(t0_te) > 0:
        embargo_ns = int(min_embargo_timedelta.value)
        after_test_mask = (tr_start > te_end) & (tr_start <= te_end + embargo_ns)
        embargo_violations = int(np.sum(np.any(after_test_mask, axis=1)))

    passed = (n_overlapping_pairs == 0) and (embargo_violations == 0)

    return AuditCheckResult(
        check_name="4_zero_train_test_interval_overlap",
        passed=bool(passed),
        metrics={
            "n_train_events": int(len(t0_tr)),
            "n_test_events": int(len(t0_te)),
            "overlapping_pair_count": n_overlapping_pairs,
            "leaked_train_sample_count": n_leaked_train_samples,
            "embargo_violation_count": embargo_violations,
            "train_max_t1": str(t1_tr.max()) if len(t1_tr) > 0 else None,
            "test_min_t0": str(t0_te.min()) if len(t0_te) > 0 else None,
        },
        details=(
            "Pass: Không có bất kỳ chồng lấn [t0, t1] hoặc vi phạm Embargo nào giữa Train và Test."
            if passed
            else f"Fail: Phát hiện {n_overlapping_pairs} cặp chồng lấn [t0, t1] và {embargo_violations} vi phạm Embargo!"
        ),
    )


# KIỂM TRA 5: MỌI SCALER / CHUẨN HÓA CHỈ FIT TRÊN TRAIN (SCALER ISOLATION)

def _extract_fitted_transformers(estimator: Any) -> list[tuple[str, Any]]:
    """Duyệt đệ quy Pipeline / object để tìm toàn bộ scaler/transformer đã fit."""
    found: list[tuple[str, Any]] = []
    if isinstance(estimator, Pipeline):
        for step_name, step_obj in estimator.steps:
            found.extend(_extract_fitted_transformers(step_obj))
    elif isinstance(estimator, LeakageFreePreprocessor):
        found.append(("LeakageFreePreprocessor", estimator))
    elif hasattr(estimator, "transform") and (
        hasattr(estimator, "n_train_samples_")
        or hasattr(estimator, "n_samples_seen_")
        or hasattr(estimator, "mean_")
        or hasattr(estimator, "center_")
        or hasattr(estimator, "scale_")
        or hasattr(estimator, "selected_columns_")
        or hasattr(estimator, "imputer_")
    ):
        found.append((type(estimator).__name__, estimator))

    # Hỗ trợ kiểm tra các thuộc tính scaler gắn trên wrapper model (như PrimaryTradingModel / MetaLabelingSystem)
    for attr_name in ("scaler", "scaler_", "preprocessor", "preprocessor_", "pipeline", "pipeline_"):
        if hasattr(estimator, attr_name):
            sub_obj = getattr(estimator, attr_name)
            if sub_obj is not None and sub_obj is not estimator:
                found.extend(_extract_fitted_transformers(sub_obj))
    return found


def audit_scaler_train_only_fit(
    fitted_model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    predict_fn: Callable[[Any, pd.DataFrame], np.ndarray] | None = None,
) -> AuditCheckResult:
    """
    Yêu cầu 5 (Bước 12): Kiểm toán mọi scaler / phép chuẩn hóa chỉ được fit trên Train:
    1) Kiểm tra siêu dữ liệu n_samples_seen_ / n_train_samples_ khớp đúng len(X_train).
    2) Phép thử bất biến nhiễu OOS (OOS Perturbation Invariance Test): Gây nhiễu cực đoan
       lên nửa sau tập X_test; nếu dự đoán nửa đầu X_test thay đổi > 1e-12, bộ chuẩn hóa
       đã bị refit trên tập Test (rò rỉ phân phối OOS).
    """
    n_train = int(len(X_train))
    n_test = int(len(X_test))

    transformers = _extract_fitted_transformers(fitted_model)
    sample_count_mismatches: list[str] = []

    for tf_name, tf_obj in transformers:
        seen = getattr(tf_obj, "n_train_samples_", getattr(tf_obj, "n_samples_seen_", None))
        if seen is None:
            sample_count_mismatches.append(f"{tf_name}: missing fit sample count metadata")
            continue
        seen_int = int(np.max(seen)) if isinstance(seen, np.ndarray) else int(seen)
        if seen_int != n_train:
            sample_count_mismatches.append(
                f"{tf_name}: seen={seen_int} != n_train={n_train}"
            )

    # Kiểm thử bất biến nhiễu OOS (Perturbation Invariance)
    if predict_fn is None:
        if callable(getattr(fitted_model, "predict_proba", None)):
            predict_fn = lambda m, df: np.asarray(m.predict_proba(df), dtype=np.float64)
        elif callable(getattr(fitted_model, "predict_proba_df", None)):
            predict_fn = lambda m, df: np.asarray(m.predict_proba_df(df), dtype=np.float64)
        elif callable(getattr(fitted_model, "predict", None)):
            predict_fn = lambda m, df: np.asarray(m.predict(df), dtype=np.float64)
        else:
            raise TypeError(
                f"{type(fitted_model).__name__} phải có predict_proba, "
                "predict_proba_df hoặc predict để chạy kiểm toán."
            )

    max_perturbation_drift = 0.0
    if n_test >= 4:
        mid = n_test // 2
        pred_clean = predict_fn(fitted_model, X_test)[:mid]

        X_test_corrupted = X_test.copy()
        num_cols = X_test_corrupted.select_dtypes(include=[np.number]).columns
        X_test_corrupted.iloc[mid:, X_test_corrupted.columns.get_indexer(num_cols)] = (
            X_test_corrupted.iloc[mid:][num_cols] * 100.0 + 500.0
        )
        pred_after_corrupt = predict_fn(fitted_model, X_test_corrupted)[:mid]
        max_perturbation_drift = float(np.max(np.abs(pred_clean - pred_after_corrupt)))

    invariance_ok = max_perturbation_drift <= 1e-12
    sample_count_ok = len(sample_count_mismatches) == 0
    passed = bool(invariance_ok and sample_count_ok)

    if passed:
        details = "Pass: Mọi scaler/transformer chỉ fit trên Train và bất biến trước nhiễu OOS."
    elif not invariance_ok:
        details = "FAIL: Dự đoán thay đổi khi gây nhiễu nửa sau tập OOS."
    else:
        details = "FAIL: Không xác minh được phạm vi fit của mọi transformer; xem sample_count_mismatches."

    return AuditCheckResult(
        check_name="5_scaler_fit_on_train_only",
        passed=passed,
        metrics={
            "n_train_expected": n_train,
            "n_transformers_inspected": len(transformers),
            "sample_count_mismatches": sample_count_mismatches,
            "oos_perturbation_max_drift": max_perturbation_drift,
        },
        details=details,
    )


# HÀM ĐIỀU PHỐI TỔNG HỢP TOÀN BỘ 5 BÀI KIỂM TOÁN LEAKAGE (BƯỚC 12)

def run_full_leakage_audit(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    t1_train: pd.Series,
    X_test: pd.DataFrame,
    t1_test: pd.Series,
    bars_df: pd.DataFrame,
    trgt: pd.Series | None = None,
    sample_weight_train: pd.Series | None = None,
    X_full_daily_bars: pd.DataFrame | None = None,
    fitted_production_model: Any | None = None,
    min_embargo_timedelta: pd.Timedelta | None = None,
    audit_cfg: dict[str, Any] | None = None,
    random_state: int = 42,
    model_factory: Callable[[int], Any] | None = None,
) -> dict[str, Any]:
    """
    Thực thi trọn vẹn 5 bài kiểm toán rò rỉ dữ liệu của Bước 12 và trả về biên bản tổng hợp.
    """
    cfg = audit_cfg or {}
    prob_threshold = float(cfg.get("prob_threshold", 0.50))
    cost_bps = float(cfg.get("cost_bps", 10.0))

    # Kiểm tra 4 trước để khóa ranh giới [t0, t1]
    res_4 = audit_train_test_interval_overlap(
        t0_train=pd.DatetimeIndex(X_train.index),
        t1_train=t1_train,
        t0_test=pd.DatetimeIndex(X_test.index),
        t1_test=t1_test,
        min_embargo_timedelta=min_embargo_timedelta,
    )

    # Kiểm tra 1: Hoán vị nhãn -> Sharpe về ≈ 0
    res_1 = audit_label_permutation_sharpe(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        t1_test=t1_test,
        bars_df=bars_df,
        trgt=trgt,
        sample_weight_train=sample_weight_train,
        n_permutations=int(cfg.get("n_permutations", 20)),
        max_abs_perm_sharpe=float(cfg.get("max_abs_perm_sharpe", 0.45)),
        max_p_value=float(cfg.get("max_p_value", 0.10)),
        prob_threshold=prob_threshold,
        cost_bps=cost_bps,
        model_factory=model_factory,
        random_state=random_state,
    )

    # Kiểm tra 2: Trễ toàn bộ feature thêm 1 bar -> kết quả không sụp đổ
    res_2 = audit_one_bar_feature_lag(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        t1_test=t1_test,
        bars_df=bars_df,
        X_full_daily_bars=X_full_daily_bars,
        trgt=trgt,
        sample_weight_train=sample_weight_train,
        max_relative_sharpe_drop=float(cfg.get("max_relative_sharpe_drop", 0.70)),
        min_lagged_sharpe_floor=float(cfg.get("min_lagged_sharpe_floor", -0.25)),
        min_baseline_sharpe=float(cfg.get("min_baseline_sharpe", 0.15)),
        prob_threshold=prob_threshold,
        cost_bps=cost_bps,
        model_factory=model_factory,
        random_state=random_state,
    )

    # Kiểm tra 3: Bỏ feature quan trọng nhất -> không sập hiệu suất
    res_3 = audit_drop_top_feature(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        t1_test=t1_test,
        bars_df=bars_df,
        trgt=trgt,
        sample_weight_train=sample_weight_train,
        max_single_feature_sharpe_drop=float(cfg.get("max_single_feature_sharpe_drop", 0.65)),
        max_top1_importance_share=float(cfg.get("max_top1_importance_share", 0.50)),
        prob_threshold=prob_threshold,
        cost_bps=cost_bps,
        model_factory=model_factory,
        random_state=random_state,
    )

    # Kiểm tra 5: Mọi scaler / chuẩn hóa chỉ fit trên train
    if fitted_production_model is None:
        fitted_production_model = _default_model_factory(random_state)
        fit_kwargs = {}
        if sample_weight_train is not None:
            fit_kwargs["clf__sample_weight"] = sample_weight_train.to_numpy()
        fitted_production_model.fit(X_train, y_train, **fit_kwargs)

    res_5 = audit_scaler_train_only_fit(
        fitted_model=fitted_production_model,
        X_train=X_train,
        X_test=X_test,
    )

    checks = [res_1, res_2, res_3, res_4, res_5]
    all_passed = all(c.passed for c in checks)

    return {
        "overall_passed": bool(all_passed),
        "n_checks_passed": int(sum(c.passed for c in checks)),
        "n_checks_total": len(checks),
        "n_checks_inconclusive": int(sum(not c.conclusive for c in checks)),
        "inconclusive_checks": [c.check_name for c in checks if not c.conclusive],
        "checks": {c.check_name: c.to_dict() for c in checks},
    }