from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.labeling import add_vertical_barrier, get_bins, get_events

try:
    from src.cv import PurgedKFold
except ImportError:
    class PurgedKFold(KFold):
        """
        Purged K-Fold Cross-Validation kèm Embargo.
        - Loại bỏ (purge) các mẫu train có khoảng [t0, t1] chồng lấn lên fold test.
        - Cách ly (embargo) các mẫu train ngay sau fold test để chống rò rỉ tương quan chuỗi.
        """

        def __init__(
            self,
            n_splits: int = 5,
            t1: Optional[pd.Series] = None,
            pct_embargo: float = 0.01,
            min_embargo_bars: int = 0,
        ) -> None:
            if t1 is None or not isinstance(t1, pd.Series):
                raise ValueError("PurgedKFold yêu cầu tham số t1 là một pd.Series.")
            super().__init__(n_splits=n_splits, shuffle=False, random_state=None)
            self.t1 = t1
            self.pct_embargo = float(pct_embargo)
            self.min_embargo_bars = int(min_embargo_bars)

        def split(
            self,
            X: pd.DataFrame,
            y: Optional[pd.Series] = None,
            groups: Optional[pd.Series] = None,
        ) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
            if not X.index.equals(self.t1.index):
                raise ValueError("Chỉ mục của X và t1 phải khớp nhau hoàn toàn.")

            n_samples = len(X)
            indices = np.arange(n_samples)
            embargo = max(int(np.ceil(n_samples * self.pct_embargo)), self.min_embargo_bars)

            test_ranges = [
                (fold_idx[0], fold_idx[-1] + 1)
                for fold_idx in np.array_split(indices, self.n_splits)
                if len(fold_idx) > 0
            ]

            t0_series = pd.Series(X.index, index=X.index)
            t1_series = self.t1

            for start_idx, end_idx in test_ranges:
                test_indices = indices[start_idx:end_idx]
                t0_min = t0_series.iloc[start_idx]
                t1_max = t1_series.iloc[start_idx:end_idx].max()

                # Embargo sau vùng test
                embargo_end = min(n_samples, end_idx + embargo)
                embargo_mask = np.zeros(n_samples, dtype=bool)
                embargo_mask[start_idx:embargo_end] = True

                # Purge các mẫu train có [t0_i, t1_i] giao với [t0_min, t1_max]
                overlap_mask = (t0_series.to_numpy() <= t1_max) & (
                    t1_series.to_numpy() >= t0_min
                )

                train_mask = (~embargo_mask) & (~overlap_mask)
                train_indices = indices[train_mask]
                yield train_indices, test_indices


class FoldFeaturePreprocessor:
    """
    Bộ tiền xử lý & chọn lọc đặc trưng thực thi nghiêm ngặt bên trong tập Train của mỗi fold:
    1. Loại bỏ cột hằng số hoặc quá nhiều NaN (> 30%).
    2. Điền khuyết bằng trung vị (median) fit trên train.
    3. Chọn top-K đặc trưng theo Mutual Information (nếu số đặc trưng vượt max_features).
    """

    def __init__(
        self,
        max_features: int = 40,
        max_nan_ratio: float = 0.30,
        random_state: int = 42,
    ) -> None:
        self.max_features = int(max_features)
        self.max_nan_ratio = float(max_nan_ratio)
        self.random_state = int(random_state)
        self.selected_columns_: List[str] = []
        self.imputer_: Optional[SimpleImputer] = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "FoldFeaturePreprocessor":
        self.n_train_samples_ = int(len(X_train))
        nan_ratios = X_train.isna().mean()
        valid_cols = nan_ratios[nan_ratios <= self.max_nan_ratio].index.tolist()
        if not valid_cols:
            valid_cols = list(X_train.columns)

        X_sub = X_train[valid_cols]
        stds = X_sub.std(skipna=True)
        non_const_cols = stds[stds > 1e-12].index.tolist()
        if not non_const_cols:
            non_const_cols = valid_cols

        imputer = SimpleImputer(strategy="median")
        X_imp = imputer.fit_transform(X_train[non_const_cols])

        if len(non_const_cols) > self.max_features:
            mi_scores = mutual_info_classif(
                X_imp,
                y_train.to_numpy(),
                random_state=self.random_state,
            )
            top_idx = np.argsort(mi_scores)[::-1][: self.max_features]
            top_idx = np.sort(top_idx)
            self.selected_columns_ = [non_const_cols[i] for i in top_idx]
            self.imputer_ = SimpleImputer(strategy="median")
            self.imputer_.fit(X_train[self.selected_columns_])
        else:
            self.selected_columns_ = non_const_cols
            self.imputer_ = imputer

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.imputer_ is None or not self.selected_columns_:
            raise RuntimeError("FoldFeaturePreprocessor chưa được fit.")
        return self.imputer_.transform(X[self.selected_columns_])

    def fit_transform(self, X_train: pd.DataFrame, y_train: pd.Series) -> np.ndarray:
        return self.fit(X_train, y_train).transform(X_train)


def build_primary_rf(
    avg_uniqueness: float,
    n_estimators: int = 300,
    max_features: Any = "sqrt",
    min_weight_fraction_leaf: float = 0.05,
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """
    Khởi tạo Primary Random Forest:
    - max_features = 1 hoặc 'sqrt' để giảm tương quan giữa các cây.
    - min_weight_fraction_leaf ~ 0.05 chống overfitting trên lá nhỏ.
    - class_weight = 'balanced_subsample' cân bằng lớp trên từng mẫu bootstrap.
    - max_samples = avg_uniqueness (avgU từ Bước 5) khắc phục chồng lấn nhãn.
    """
    clipped_max_samples = float(np.clip(avg_uniqueness, 0.05, 1.0))
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_features=max_features,
        min_weight_fraction_leaf=min_weight_fraction_leaf,
        class_weight="balanced_subsample",
        bootstrap=True,
        max_samples=clipped_max_samples,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def build_primary_xgb(
    n_classes: int = 3,
    n_estimators: int = 600,
    max_depth: int = 3,
    learning_rate: float = 0.02,
    subsample: float = 0.75,
    colsample_bytree: float = 0.70,
    reg_lambda: float = 2.0,
    early_stopping_rounds: Optional[int] = 35,
    random_state: int = 42,
    n_jobs: int = -1,
) -> XGBClassifier:
    """
    Khởi tạo Primary XGBoost theo cấu hình bảo thủ chống nhiễu tài chính:
    - Cây nông: max_depth in {3, 4}
    - Tốc độ học chậm: learning_rate ~ 0.02
    - Ngẫu nhiên hóa hàng & cột: subsample, colsample_bytree
    - Hỗ trợ early_stopping_rounds trên tập validation đã purge.
    """
    is_multiclass = n_classes > 2
    objective = "multi:softprob" if is_multiclass else "binary:logistic"
    eval_metric = "mlogloss" if is_multiclass else "logloss"

    params: Dict[str, Any] = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "reg_lambda": reg_lambda,
        "objective": objective,
        "eval_metric": eval_metric,
        "tree_method": "hist",
        "random_state": random_state,
        "n_jobs": n_jobs,
    }
    if is_multiclass:
        params["num_class"] = n_classes
    if early_stopping_rounds is not None and early_stopping_rounds > 0:
        params["early_stopping_rounds"] = int(early_stopping_rounds)

    return XGBClassifier(**params)


def _create_purged_inner_val_split(
    train_idx: np.ndarray,
    t0: pd.DatetimeIndex,
    t1: pd.Series,
    val_ratio: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tách một phần đuôi của train_idx làm validation nội bộ cho XGBoost early stopping,
    đồng thời purge các mẫu train sớm hơn có [t0, t1] chồng lấn lên vùng validation này.
    """
    n_tr = len(train_idx)
    n_val = max(int(np.floor(n_tr * val_ratio)), 1)
    if n_tr - n_val < 10:
        return train_idx, np.array([], dtype=int)

    inner_val = train_idx[-n_val:]
    candidate_train = train_idx[:-n_val]

    val_t0_min = t0[inner_val[0]]
    valid_inner_train = [
        idx for idx in candidate_train if t1.iloc[idx] < val_t0_min
    ]
    if len(valid_inner_train) < 10:
        return train_idx, np.array([], dtype=int)

    return np.array(valid_inner_train, dtype=int), inner_val


def _fit_xgb_with_balanced_weights(
    model: XGBClassifier,
    X_tr: np.ndarray,
    y_tr_enc: np.ndarray,
    w_tr: np.ndarray,
    classes_enc: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val_enc: Optional[np.ndarray] = None,
    w_val: Optional[np.ndarray] = None,
) -> XGBClassifier:
    """
    Huấn luyện XGBoost kết hợp sample_weight từ Bước 5 với trọng số cân bằng lớp
    để nâng cao độ nhạy (Recall) cho các tín hiệu giao dịch định hướng (-1, +1).
    """
    cls_bal_w = compute_sample_weight(class_weight="balanced", y=y_tr_enc)
    combined_tr_w = w_tr * cls_bal_w

    fit_kwargs: Dict[str, Any] = {
        "sample_weight": combined_tr_w,
        "verbose": False,
    }
    if X_val is not None and y_val_enc is not None and len(X_val) > 0:
        fit_kwargs["eval_set"] = [(X_val, y_val_enc)]
        if w_val is not None:
            cls_bal_val = compute_sample_weight(class_weight="balanced", y=y_val_enc)
            fit_kwargs["sample_weight_eval_set"] = [w_val * cls_bal_val]
    else:
        model.set_params(early_stopping_rounds=None)

    model.fit(X_tr, y_tr_enc, **fit_kwargs)
    return model


def _expand_proba_to_full_classes(
    raw_proba: np.ndarray,
    present_classes: np.ndarray,
    all_classes: np.ndarray,
) -> np.ndarray:
    """Đảm bảo ma trận xác suất luôn đủ cột theo đúng thứ tự all_classes."""
    full_proba = np.zeros((raw_proba.shape[0], len(all_classes)), dtype=np.float64)
    class_to_col = {c: idx for idx, c in enumerate(all_classes)}
    for local_idx, cls_val in enumerate(present_classes):
        full_proba[:, class_to_col[cls_val]] = raw_proba[:, local_idx]
    return full_proba


@dataclass
class TuningResult:
    model_type: str
    best_params: Dict[str, Any]
    best_cv_log_loss: float
    trials: List[Dict[str, Any]] = field(default_factory=list)


def _fold_feature_view(
    X: pd.DataFrame,
    val_idx: np.ndarray,
    fold_feature_sets: Optional[List[Dict[str, Any]]],
) -> pd.DataFrame:
    """Trả về X chỉ gồm feature được chọn trên phần train của đúng fold này (chống selection bias).

    fold_feature_sets: danh sách từ Bước 7 (report['fold_feature_sets']), mỗi phần tử có
    'test_start', 'test_end', 'selected_features'. Fold được khớp theo khoảng thời gian test.
    Các cột không thuộc tập ứng viên của Bước 7 (ví dụ primary_prob_* của Meta) luôn được giữ.
    """
    if not fold_feature_sets:
        return X
    # Khớp theo khoảng thời gian test: chọn tập của fold có khoảng test chứa nhiều mẫu
    # validation nhất (Meta có thể ít hơn Primary vài mẫu nên biên fold lệch 1-2 sự kiện).
    val_times = X.index[val_idx]
    best_fs, best_share = None, 0.0
    for fs in fold_feature_sets:
        lo = pd.Timestamp(fs["test_start"])
        hi = pd.Timestamp(fs["test_end"])
        share = float(((val_times >= lo) & (val_times <= hi)).mean())
        if share > best_share:
            best_fs, best_share = fs, share
    if best_fs is None or best_share < 0.95:
        raise ValueError(
            f"Không khớp được tập feature lồng nhau cho fold test "
            f"[{val_times[0]}, {val_times[-1]}] (trùng tối đa {best_share:.0%}). "
            "Hãy chạy lại Bước 7 với cùng cấu hình CV."
        )
    match = [best_fs]
    pool = set()
    for fs in fold_feature_sets:
        pool.update(fs["selected_features"])
    keep = [c for c in match[0]["selected_features"] if c in X.columns]
    extra = [c for c in X.columns if c not in pool and c not in keep]
    return X[keep + extra]


def purged_random_search(
    X: pd.DataFrame,
    y: pd.Series,
    t1: pd.Series,
    sample_weights: pd.Series,
    model_type: str = "rf",
    avg_uniqueness: float = 0.5,
    n_iter: int = 20,
    n_splits: int = 5,
    pct_embargo: float = 0.02,
    min_embargo_bars: int = 20,
    max_selected_features: int = 40,
    param_distributions: Optional[Dict[str, List[Any]]] = None,
    random_state: int = 42,
    fold_feature_sets: Optional[List[Dict[str, Any]]] = None,
) -> TuningResult:
    """
    Random Search trên PurgedKFold với hàm mục tiêu tối thiểu hóa Log-Loss.
    Toàn bộ quá trình chọn lọc/chuẩn hóa đặc trưng được thực hiện độc lập trong từng fold train.
    """
    rng = np.random.default_rng(random_state)
    classes = np.sort(y.unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_enc = y.map(class_to_idx).to_numpy(dtype=int)

    if param_distributions is None:
        if model_type == "rf":
            param_distributions = {
                "n_estimators": [200, 300, 400],
                "max_features": ["sqrt", 1],
                "min_weight_fraction_leaf": [0.03, 0.05, 0.07],
            }
        elif model_type == "xgb":
            param_distributions = {
                "n_estimators": [500],
                "max_depth": [3, 4],
                "learning_rate": [0.015, 0.02, 0.03],
                "subsample": [0.6, 0.75, 0.85],
                "colsample_bytree": [0.5, 0.7, 0.85],
                "reg_lambda": [1.0, 2.0, 5.0],
                "early_stopping_rounds": [35],
            }
        else:
            raise ValueError("model_type chỉ hỗ trợ 'rf' hoặc 'xgb'.")

    # Sinh danh sách tổ hợp tham số ngẫu nhiên không trùng lặp
    keys = list(param_distributions.keys())
    sampled_configs: List[Dict[str, Any]] = []
    seen = set()
    max_attempts = n_iter * 10
    attempts = 0
    while len(sampled_configs) < n_iter and attempts < max_attempts:
        attempts += 1
        cfg = {
            k: param_distributions[k][int(rng.integers(0, len(param_distributions[k])))]
            for k in keys
        }
        sig = tuple((k, str(cfg[k])) for k in keys)
        if sig not in seen:
            seen.add(sig)
            sampled_configs.append(cfg)

    pkf = PurgedKFold(
        n_splits=n_splits,
        t1=t1,
        pct_embargo=pct_embargo,
        min_embargo_bars=min_embargo_bars,
    )

    trials: List[Dict[str, Any]] = []
    best_loss = np.inf
    best_params: Dict[str, Any] = {}

    for trial_idx, params in enumerate(sampled_configs):
        fold_losses: List[float] = []
        fold_best_iters: List[int] = []

        for fold_idx, (tr_idx, val_idx) in enumerate(pkf.split(X, y)):
            if len(tr_idx) < 15 or len(val_idx) == 0:
                continue

            Xf = _fold_feature_view(X, val_idx, fold_feature_sets)

            # Bỏ qua fold nếu tập train thiếu lớp (chỉ xảy ra trên dữ liệu mẫu quá nhỏ)
            if len(np.unique(y_enc[tr_idx])) < len(classes):
                continue

            prep = FoldFeaturePreprocessor(
                max_features=max_selected_features,
                random_state=random_state + fold_idx,
            )
            X_tr = prep.fit_transform(Xf.iloc[tr_idx], y.iloc[tr_idx])
            X_val = prep.transform(Xf.iloc[val_idx])

            w_tr = sample_weights.iloc[tr_idx].to_numpy(dtype=np.float64)
            w_val = sample_weights.iloc[val_idx].to_numpy(dtype=np.float64)

            if model_type == "rf":
                clf = build_primary_rf(
                    avg_uniqueness=avg_uniqueness,
                    n_estimators=params.get("n_estimators", 300),
                    max_features=params.get("max_features", "sqrt"),
                    min_weight_fraction_leaf=params.get("min_weight_fraction_leaf", 0.05),
                    random_state=random_state + trial_idx * 17 + fold_idx,
                )
                clf.fit(X_tr, y_enc[tr_idx], sample_weight=w_tr)
                raw_proba = clf.predict_proba(X_val)
                val_proba = _expand_proba_to_full_classes(
                    raw_proba, clf.classes_, np.arange(len(classes))
                )
            else:
                clf = build_primary_xgb(
                    n_classes=len(classes),
                    n_estimators=params.get("n_estimators", 500),
                    max_depth=params.get("max_depth", 3),
                    learning_rate=params.get("learning_rate", 0.02),
                    subsample=params.get("subsample", 0.75),
                    colsample_bytree=params.get("colsample_bytree", 0.70),
                    reg_lambda=params.get("reg_lambda", 2.0),
                    early_stopping_rounds=params.get("early_stopping_rounds", 35),
                    random_state=random_state + trial_idx * 17 + fold_idx,
                )
                # val_idx trong PurgedKFold đã được purge & embargo nghiêm ngặt
                _fit_xgb_with_balanced_weights(
                    model=clf,
                    X_tr=X_tr,
                    y_tr_enc=y_enc[tr_idx],
                    w_tr=w_tr,
                    classes_enc=np.arange(len(classes)),
                    X_val=X_val,
                    y_val_enc=y_enc[val_idx],
                    w_val=w_val,
                )
                if hasattr(clf, "best_iteration") and clf.best_iteration is not None:
                    fold_best_iters.append(int(clf.best_iteration) + 1)
                val_proba = clf.predict_proba(X_val)

            val_proba = np.clip(val_proba, 1e-15, 1.0 - 1e-15)
            val_proba /= val_proba.sum(axis=1, keepdims=True)
            loss = float(
                log_loss(
                    y_enc[val_idx],
                    val_proba,
                    sample_weight=w_val,
                    labels=np.arange(len(classes)),
                )
            )
            fold_losses.append(loss)

        if not fold_losses:
            continue

        mean_loss = float(np.mean(fold_losses))
        resolved_params = dict(params)
        if model_type == "xgb" and fold_best_iters:
            resolved_params["optimal_n_estimators"] = int(np.median(fold_best_iters))

        trials.append(
            {
                "trial": trial_idx,
                "params": resolved_params,
                "cv_log_loss": mean_loss,
                "std_log_loss": float(np.std(fold_losses)),
            }
        )
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_params = resolved_params

    if not best_params:
        raise RuntimeError(
            f"Không tìm được cấu hình hợp lệ trong purged_random_search cho {model_type}."
        )

    return TuningResult(
        model_type=model_type,
        best_params=best_params,
        best_cv_log_loss=best_loss,
        trials=trials,
    )


def predict_high_recall_side(
    proba_df: pd.DataFrame,
    recall_threshold: float = 0.32,
) -> pd.Series:
    """
    Chuyển đổi xác suất dự báo thành chiều giao dịch (side in {-1, 0, 1}) ưu tiên Recall cao:
    - Khi thị trường có xác suất tăng (prob_1) hoặc giảm (prob_-1) vượt ngưỡng thấp `recall_threshold`,
      Primary Model chủ động phát tín hiệu vào lệnh để không bỏ lỡ cơ hội (High Recall).
    - Các tín hiệu dương tính giả (False Positives) sẽ được Meta-Model ở Bước 10 lọc lại.
    """
    p_pos = proba_df["prob_1"].to_numpy(dtype=np.float64) if "prob_1" in proba_df.columns else np.zeros(len(proba_df))
    p_neg = proba_df["prob_-1"].to_numpy(dtype=np.float64) if "prob_-1" in proba_df.columns else np.zeros(len(proba_df))

    side = np.zeros(len(proba_df), dtype=np.int64)
    max_dir_prob = np.maximum(p_pos, p_neg)
    trigger_mask = max_dir_prob >= float(recall_threshold)

    long_mask = trigger_mask & (p_pos >= p_neg)
    short_mask = trigger_mask & (p_neg > p_pos)

    side[long_mask] = 1
    side[short_mask] = -1
    return pd.Series(side, index=proba_df.index, name="primary_side")


def generate_oof_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    t1: pd.Series,
    sample_weights: pd.Series,
    avg_uniqueness: float,
    model_family: str = "ensemble",
    rf_params: Optional[Dict[str, Any]] = None,
    xgb_params: Optional[Dict[str, Any]] = None,
    n_splits: int = 5,
    pct_embargo: float = 0.02,
    min_embargo_bars: int = 20,
    max_selected_features: int = 40,
    recall_threshold: float = 0.32,
    val_split_ratio: float = 0.15,
    random_state: int = 42,
    fold_feature_sets: Optional[List[Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """
    Sinh xác suất dự báo Out-of-Fold (OOF) hoàn toàn không rò rỉ dữ liệu cho Bước 10 (Meta-Labeling).
    - Hỗ trợ 'rf', 'xgb', hoặc 'ensemble' (trung bình xác suất RF + XGB).
    - Khi dùng XGBoost, early stopping dùng tập validation nội bộ đã được purge khỏi tập train fold.
    """
    classes = np.sort(y.unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_enc = y.map(class_to_idx).to_numpy(dtype=int)

    rf_params = rf_params or {}
    xgb_params = xgb_params or {}

    pkf = PurgedKFold(
        n_splits=n_splits,
        t1=t1,
        pct_embargo=pct_embargo,
        min_embargo_bars=min_embargo_bars,
    )

    oof_proba = np.full((len(X), len(classes)), np.nan, dtype=np.float64)
    oof_fold = np.full(len(X), -1, dtype=np.int64)

    for fold_idx, (tr_idx, val_idx) in enumerate(pkf.split(X, y)):
        if len(tr_idx) < 15 or len(val_idx) == 0:
            continue

        Xf = _fold_feature_view(X, val_idx, fold_feature_sets)

        prep = FoldFeaturePreprocessor(
            max_features=max_selected_features,
            random_state=random_state + fold_idx,
        )
        X_tr_full = prep.fit_transform(Xf.iloc[tr_idx], y.iloc[tr_idx])
        X_val = prep.transform(Xf.iloc[val_idx])
        w_tr_full = sample_weights.iloc[tr_idx].to_numpy(dtype=np.float64)

        fold_probas: List[np.ndarray] = []

        if model_family in ("rf", "ensemble"):
            rf = build_primary_rf(
                avg_uniqueness=avg_uniqueness,
                n_estimators=rf_params.get("n_estimators", 300),
                max_features=rf_params.get("max_features", "sqrt"),
                min_weight_fraction_leaf=rf_params.get("min_weight_fraction_leaf", 0.05),
                random_state=random_state + 100 + fold_idx,
            )
            rf.fit(X_tr_full, y_enc[tr_idx], sample_weight=w_tr_full)
            p_rf = _expand_proba_to_full_classes(
                rf.predict_proba(X_val), rf.classes_, np.arange(len(classes))
            )
            fold_probas.append(p_rf)

        if model_family in ("xgb", "ensemble"):
            inner_tr, inner_val = _create_purged_inner_val_split(
                tr_idx, X.index, t1, val_ratio=val_split_ratio
            )
            if len(inner_val) > 0 and len(np.unique(y_enc[inner_tr])) == len(classes):
                X_tr_xgb = prep.transform(Xf.iloc[inner_tr])
                y_tr_xgb = y_enc[inner_tr]
                w_tr_xgb = sample_weights.iloc[inner_tr].to_numpy(dtype=np.float64)

                X_va_xgb = prep.transform(Xf.iloc[inner_val])
                y_va_xgb = y_enc[inner_val]
                w_va_xgb = sample_weights.iloc[inner_val].to_numpy(dtype=np.float64)
                es_rounds = xgb_params.get("early_stopping_rounds", 35)
            else:
                X_tr_xgb, y_tr_xgb, w_tr_xgb = X_tr_full, y_enc[tr_idx], w_tr_full
                X_va_xgb, y_va_xgb, w_va_xgb = None, None, None
                es_rounds = None

            xgb = build_primary_xgb(
                n_classes=len(classes),
                n_estimators=xgb_params.get(
                    "optimal_n_estimators", xgb_params.get("n_estimators", 500)
                ),
                max_depth=xgb_params.get("max_depth", 3),
                learning_rate=xgb_params.get("learning_rate", 0.02),
                subsample=xgb_params.get("subsample", 0.75),
                colsample_bytree=xgb_params.get("colsample_bytree", 0.70),
                reg_lambda=xgb_params.get("reg_lambda", 2.0),
                early_stopping_rounds=es_rounds,
                random_state=random_state + 200 + fold_idx,
            )
            _fit_xgb_with_balanced_weights(
                model=xgb,
                X_tr=X_tr_xgb,
                y_tr_enc=y_tr_xgb,
                w_tr=w_tr_xgb,
                classes_enc=np.arange(len(classes)),
                X_val=X_va_xgb,
                y_val_enc=y_va_xgb,
                w_val=w_va_xgb,
            )
            p_xgb = xgb.predict_proba(X_val)
            fold_probas.append(p_xgb)

        blended_proba = np.mean(fold_probas, axis=0)
        blended_proba = np.clip(blended_proba, 1e-15, 1.0 - 1e-15)
        blended_proba /= blended_proba.sum(axis=1, keepdims=True)

        oof_proba[val_idx] = blended_proba
        oof_fold[val_idx] = fold_idx

    proba_cols = [f"prob_{int(c)}" for c in classes]
    oof_df = pd.DataFrame(oof_proba, index=X.index, columns=proba_cols)
    oof_df["cv_fold"] = oof_fold
    oof_df["t1"] = t1
    oof_df["true_bin"] = y

    valid_mask = oof_df["cv_fold"] >= 0
    oof_df["primary_side"] = 0
    oof_df.loc[valid_mask, "primary_side"] = predict_high_recall_side(
        oof_df.loc[valid_mask, proba_cols],
        recall_threshold=recall_threshold,
    )
    oof_df["primary_confidence"] = oof_df[proba_cols].max(axis=1)
    return oof_df


class PrimaryEnsembleClassifier(BaseEstimator, ClassifierMixin):
    """
    Bộ phân loại Primary hoàn chỉnh đóng gói Preprocessor + RF + XGBoost
    để lưu trữ và dự đoán trên tập kiểm thử ngoài mẫu (OOS) ở Bước 10 & 11.
    """

    def __init__(
        self,
        avg_uniqueness: float = 0.5,
        model_family: str = "ensemble",
        rf_params: Optional[Dict[str, Any]] = None,
        xgb_params: Optional[Dict[str, Any]] = None,
        max_selected_features: int = 40,
        recall_threshold: float = 0.32,
        val_split_ratio: float = 0.15,
        random_state: int = 42,
    ) -> None:
        self.avg_uniqueness = avg_uniqueness
        self.model_family = model_family
        self.rf_params = rf_params or {}
        self.xgb_params = xgb_params or {}
        self.max_selected_features = max_selected_features
        self.recall_threshold = recall_threshold
        self.val_split_ratio = val_split_ratio
        self.random_state = random_state

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        t1: pd.Series,
        sample_weights: pd.Series,
    ) -> "PrimaryEnsembleClassifier":
        self.classes_ = np.sort(y.unique())
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_enc = y.map(class_to_idx).to_numpy(dtype=int)

        self.preprocessor_ = FoldFeaturePreprocessor(
            max_features=self.max_selected_features,
            random_state=self.random_state,
        )
        X_mat = self.preprocessor_.fit_transform(X, y)
        w_arr = sample_weights.to_numpy(dtype=np.float64)

        self.rf_model_: Optional[RandomForestClassifier] = None
        self.xgb_model_: Optional[XGBClassifier] = None

        if self.model_family in ("rf", "ensemble"):
            self.rf_model_ = build_primary_rf(
                avg_uniqueness=self.avg_uniqueness,
                n_estimators=self.rf_params.get("n_estimators", 300),
                max_features=self.rf_params.get("max_features", "sqrt"),
                min_weight_fraction_leaf=self.rf_params.get("min_weight_fraction_leaf", 0.05),
                random_state=self.random_state + 11,
            )
            self.rf_model_.fit(X_mat, y_enc, sample_weight=w_arr)

        if self.model_family in ("xgb", "ensemble"):
            all_idx = np.arange(len(X))
            inner_tr, inner_val = _create_purged_inner_val_split(
                all_idx, X.index, t1, val_ratio=self.val_split_ratio
            )
            if len(inner_val) > 0 and len(np.unique(y_enc[inner_tr])) == len(self.classes_):
                X_tr_xgb = self.preprocessor_.transform(X.iloc[inner_tr])
                y_tr_xgb = y_enc[inner_tr]
                w_tr_xgb = sample_weights.iloc[inner_tr].to_numpy(dtype=np.float64)

                X_va_xgb = self.preprocessor_.transform(X.iloc[inner_val])
                y_va_xgb = y_enc[inner_val]
                w_va_xgb = sample_weights.iloc[inner_val].to_numpy(dtype=np.float64)
                es_rounds = self.xgb_params.get("early_stopping_rounds", 35)
            else:
                X_tr_xgb, y_tr_xgb, w_tr_xgb = X_mat, y_enc, w_arr
                X_va_xgb, y_va_xgb, w_va_xgb = None, None, None
                es_rounds = None

            self.xgb_model_ = build_primary_xgb(
                n_classes=len(self.classes_),
                n_estimators=self.xgb_params.get(
                    "optimal_n_estimators", self.xgb_params.get("n_estimators", 500)
                ),
                max_depth=self.xgb_params.get("max_depth", 3),
                learning_rate=self.xgb_params.get("learning_rate", 0.02),
                subsample=self.xgb_params.get("subsample", 0.75),
                colsample_bytree=self.xgb_params.get("colsample_bytree", 0.70),
                reg_lambda=self.xgb_params.get("reg_lambda", 2.0),
                early_stopping_rounds=es_rounds,
                random_state=self.random_state + 22,
            )
            _fit_xgb_with_balanced_weights(
                model=self.xgb_model_,
                X_tr=X_tr_xgb,
                y_tr_enc=y_tr_xgb,
                w_tr=w_tr_xgb,
                classes_enc=np.arange(len(self.classes_)),
                X_val=X_va_xgb,
                y_val_enc=y_va_xgb,
                w_val=w_va_xgb,
            )

        return self

    def predict_proba_df(self, X: pd.DataFrame) -> pd.DataFrame:
        X_mat = self.preprocessor_.transform(X)
        probas: List[np.ndarray] = []
        if self.rf_model_ is not None:
            p_rf = _expand_proba_to_full_classes(
                self.rf_model_.predict_proba(X_mat),
                self.rf_model_.classes_,
                np.arange(len(self.classes_)),
            )
            probas.append(p_rf)
        if self.xgb_model_ is not None:
            probas.append(self.xgb_model_.predict_proba(X_mat))

        avg_p = np.mean(probas, axis=0)
        avg_p = np.clip(avg_p, 1e-15, 1.0 - 1e-15)
        avg_p /= avg_p.sum(axis=1, keepdims=True)
        cols = [f"prob_{int(c)}" for c in self.classes_]
        return pd.DataFrame(avg_p, index=X.index, columns=cols)

    def predict_side(self, X: pd.DataFrame) -> pd.Series:
        proba_df = self.predict_proba_df(X)
        return predict_high_recall_side(proba_df, recall_threshold=self.recall_threshold)


def evaluate_primary_predictions(
    oof_df: pd.DataFrame,
    sample_weights: Optional[pd.Series] = None,
    min_target_recall: float = 0.65,
) -> Dict[str, Any]:
    """
    Đánh giá chất lượng dự báo Out-of-Fold của Primary Model:
    - Log-loss có trọng số mẫu
    - Recall, Precision, F1 riêng cho các tín hiệu giao dịch định hướng (+1 và -1)
    - Tỷ lệ phát tín hiệu (Trade Coverage) để chuẩn bị cho Meta-Labeling (Bước 10).
    """
    valid = oof_df.dropna(subset=["true_bin", "primary_side"]).copy()
    valid = valid[valid["cv_fold"] >= 0]

    y_true = valid["true_bin"].to_numpy(dtype=int)
    y_pred = valid["primary_side"].to_numpy(dtype=int)

    proba_cols = sorted([c for c in valid.columns if c.startswith("prob_")], key=lambda s: int(s.split("_")[1]))
    classes = [int(c.split("_")[1]) for c in proba_cols]
    proba_mat = valid[proba_cols].to_numpy(dtype=np.float64)

    w_arr = None
    if sample_weights is not None:
        w_arr = sample_weights.reindex(valid.index).fillna(1.0).to_numpy(dtype=np.float64)

    oof_logloss = float(log_loss(y_true, proba_mat, sample_weight=w_arr, labels=classes))

    # Recall cho các cơ hội giao dịch có xu hướng thực sự (y_true in {-1, 1})
    dir_mask = np.isin(y_true, [-1, 1])
    dir_recall_exact = float(
        np.mean(y_pred[dir_mask] == y_true[dir_mask]) if np.any(dir_mask) else 0.0
    )

    # Recall theo từng chiều
    recall_long = float(recall_score(y_true == 1, y_pred == 1, zero_division=0))
    recall_short = float(recall_score(y_true == -1, y_pred == -1, zero_division=0))
    prec_long = float(precision_score(y_true == 1, y_pred == 1, zero_division=0))
    prec_short = float(precision_score(y_true == -1, y_pred == -1, zero_division=0))

    active_trades = int(np.sum(y_pred != 0))
    coverage_pct = float(active_trades / len(valid) * 100.0) if len(valid) > 0 else 0.0

    return {
        "n_oof_samples": int(len(valid)),
        "oof_log_loss": round(oof_logloss, 5),
        "directional_recall": round(dir_recall_exact, 4),
        "recall_long_1": round(recall_long, 4),
        "recall_short_minus1": round(recall_short, 4),
        "precision_long_1": round(prec_long, 4),
        "precision_short_minus1": round(prec_short, 4),
        "active_trade_signals": active_trades,
        "trade_coverage_pct": round(coverage_pct, 2),
        "meets_high_recall_goal": bool(dir_recall_exact >= min_target_recall),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "classes": classes,
    }


def save_primary_model(model: PrimaryEnsembleClassifier, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)


def load_primary_model(model_path: Path) -> PrimaryEnsembleClassifier:
    return joblib.load(model_path)


def derive_meta_labels(
    close: pd.Series,
    primary_side: pd.Series,
    trgt: pd.Series,
    pt_sl: Sequence[float] = (2.0, 1.0),
    vertical_days: int = 20,
    min_ret: float = 0.001,
    ohlc: Optional[pd.DataFrame] = None,
    execution: str = "close",
) -> pd.DataFrame:
    """Tạo nhãn nhị phân cho tín hiệu giao dịch của Primary bằng Triple-Barrier.

    execution='next_open' (cần ohlc): nhãn theo đúng quy ước khớp lệnh của backtest.
    """
    columns = ["t1", "trgt", "side", "barrier_type", "meta_ret", "meta_label"]
    active_side = primary_side[primary_side != 0].astype(float)
    if active_side.empty:
        return pd.DataFrame(
            columns=columns,
            index=pd.DatetimeIndex([], tz=close.index.tz, name="t0"),
        )

    t_events = pd.DatetimeIndex(active_side.index, name="t0")
    t1_vertical = add_vertical_barrier(
        close_index=close.index,
        t_events=t_events,
        num_trading_days=vertical_days,
    )
    events_meta = get_events(
        close=close,
        t_events=t_events,
        pt_sl=pt_sl,
        trgt=trgt,
        min_ret=min_ret,
        t1=t1_vertical,
        side=active_side,
        ohlc=ohlc,
        execution=execution,
    )
    bins_meta = get_bins(events=events_meta, close=close)
    return pd.DataFrame(
        {
            "t1": events_meta["t1"],
            "trgt": events_meta["trgt"],
            "side": events_meta["side"].astype(int),
            "barrier_type": events_meta["barrier_type"],
            "meta_ret": bins_meta["ret"].astype(float),
            "meta_label": bins_meta["bin"].astype(int),
        },
        index=events_meta.index,
    )


def build_meta_features(
    X_base: pd.DataFrame,
    primary_proba_df: pd.DataFrame,
    primary_side: pd.Series,
) -> pd.DataFrame:
    """Ghép đặc trưng gốc với xác suất OOF và hướng giao dịch từ Primary."""
    common_idx = (
        X_base.index.intersection(primary_proba_df.index)
        .intersection(primary_side.index)
        .sort_values()
    )
    X_meta = X_base.loc[common_idx].copy()
    proba_sub = primary_proba_df.loc[common_idx]
    side_sub = primary_side.loc[common_idx].astype(float)

    prob_cols = [col for col in ("prob_-1", "prob_0", "prob_1") if col in proba_sub]
    for col in prob_cols:
        X_meta[f"primary_{col}"] = proba_sub[col].to_numpy(dtype=np.float64)

    side_values = side_sub.to_numpy(dtype=np.float64)
    p1 = (
        proba_sub["prob_1"].to_numpy(dtype=np.float64)
        if "prob_1" in proba_sub
        else np.zeros(len(common_idx))
    )
    pm1 = (
        proba_sub["prob_-1"].to_numpy(dtype=np.float64)
        if "prob_-1" in proba_sub
        else np.zeros(len(common_idx))
    )
    X_meta["primary_side"] = side_values
    X_meta["primary_chosen_prob"] = np.where(
        side_values > 0, p1, np.where(side_values < 0, pm1, 0.0)
    )
    X_meta["primary_dir_margin"] = np.abs(p1 - pm1)
    return X_meta


def build_meta_xgb(
    n_estimators: int = 500,
    max_depth: int = 3,
    learning_rate: float = 0.02,
    subsample: float = 0.75,
    colsample_bytree: float = 0.70,
    reg_lambda: float = 3.0,
    early_stopping_rounds: Optional[int] = 30,
    random_state: int = 42,
    n_jobs: int = -1,
) -> XGBClassifier:
    """Khởi tạo XGBoost nhị phân cho mô hình Meta-Labeling."""
    params: Dict[str, Any] = {
        "n_estimators": int(n_estimators),
        "max_depth": int(max_depth),
        "learning_rate": float(learning_rate),
        "subsample": float(subsample),
        "colsample_bytree": float(colsample_bytree),
        "reg_lambda": float(reg_lambda),
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": int(random_state),
        "n_jobs": int(n_jobs),
    }
    if early_stopping_rounds is not None and early_stopping_rounds > 0:
        params["early_stopping_rounds"] = int(early_stopping_rounds)
    return XGBClassifier(**params)


def tune_meta_xgb_purged(
    X_meta: pd.DataFrame,
    y_meta: pd.Series,
    t1: pd.Series,
    sample_weights: pd.Series,
    n_iter: int = 20,
    n_splits: int = 5,
    pct_embargo: float = 0.015,
    min_embargo_bars: int = 20,
    max_selected_features: int = 45,
    param_distributions: Optional[Dict[str, List[Any]]] = None,
    random_state: int = 42,
    fold_feature_sets: Optional[List[Dict[str, Any]]] = None,
) -> TuningResult:
    """Tối ưu Meta-XGBoost bằng Random Search có Purged K-Fold."""
    return purged_random_search(
        X=X_meta,
        y=y_meta.astype(int),
        t1=t1,
        sample_weights=sample_weights,
        model_type="xgb",
        n_iter=n_iter,
        n_splits=n_splits,
        pct_embargo=pct_embargo,
        min_embargo_bars=min_embargo_bars,
        max_selected_features=max_selected_features,
        param_distributions=param_distributions,
        random_state=random_state,
        fold_feature_sets=fold_feature_sets,
    )


def generate_meta_oof_predictions(
    X_meta: pd.DataFrame,
    y_meta: pd.Series,
    t1: pd.Series,
    sample_weights: pd.Series,
    xgb_params: Optional[Dict[str, Any]] = None,
    n_splits: int = 5,
    pct_embargo: float = 0.015,
    min_embargo_bars: int = 20,
    max_selected_features: int = 45,
    val_split_ratio: float = 0.15,
    random_state: int = 42,
    fold_feature_sets: Optional[List[Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Sinh xác suất OOF cho Meta-Labeling bằng Purged K-Fold."""
    xgb_params = xgb_params or {}
    y_arr = y_meta.astype(int).to_numpy()
    pkf = PurgedKFold(
        n_splits=n_splits,
        t1=t1,
        pct_embargo=pct_embargo,
        min_embargo_bars=min_embargo_bars,
    )

    oof_prob = np.full(len(X_meta), np.nan, dtype=np.float64)
    oof_fold = np.full(len(X_meta), -1, dtype=np.int64)

    for fold_idx, (tr_idx, val_idx) in enumerate(pkf.split(X_meta, y_meta)):
        if len(tr_idx) < 15 or len(val_idx) == 0:
            continue

        Xf = _fold_feature_view(X_meta, val_idx, fold_feature_sets)

        prep = FoldFeaturePreprocessor(
            max_features=max_selected_features,
            random_state=random_state + fold_idx,
        )
        X_tr_full = prep.fit_transform(Xf.iloc[tr_idx], y_meta.iloc[tr_idx])
        X_val = prep.transform(Xf.iloc[val_idx])
        w_tr_full = sample_weights.iloc[tr_idx].to_numpy(dtype=np.float64)

        inner_tr, inner_val = _create_purged_inner_val_split(
            tr_idx, X_meta.index, t1, val_ratio=val_split_ratio
        )
        if len(inner_val) > 0 and len(np.unique(y_arr[inner_tr])) == 2:
            X_tr_xgb = prep.transform(Xf.iloc[inner_tr])
            y_tr_xgb = y_arr[inner_tr]
            w_tr_xgb = sample_weights.iloc[inner_tr].to_numpy(dtype=np.float64)
            X_va_xgb = prep.transform(Xf.iloc[inner_val])
            y_va_xgb = y_arr[inner_val]
            w_va_xgb = sample_weights.iloc[inner_val].to_numpy(dtype=np.float64)
            es_rounds = xgb_params.get("early_stopping_rounds", 30)
        else:
            X_tr_xgb = X_tr_full
            y_tr_xgb = y_arr[tr_idx]
            w_tr_xgb = w_tr_full
            X_va_xgb = None
            y_va_xgb = None
            w_va_xgb = None
            es_rounds = None

        clf = build_meta_xgb(
            n_estimators=xgb_params.get(
                "optimal_n_estimators", xgb_params.get("n_estimators", 500)
            ),
            max_depth=xgb_params.get("max_depth", 3),
            learning_rate=xgb_params.get("learning_rate", 0.02),
            subsample=xgb_params.get("subsample", 0.75),
            colsample_bytree=xgb_params.get("colsample_bytree", 0.70),
            reg_lambda=xgb_params.get("reg_lambda", 3.0),
            early_stopping_rounds=es_rounds,
            random_state=random_state + 300 + fold_idx,
        )
        _fit_xgb_with_balanced_weights(
            model=clf,
            X_tr=X_tr_xgb,
            y_tr_enc=y_tr_xgb,
            w_tr=w_tr_xgb,
            classes_enc=np.array([0, 1]),
            X_val=X_va_xgb,
            y_val_enc=y_va_xgb,
            w_val=w_va_xgb,
        )
        oof_prob[val_idx] = clf.predict_proba(X_val)[:, 1]
        oof_fold[val_idx] = fold_idx

    return pd.DataFrame(
        {
            "meta_prob": oof_prob,
            "meta_true": y_arr,
            "t1": t1,
            "cv_fold": oof_fold,
        },
        index=X_meta.index,
    )


def optimize_meta_threshold(
    y_true: pd.Series,
    meta_prob: pd.Series,
    trade_returns: Optional[pd.Series] = None,
    metric: str = "f1",
    min_threshold: float = 0.45,
    max_threshold: float = 0.75,
    n_grid: int = 61,
    min_trades_ratio: float = 0.15,
) -> Dict[str, Any]:
    """Chọn ngưỡng Meta-Model chỉ từ dự báo OOF trên validation."""
    if metric not in {"f1", "sharpe"}:
        raise ValueError("metric chỉ hỗ trợ 'f1' hoặc 'sharpe'.")

    valid_mask = meta_prob.notna() & y_true.notna()
    valid_idx = y_true.index[valid_mask]
    y_arr = y_true.loc[valid_idx].astype(int).to_numpy()
    p_arr = meta_prob.loc[valid_idx].astype(float).to_numpy()
    r_arr = (
        trade_returns.reindex(valid_idx).fillna(0.0).to_numpy(dtype=float)
        if trade_returns is not None
        else None
    )
    if metric == "sharpe" and r_arr is None:
        raise ValueError("Cần cung cấp trade_returns khi tối ưu ngưỡng theo 'sharpe'.")

    grid = np.linspace(min_threshold, max_threshold, n_grid)
    min_required_trades = max(5, int(np.ceil(len(y_arr) * min_trades_ratio)))
    best_thresh = 0.50
    best_score = -np.inf
    history: List[Dict[str, float]] = []

    for threshold in grid:
        preds = (p_arr >= threshold).astype(int)
        n_selected = int(preds.sum())
        if n_selected < min_required_trades:
            continue

        f1_val = float(f1_score(y_arr, preds, zero_division=0))
        if metric == "f1":
            score = f1_val
        else:
            selected_returns = r_arr[preds == 1]
            std_returns = (
                float(np.std(selected_returns, ddof=1))
                if len(selected_returns) > 1
                else 0.0
            )
            score = (
                float(np.mean(selected_returns) / std_returns * np.sqrt(len(selected_returns)))
                if std_returns > 1e-12
                else -np.inf
            )

        history.append(
            {
                "threshold": round(float(threshold), 4),
                "score": round(float(score), 5),
                "f1": round(f1_val, 4),
                "n_selected": n_selected,
            }
        )
        if score > best_score:
            best_score = score
            best_thresh = float(threshold)

    return {
        "best_threshold": round(best_thresh, 4),
        "best_val_score": round(float(best_score), 5) if np.isfinite(best_score) else 0.0,
        "metric": metric,
        "grid_evaluations": history,
    }


def build_meta_training_weights(
    df_weights: pd.DataFrame,
    index: pd.Index,
    mode: str = "uniqueness_decay",
) -> pd.Series:
    """Tạo trọng số huấn luyện cho Meta-Model.

    - "sample_weight": dùng nguyên trọng số Bước 5 (uniqueness x |ret| x time decay).
      Với rào PT/SL bất đối xứng (2σ/1σ), |ret| của lệnh thắng lớn hơn lệnh thua nên
      trọng số này làm lệch xác suất meta lên trên tỷ lệ thắng thực.
    - "uniqueness_decay": chỉ dùng avg_uniqueness x time_decay (bỏ ret_weight),
      chuẩn hóa về trung bình 1, để xác suất meta phản ánh đúng tỷ lệ thắng.
    """
    if mode not in {"sample_weight", "uniqueness_decay"}:
        raise ValueError("mode chỉ hỗ trợ 'sample_weight' hoặc 'uniqueness_decay'.")
    sub = df_weights.reindex(index)
    if mode == "sample_weight":
        col = "sample_weight" if "sample_weight" in sub.columns else sub.columns[0]
        return sub[col].fillna(1.0).astype(float).rename("meta_weight")
    missing = [c for c in ("avg_uniqueness", "time_decay") if c not in sub.columns]
    if missing:
        raise KeyError(f"Thiếu cột trọng số {missing} để tạo meta weights.")
    raw = (sub["avg_uniqueness"] * sub["time_decay"]).astype(float)
    raw = raw.fillna(raw.mean() if raw.notna().any() else 1.0)
    total = float(raw.sum())
    if total <= 0.0:
        return pd.Series(1.0, index=index, name="meta_weight")
    return (raw * (len(raw) / total)).rename("meta_weight")


def optimize_meta_threshold_walkforward(
    y_true: pd.Series,
    meta_prob: pd.Series,
    cv_fold: pd.Series,
    trade_returns: Optional[pd.Series] = None,
    metric: str = "sharpe",
    min_threshold: float = 0.45,
    max_threshold: float = 0.90,
    n_grid: int = 91,
    min_trades_ratio: float = 0.15,
    min_train_folds: int = 2,
) -> Dict[str, Any]:
    """Chọn ngưỡng Meta theo walk-forward giữa các fold OOF (chỉ dữ liệu Development).

    Với mỗi fold k >= min_train_folds: chọn ngưỡng trên các fold < k, áp lên fold k.
    Ngưỡng cuối = trung vị các ngưỡng đã chọn (ổn định hơn một ngưỡng chọn in-sample
    trên toàn bộ OOF). Hiệu năng walk-forward được trả về để đánh giá trung thực.
    """
    folds = cv_fold.reindex(y_true.index)
    fold_ids = sorted(int(f) for f in folds.dropna().unique() if int(f) >= 0)
    per_fold: List[Dict[str, Any]] = []
    chosen: List[float] = []
    for k in fold_ids:
        if k < min_train_folds:
            continue
        tr_mask = (folds >= 0) & (folds < k)
        te_mask = folds == k
        res = optimize_meta_threshold(
            y_true=y_true[tr_mask],
            meta_prob=meta_prob.reindex(y_true.index)[tr_mask],
            trade_returns=trade_returns.reindex(y_true.index)[tr_mask] if trade_returns is not None else None,
            metric=metric,
            min_threshold=min_threshold,
            max_threshold=max_threshold,
            n_grid=n_grid,
            min_trades_ratio=min_trades_ratio,
        )
        thr = float(res["best_threshold"])
        chosen.append(thr)
        y_te = y_true[te_mask].astype(int)
        p_te = meta_prob.reindex(y_true.index)[te_mask]
        keep = (p_te >= thr).to_numpy()
        entry: Dict[str, Any] = {
            "fold": k,
            "threshold": round(thr, 4),
            "n_fold": int(te_mask.sum()),
            "n_kept": int(keep.sum()),
            "precision_all": round(float(y_te.mean()), 4) if len(y_te) else None,
            "precision_kept": round(float(y_te[keep].mean()), 4) if keep.any() else None,
        }
        if trade_returns is not None:
            r_te = trade_returns.reindex(y_true.index)[te_mask].fillna(0.0)
            entry["mean_ret_all"] = round(float(r_te.mean()), 5) if len(r_te) else None
            entry["mean_ret_kept"] = round(float(r_te[keep].mean()), 5) if keep.any() else None
        per_fold.append(entry)

    full = optimize_meta_threshold(
        y_true=y_true,
        meta_prob=meta_prob,
        trade_returns=trade_returns,
        metric=metric,
        min_threshold=min_threshold,
        max_threshold=max_threshold,
        n_grid=n_grid,
        min_trades_ratio=min_trades_ratio,
    )
    if chosen:
        best = float(np.median(chosen))
    else:
        best = float(full["best_threshold"])
    return {
        "best_threshold": round(best, 4),
        "best_val_score": full["best_val_score"],
        "metric": metric,
        "selection": "walk_forward_median" if chosen else "full_oof",
        "full_oof_threshold": full["best_threshold"],
        "walk_forward": per_fold,
    }


def compute_bet_size_from_prob(
    prob: np.ndarray | pd.Series,
    side: np.ndarray | pd.Series,
    prob_threshold: float = 0.50,
) -> np.ndarray:
    """Đổi xác suất Meta và hướng giao dịch thành kích thước cược có dấu."""
    prob_arr = np.asarray(prob, dtype=np.float64)
    side_arr = np.asarray(side, dtype=np.float64)
    if prob_arr.shape != side_arr.shape:
        raise ValueError("prob và side phải có cùng shape.")

    cutoff = max(float(prob_threshold), 0.50 + 1e-9)
    active_mask = (prob_arr >= cutoff) & (side_arr != 0)
    prob_clipped = np.clip(prob_arr, 1e-6, 1.0 - 1e-6)
    z_stat = (prob_clipped - 0.5) / np.sqrt(prob_clipped * (1.0 - prob_clipped))
    raw_size = np.where(active_mask, 2.0 * norm.cdf(z_stat) - 1.0, 0.0)
    return side_arr * np.clip(raw_size, 0.0, 1.0)


def avg_active_signals(signals: pd.Series, t1: pd.Series) -> pd.Series:
    """Trung bình hóa vị thế đang mở trong các khoảng hoạt động [t0, t1)."""
    if signals.empty:
        return signals.copy()

    df0 = pd.DataFrame({"signal": signals, "t1": t1}).dropna(subset=["signal"])
    t_points = (
        df0.index.union(pd.DatetimeIndex(df0["t1"].dropna()))
        .drop_duplicates()
        .sort_values()
    )
    avg_vals = np.zeros(len(t_points), dtype=np.float64)
    signal_values = df0["signal"].to_numpy(dtype=np.float64)
    start_times = df0.index.to_numpy()
    end_times = df0["t1"].to_numpy()

    for i, timestamp in enumerate(t_points):
        active_mask = (start_times <= timestamp) & (
            (timestamp < end_times) | (start_times == end_times)
        )
        if np.any(active_mask):
            avg_vals[i] = float(np.mean(signal_values[active_mask]))

    return pd.Series(avg_vals, index=t_points, name="avg_signal").reindex(df0.index).fillna(0.0)


def discrete_signal(
    signal: pd.Series | np.ndarray,
    step_size: float = 0.05,
) -> pd.Series | np.ndarray:
    """Rời rạc hóa kích thước vị thế theo bước cố định trong [-1, 1]."""
    if step_size <= 0.0:
        return signal

    values = np.asarray(signal, dtype=np.float64)
    discrete_values = np.clip(np.round(values / step_size) * step_size, -1.0, 1.0)
    discrete_values = np.where(np.abs(discrete_values) < 1e-12, 0.0, discrete_values)
    if isinstance(signal, pd.Series):
        return pd.Series(discrete_values, index=signal.index, name=signal.name)
    return discrete_values


def get_meta_bet_signals(
    meta_prob: pd.Series,
    primary_side: pd.Series,
    t1: pd.Series,
    prob_threshold: float = 0.50,
    step_size: float = 0.05,
    average_active: bool = True,
    size_mode: str = "afml",
) -> pd.DataFrame:
    """Chuyển xác suất Meta thành tín hiệu đã lọc, trung bình và rời rạc hóa.

    size_mode:
    - "afml": size = 2*Phi(z) - 1 với z = (p - 0.5)/sqrt(p(1-p)) (AFML 10.1). Khi xác suất meta
      chỉ quanh 0.5 (chưa hiệu chuẩn), size chỉ ~0.03 -> chiến lược gần như không vào vốn.
    - "filter": meta chỉ làm bộ lọc vào/không vào; lệnh được giữ nhận size đầy đủ 1.0.
    """
    if size_mode not in {"afml", "filter"}:
        raise ValueError("size_mode chỉ hỗ trợ 'afml' hoặc 'filter'.")
    side = primary_side.reindex(meta_prob.index)
    end_times = t1.reindex(meta_prob.index)
    if side.isna().any():
        raise ValueError("primary_side phải có giá trị cho mọi thời điểm trong meta_prob.")

    raw_signal = pd.Series(
        compute_bet_size_from_prob(
            prob=meta_prob,
            side=side,
            prob_threshold=prob_threshold,
        ),
        index=meta_prob.index,
        name="raw_bet_signal",
    )
    if size_mode == "filter":
        # Lệnh được giữ khi meta_prob >= ngưỡng (kể cả ngưỡng < 0.5), size đầy đủ theo chiều primary
        keep = (meta_prob.to_numpy(dtype=np.float64) >= float(prob_threshold)) & (
            side.to_numpy(dtype=np.float64) != 0
        )
        raw_signal = pd.Series(
            np.where(keep, np.sign(side.to_numpy(dtype=np.float64)), 0.0),
            index=meta_prob.index,
            name="raw_bet_signal",
        )
    # Chỉ trung bình hóa |size| giữa các lệnh ĐƯỢC GIỮ đang mở đồng thời (AFML 10.4),
    # rồi gắn lại đúng chiều của chính lệnh đó. Trước đây hàm lấy trung bình có dấu
    # trên mọi sự kiện (kể cả lệnh bị meta loại = 0 và lệnh ngược chiều), khiến lệnh bị
    # loại vẫn được giao dịch, lệnh được giữ bị kéo về 0 và một số lệnh bị đảo chiều.
    kept_mask = raw_signal.abs() > 0.0
    smoothed_signal = pd.Series(0.0, index=raw_signal.index, name="avg_active_signal")
    if kept_mask.any():
        kept_size = raw_signal[kept_mask].abs()
        if average_active:
            avg_size = avg_active_signals(kept_size, t1=end_times[kept_mask])
        else:
            avg_size = kept_size
        smoothed_signal.loc[kept_mask] = (
            np.sign(raw_signal[kept_mask]) * avg_size.reindex(kept_size.index)
        ).to_numpy()
    final_signal = discrete_signal(smoothed_signal, step_size=step_size)

    return pd.DataFrame(
        {
            "primary_side": side.astype(int),
            "meta_prob": meta_prob.astype(float),
            "meta_decision": (meta_prob >= prob_threshold).astype(int),
            "raw_bet_size": np.abs(raw_signal),
            "raw_bet_signal": raw_signal,
            "avg_active_signal": smoothed_signal,
            "bet_signal": final_signal,
            "bet_size": np.abs(final_signal),
        },
        index=meta_prob.index,
    )


class MetaLabelingSystem(BaseEstimator, ClassifierMixin):
    """Đóng gói Meta-XGBoost, tiền xử lý đặc trưng và suy luận kích thước cược."""

    def __init__(
        self,
        xgb_params: Optional[Dict[str, Any]] = None,
        max_selected_features: int = 45,
        prob_threshold: float = 0.50,
        step_size: float = 0.05,
        average_active: bool = True,
        val_split_ratio: float = 0.15,
        random_state: int = 42,
        size_mode: str = "afml",
    ) -> None:
        self.size_mode = str(size_mode)
        self.xgb_params = xgb_params or {}
        self.max_selected_features = int(max_selected_features)
        self.prob_threshold = float(prob_threshold)
        self.step_size = float(step_size)
        self.average_active = bool(average_active)
        self.val_split_ratio = float(val_split_ratio)
        self.random_state = int(random_state)

    def fit(
        self,
        X_meta: pd.DataFrame,
        y_meta: pd.Series,
        t1: pd.Series,
        sample_weights: pd.Series,
    ) -> "MetaLabelingSystem":
        self.classes_ = np.array([0, 1])
        y_arr = y_meta.astype(int).to_numpy()
        self.preprocessor_ = FoldFeaturePreprocessor(
            max_features=self.max_selected_features,
            random_state=self.random_state,
        )
        X_mat = self.preprocessor_.fit_transform(X_meta, y_meta)
        weights = sample_weights.to_numpy(dtype=np.float64)

        all_idx = np.arange(len(X_meta))
        inner_tr, inner_val = _create_purged_inner_val_split(
            all_idx, X_meta.index, t1, val_ratio=self.val_split_ratio
        )
        if len(inner_val) > 0 and len(np.unique(y_arr[inner_tr])) == 2:
            X_tr = self.preprocessor_.transform(X_meta.iloc[inner_tr])
            y_tr = y_arr[inner_tr]
            w_tr = sample_weights.iloc[inner_tr].to_numpy(dtype=np.float64)
            X_val = self.preprocessor_.transform(X_meta.iloc[inner_val])
            y_val = y_arr[inner_val]
            w_val = sample_weights.iloc[inner_val].to_numpy(dtype=np.float64)
            es_rounds = self.xgb_params.get("early_stopping_rounds", 30)
        else:
            X_tr, y_tr, w_tr = X_mat, y_arr, weights
            X_val = y_val = w_val = None
            es_rounds = None

        self.meta_xgb_ = build_meta_xgb(
            n_estimators=self.xgb_params.get(
                "optimal_n_estimators", self.xgb_params.get("n_estimators", 500)
            ),
            max_depth=self.xgb_params.get("max_depth", 3),
            learning_rate=self.xgb_params.get("learning_rate", 0.02),
            subsample=self.xgb_params.get("subsample", 0.75),
            colsample_bytree=self.xgb_params.get("colsample_bytree", 0.70),
            reg_lambda=self.xgb_params.get("reg_lambda", 3.0),
            early_stopping_rounds=es_rounds,
            random_state=self.random_state + 44,
        )
        _fit_xgb_with_balanced_weights(
            model=self.meta_xgb_,
            X_tr=X_tr,
            y_tr_enc=y_tr,
            w_tr=w_tr,
            classes_enc=self.classes_,
            X_val=X_val,
            y_val_enc=y_val,
            w_val=w_val,
        )
        return self

    def predict_proba(self, X_meta: pd.DataFrame) -> np.ndarray:
        X_mat = self.preprocessor_.transform(X_meta)
        return self.meta_xgb_.predict_proba(X_mat)

    def predict_signals(
        self,
        X_meta: pd.DataFrame,
        primary_side: pd.Series,
        t1: pd.Series,
    ) -> pd.DataFrame:
        probabilities = pd.Series(
            self.predict_proba(X_meta)[:, 1],
            index=X_meta.index,
            name="meta_prob",
        )
        return get_meta_bet_signals(
            meta_prob=probabilities,
            primary_side=primary_side,
            t1=t1,
            prob_threshold=self.prob_threshold,
            step_size=self.step_size,
            average_active=self.average_active,
            size_mode=getattr(self, "size_mode", "afml"),
        )


def evaluate_primary_vs_meta(
    y_meta_true: pd.Series,
    primary_chosen_prob: pd.Series,
    meta_prob: pd.Series,
    threshold: float = 0.50,
    trade_returns: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """So sánh tín hiệu Primary với tín hiệu đã lọc bằng Meta-Model."""
    valid_idx = y_meta_true.dropna().index.intersection(meta_prob.dropna().index)
    if valid_idx.empty:
        raise ValueError("Không có dự báo meta hợp lệ để đánh giá.")

    y_true = y_meta_true.loc[valid_idx].astype(int).to_numpy()
    primary_prob = (
        primary_chosen_prob.reindex(valid_idx).fillna(0.5).to_numpy(dtype=float)
    )
    meta_prob_values = meta_prob.loc[valid_idx].to_numpy(dtype=float)
    y_pred_primary = np.ones_like(y_true, dtype=int)
    y_pred_meta = (meta_prob_values >= float(threshold)).astype(int)

    def compute_stats(
        y_values: np.ndarray,
        predictions: np.ndarray,
        scores: np.ndarray,
    ) -> Dict[str, Any]:
        cm = confusion_matrix(y_values, predictions, labels=[0, 1])
        tn, fp, fn, tp = [int(value) for value in cm.ravel()]
        auc = (
            float(roc_auc_score(y_values, scores))
            if len(np.unique(y_values)) == 2
            else None
        )
        return {
            "n_signals_taken": int(np.sum(predictions == 1)),
            "precision": round(
                float(precision_score(y_values, predictions, zero_division=0)), 4
            ),
            "recall": round(
                float(recall_score(y_values, predictions, zero_division=0)), 4
            ),
            "f1_score": round(float(f1_score(y_values, predictions, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(y_values, predictions)), 4),
            "roc_auc": round(auc, 4) if auc is not None else None,
            "confusion_matrix_labels_0_1": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }

    primary_stats = compute_stats(y_true, y_pred_primary, primary_prob)
    meta_stats = compute_stats(y_true, y_pred_meta, meta_prob_values)
    false_positives_removed = primary_stats["fp"] - meta_stats["fp"]
    report: Dict[str, Any] = {
        "n_candidate_trades": int(len(y_true)),
        "threshold_used": round(float(threshold), 4),
        "primary_only": primary_stats,
        "primary_plus_meta": meta_stats,
        "improvements": {
            "precision_delta": round(
                meta_stats["precision"] - primary_stats["precision"], 4
            ),
            "f1_delta": round(meta_stats["f1_score"] - primary_stats["f1_score"], 4),
            "false_positives_removed": int(false_positives_removed),
            "false_positives_reduction_pct": round(
                false_positives_removed / primary_stats["fp"] * 100.0
                if primary_stats["fp"] > 0
                else 0.0,
                2,
            ),
        },
    }

    if trade_returns is not None:
        returns = trade_returns.reindex(valid_idx).fillna(0.0).to_numpy(dtype=float)
        selected_returns = returns[y_pred_meta == 1]
        report["return_diagnostics"] = {
            "primary_mean_trade_ret": round(float(np.mean(returns)), 5),
            "meta_mean_trade_ret": (
                round(float(np.mean(selected_returns)), 5)
                if len(selected_returns) > 0
                else 0.0
            ),
        }
    return report