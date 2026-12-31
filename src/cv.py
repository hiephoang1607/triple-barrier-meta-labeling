from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def get_train_times(
    t1: pd.Series,
    test_times: pd.Series,
) -> pd.Series:
    """
    Loại bỏ (Purge) khỏi tập huấn luyện mọi quan sát i có khoảng nhãn [t_{i,0}, t_{i,1}]
    chồng lấn lên bất kỳ khoảng [t_{j,0}, t_{j,1}] nào của tập kiểm thử.

    Ba điều kiện đủ gây chồng lấn:
      1. t_{j,0} <= t_{i,0} <= t_{j,1}  (mẫu train bắt đầu bên trong khoảng test)
      2. t_{j,0} <= t_{i,1} <= t_{j,1}  (mẫu train kết thúc bên trong khoảng test)
      3. t_{i,0} <= t_{j,0} <= t_{j,1} <= t_{i,1}  (mẫu train bao trùm toàn bộ khoảng test)
    """
    if not isinstance(t1, pd.Series) or not isinstance(test_times, pd.Series):
        raise ValueError("Cả t1 và test_times phải là pd.Series được đánh chỉ mục theo t0.")

    trn = t1.copy(deep=True)
    for start_test, end_test in test_times.items():
        if pd.isna(start_test) or pd.isna(end_test):
            continue
        df0 = trn[(start_test <= trn.index) & (trn.index <= end_test)].index
        df1 = trn[(start_test <= trn) & (trn <= end_test)].index
        df2 = trn[(trn.index <= start_test) & (end_test <= trn)].index
        trn = trn.drop(df0.union(df1).union(df2))
    return trn


def get_embargo_times(
    times: pd.DatetimeIndex,
    pct_embargo: float = 0.01,
    min_embargo_bars: int = 0,
) -> pd.Series:
    """
    Tính mốc thời gian kết thúc vùng cách ly (Embargo) ngay sau mỗi mốc quan sát
    (AFML Snippet 7.2): h = max(ceil(T * pct_embargo), min_embargo_bars).
    """
    n_obs = len(times)
    if n_obs == 0:
        return pd.Series(dtype="datetime64[ns]")

    step = max(int(np.ceil(n_obs * float(pct_embargo))), int(min_embargo_bars))
    if step <= 0:
        return pd.Series(times, index=times)
    if step >= n_obs:
        return pd.Series(times[-1], index=times)

    mbrg_head = pd.Series(times[step:], index=times[:-step])
    mbrg_tail = pd.Series(times[-1], index=times[-step:])
    return pd.concat([mbrg_head, mbrg_tail])


class PurgedKFold(KFold):
    """
    Kiểm thử chéo Purged K-Fold kèm vùng đệm Embargo cho dữ liệu chuỗi thời gian tài chính
    có nhãn chồng lấn [t0, t1].

    Đặc tính bắt buộc:
    - shuffle=False: giữ nguyên cấu trúc khối thời gian liên tục cho tập test.
    - Purging: xóa toàn bộ mẫu train có [t0, t1] giao với [t0_test_min, t1_test_max].
    - Embargo: cách ly ít nhất max(ceil(N * pct_embargo), min_embargo_bars) quan sát
      (hoặc phiên giao dịch nếu cung cấp bar_index) ngay sau tập test.
    """

    def __init__(
        self,
        n_splits: int = 5,
        t1: Optional[pd.Series] = None,
        pct_embargo: float = 0.01,
        min_embargo_bars: int = 20,
        bar_index: Optional[pd.DatetimeIndex] = None,
    ) -> None:
        if t1 is None or not isinstance(t1, pd.Series):
            raise ValueError("PurgedKFold yêu cầu tham số 't1' là một pd.Series indexed by t0.")
        super().__init__(n_splits=n_splits, shuffle=False, random_state=None)
        self.t1 = t1
        self.pct_embargo = float(pct_embargo)
        self.min_embargo_bars = int(min_embargo_bars)
        self.bar_index = bar_index

    def get_embargo_size(self, n_samples: int) -> int:
        return max(int(np.ceil(n_samples * self.pct_embargo)), self.min_embargo_bars)

    def split(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        groups: Optional[np.ndarray] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if not X.index.equals(self.t1.index):
            raise ValueError("Chỉ mục (index) của X và t1 phải khớp nhau hoàn toàn.")
        if self.t1.isna().any():
            raise ValueError("Chuỗi t1 không được chứa giá trị NaT khi chia PurgedKFold.")

        n_samples = X.shape[0]
        if self.n_splits > n_samples:
            raise ValueError(
                f"n_splits={self.n_splits} không thể lớn hơn số quan sát ({n_samples})."
            )

        indices = np.arange(n_samples)
        embargo_events = self.get_embargo_size(n_samples)

        t0_arr = X.index.to_numpy()
        t1_arr = self.t1.to_numpy()

        # Chia thành n_splits khối liên tục theo thời gian (không xáo trộn)
        test_ranges = [
            (fold_idx[0], fold_idx[-1] + 1)
            for fold_idx in np.array_split(indices, self.n_splits)
            if len(fold_idx) > 0
        ]

        for start_idx, end_idx in test_ranges:
            test_indices = indices[start_idx:end_idx]
            t0_test_min = X.index[start_idx]
            t1_test_max = self.t1.iloc[start_idx:end_idx].max()

            # 1. Purging: loại bỏ mọi mẫu train có [t0_i, t1_i] giao với [t0_test_min, t1_test_max]
            overlap_mask = (t0_arr <= t1_test_max) & (t1_arr >= t0_test_min)

            # 2. Embargo: cách ly các quan sát ngay sau vùng test
            embargo_mask = np.zeros(n_samples, dtype=bool)
            embargo_mask[start_idx:end_idx] = True

            # Embargo theo số lượng quan sát sự kiện sau end_idx
            if embargo_events > 0 and end_idx < n_samples:
                embargo_end_idx = min(n_samples, end_idx + embargo_events)
                embargo_mask[end_idx:embargo_end_idx] = True

            # Nếu có trục phiên giao dịch bar_index, áp dụng thêm embargo theo phiên sau t1_test_max
            if self.bar_index is not None and self.min_embargo_bars > 0:
                pos_after_t1 = int(self.bar_index.searchsorted(t1_test_max, side="right"))
                bar_embargo_end_pos = min(
                    len(self.bar_index) - 1,
                    pos_after_t1 + self.min_embargo_bars - 1,
                )
                embargo_cutoff_time = self.bar_index[bar_embargo_end_pos]
                after_test_mask = indices >= end_idx
                embargo_mask |= after_test_mask & (t0_arr <= embargo_cutoff_time)

            train_mask = (~overlap_mask) & (~embargo_mask)
            train_indices = indices[train_mask]
            yield train_indices, test_indices


def _align_proba_columns(
    raw_proba: np.ndarray,
    fitted_classes: np.ndarray,
    all_classes: np.ndarray,
) -> np.ndarray:
    """
    Khắc phục lỗi scikit-learn #6231:
    Đảm bảo ma trận xác suất dự báo luôn có đầy đủ cột tương ứng với mọi nhãn lớp
    ngay cả khi một fold huấn luyện cụ thể thiếu mất một lớp hiếm.
    """
    aligned = np.zeros((raw_proba.shape[0], len(all_classes)), dtype=np.float64)
    col_map = {cls_val: idx for idx, cls_val in enumerate(all_classes)}
    for local_col, cls_val in enumerate(fitted_classes):
        aligned[:, col_map[cls_val]] = raw_proba[:, local_col]
    return aligned


def purged_cv_score(
    clf: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    sample_weight: Optional[pd.Series] = None,
    scoring: str = "neg_log_loss",
    t1: Optional[pd.Series] = None,
    cv: int = 5,
    cv_gen: Optional[PurgedKFold] = None,
    pct_embargo: float = 0.01,
    min_embargo_bars: int = 20,
    bar_index: Optional[pd.DatetimeIndex] = None,
) -> np.ndarray:
    """
    Hàm chấm điểm Cross-Validation chuẩn tài chính, khắc phục hai lỗi
    kinh điển của sklearn.model_selection.cross_val_score:
      1. Truyền đầy đủ `labels=all_classes` vào `log_loss` để tránh lỗi khi fold thiếu lớp.
      2. Truyền đồng bộ `sample_weight` vào cả bước huấn luyện (`fit`) lẫn bước chấm điểm (`scoring`).
    """
    if scoring not in {"neg_log_loss", "accuracy", "f1"}:
        raise ValueError("scoring chỉ hỗ trợ 'neg_log_loss', 'accuracy', hoặc 'f1'.")

    if cv_gen is None:
        cv_gen = PurgedKFold(
            n_splits=cv,
            t1=t1,
            pct_embargo=pct_embargo,
            min_embargo_bars=min_embargo_bars,
            bar_index=bar_index,
        )

    if sample_weight is None:
        w_series = pd.Series(1.0, index=X.index, dtype=np.float64)
    else:
        w_series = sample_weight.reindex(X.index).astype(np.float64)

    all_classes = np.sort(y.unique())
    scores: List[float] = []

    for tr_idx, te_idx in cv_gen.split(X=X, y=y):
        if len(tr_idx) == 0 or len(te_idx) == 0:
            continue

        model = clone(clf)
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        w_tr = w_series.iloc[tr_idx].to_numpy()

        X_te, y_te = X.iloc[te_idx], y.iloc[te_idx]
        w_te = w_series.iloc[te_idx].to_numpy()

        # Hỗ trợ truyền sample_weight vào cả Estimator đơn lẻ lẫn sklearn Pipeline
        if isinstance(model, Pipeline):
            last_step_name = model.steps[-1][0]
            model.fit(X_tr, y_tr, **{f"{last_step_name}__sample_weight": w_tr})
        else:
            model.fit(X_tr, y_tr, sample_weight=w_tr)

        if scoring == "neg_log_loss":
            raw_prob = model.predict_proba(X_te)
            prob = _align_proba_columns(raw_prob, model.classes_, all_classes)
            prob = np.clip(prob, 1e-15, 1.0 - 1e-15)
            prob /= prob.sum(axis=1, keepdims=True)
            fold_score = -float(
                log_loss(y_te.to_numpy(), prob, sample_weight=w_te, labels=all_classes)
            )
        elif scoring == "accuracy":
            preds = model.predict(X_te)
            fold_score = float(accuracy_score(y_te.to_numpy(), preds, sample_weight=w_te))
        else:  # f1
            preds = model.predict(X_te)
            avg_mode = "binary" if set(all_classes).issubset({0, 1}) else "weighted"
            fold_score = float(
                f1_score(
                    y_te.to_numpy(),
                    preds,
                    average=avg_mode,
                    sample_weight=w_te,
                    zero_division=0,
                )
            )

        scores.append(fold_score)

    return np.asarray(scores, dtype=np.float64)


@dataclass
class OOSLockSummary:
    oos_start_date: str
    total_events: int
    dev_events_kept: int
    boundary_purged_events: int
    oos_events_locked: int
    dev_date_range: Tuple[str, str]
    oos_date_range: Tuple[str, str]
    zero_boundary_overlap: bool


def lock_oos_holdout_split(
    X: pd.DataFrame,
    labels_df: pd.DataFrame,
    weights_df: Optional[pd.DataFrame] = None,
    oos_start_date: str = "2023-01-01",
) -> Tuple[Dict[str, Any], Dict[str, Any], OOSLockSummary]:
    """
    Khóa cứng giai đoạn kiểm thử ngoài mẫu cuối cùng (2023–2025) để ngăn chặn mọi
    hành vi tinh chỉnh tham số hay chọn lọc mô hình chạm tới dữ liệu OOS:
    - Tập Development (In-Sample): t0 < oos_start_date VÀ t1 < oos_start_date
      (tự động purge các mẫu cuối năm 2022 có rào t1 vắt sang năm 2023).
    - Tập Holdout OOS (Locked): t0 >= oos_start_date.
    """
    if not X.index.equals(labels_df.index):
        raise ValueError("Index của X và labels_df phải trùng khớp hoàn toàn.")

    cutoff = pd.Timestamp(oos_start_date)
    if X.index.tz is not None and cutoff.tz is None:
        cutoff = cutoff.tz_localize(X.index.tz)

    t0 = X.index
    t1 = labels_df["t1"]

    pre_cutoff_mask = t0 < cutoff
    dev_mask = pre_cutoff_mask & (t1 < cutoff)
    boundary_purged_count = int(pre_cutoff_mask.sum() - dev_mask.sum())
    oos_mask = t0 >= cutoff

    dev_bundle: Dict[str, Any] = {
        "X": X.loc[dev_mask].copy(),
        "y": labels_df.loc[dev_mask, "bin"].astype(int).copy(),
        "t1": labels_df.loc[dev_mask, "t1"].copy(),
        "labels": labels_df.loc[dev_mask].copy(),
    }
    oos_bundle: Dict[str, Any] = {
        "X": X.loc[oos_mask].copy(),
        "y": labels_df.loc[oos_mask, "bin"].astype(int).copy(),
        "t1": labels_df.loc[oos_mask, "t1"].copy(),
        "labels": labels_df.loc[oos_mask].copy(),
    }

    if weights_df is not None:
        dev_bundle["weights"] = weights_df.loc[dev_mask].copy()
        oos_bundle["weights"] = weights_df.loc[oos_mask].copy()

    # Xác minh bất biến không rò rỉ tại ranh giới Development -> OOS
    if len(dev_bundle["X"]) > 0 and len(oos_bundle["X"]) > 0:
        max_dev_t1 = dev_bundle["t1"].max()
        min_oos_t0 = oos_bundle["X"].index.min()
        zero_overlap = bool(max_dev_t1 < min_oos_t0)
        dev_range = (str(dev_bundle["X"].index.min().date()), str(max_dev_t1.date()))
        oos_range = (
            str(min_oos_t0.date()),
            str(oos_bundle["X"].index.max().date()),
        )
    else:
        zero_overlap = True
        dev_range = ("N/A", "N/A")
        oos_range = ("N/A", "N/A")

    summary = OOSLockSummary(
        oos_start_date=str(cutoff.date()),
        total_events=int(len(X)),
        dev_events_kept=int(dev_mask.sum()),
        boundary_purged_events=boundary_purged_count,
        oos_events_locked=int(oos_mask.sum()),
        dev_date_range=dev_range,
        oos_date_range=oos_range,
        zero_boundary_overlap=zero_overlap,
    )
    return dev_bundle, oos_bundle, summary


@dataclass
class FoldAuditRecord:
    fold: int
    n_train: int
    n_test: int
    n_purged_or_embargoed: int
    overlap_violations: int
    embargo_violations: int
    test_start: str
    test_end: str


@dataclass
class CVAuditReport:
    n_splits: int
    total_samples: int
    pct_embargo: float
    min_embargo_bars: int
    effective_embargo_size: int
    total_overlap_violations: int
    total_embargo_violations: int
    passed: bool
    folds: List[FoldAuditRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def audit_purged_splits(
    X: pd.DataFrame,
    t1: pd.Series,
    cv_gen: PurgedKFold,
) -> CVAuditReport:
    """
    Kiểm toán độc lập mọi phân tách (train_idx, test_idx) của PurgedKFold:
    1. Xác minh 0% mẫu train có khoảng [t0_i, t1_i] chồng lấn với [t0_test_min, t1_test_max].
    2. Xác minh 0% mẫu train vi phạm khoảng cách cách ly embargo ngay sau fold test.
    """
    n_samples = len(X)
    embargo_size = cv_gen.get_embargo_size(n_samples)
    t0_arr = X.index.to_numpy()
    t1_arr = t1.to_numpy()

    fold_records: List[FoldAuditRecord] = []
    total_overlap_v = 0
    total_embargo_v = 0

    for fold_id, (tr_idx, te_idx) in enumerate(cv_gen.split(X)):
        assert len(np.intersect1d(tr_idx, te_idx)) == 0, (
            f"Fold {fold_id}: tập train và test giao nhau!"
        )

        t0_te_min = X.index[te_idx[0]]
        t1_te_max = t1.iloc[te_idx].max()

        # Kiểm tra 3 điều kiện chồng lấn nhãn [t0, t1]
        tr_t0 = t0_arr[tr_idx]
        tr_t1 = t1_arr[tr_idx]
        overlap_v = int(np.sum((tr_t0 <= t1_te_max) & (tr_t1 >= t0_te_min)))

        # Kiểm tra vùng embargo ngay sau chỉ số kết thúc của fold test
        te_end_pos = int(te_idx[-1]) + 1
        forbidden_embargo_idx = np.arange(
            te_end_pos, min(n_samples, te_end_pos + embargo_size)
        )
        embargo_v = int(len(np.intersect1d(tr_idx, forbidden_embargo_idx)))

        total_overlap_v += overlap_v
        total_embargo_v += embargo_v

        fold_records.append(
            FoldAuditRecord(
                fold=fold_id,
                n_train=int(len(tr_idx)),
                n_test=int(len(te_idx)),
                n_purged_or_embargoed=int(n_samples - len(tr_idx) - len(te_idx)),
                overlap_violations=overlap_v,
                embargo_violations=embargo_v,
                test_start=str(t0_te_min.date()),
                test_end=str(t1_te_max.date()),
            )
        )

    passed = (total_overlap_v == 0) and (total_embargo_v == 0)
    return CVAuditReport(
        n_splits=cv_gen.n_splits,
        total_samples=n_samples,
        pct_embargo=cv_gen.pct_embargo,
        min_embargo_bars=cv_gen.min_embargo_bars,
        effective_embargo_size=embargo_size,
        total_overlap_violations=total_overlap_v,
        total_embargo_violations=total_embargo_v,
        passed=passed,
        folds=fold_records,
    )


def compare_standard_vs_purged_cv(
    X: pd.DataFrame,
    y: pd.Series,
    t1: pd.Series,
    sample_weight: Optional[pd.Series] = None,
    k_values: Optional[List[int]] = None,
    pct_embargo: float = 0.015,
    min_embargo_bars: int = 20,
    bar_index: Optional[pd.DatetimeIndex] = None,
    estimator: Optional[BaseEstimator] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Thí nghiệm kiểm chứng rò rỉ dữ liệu:
    So sánh điểm số CV (neg_log_loss & accuracy) khi tăng số fold k giữa:
      - Standard K-Fold (không purge, không embargo -> dễ thổi phồng hiệu năng khi k tăng)
      - Purged K-Fold + Embargo (loại bỏ hoàn toàn rò rỉ nhãn chồng lấn)
    Lưu ý: Mọi phép điền khuyết (SimpleImputer) và chuẩn hóa (StandardScaler) đều nằm
    bên trong Pipeline để chỉ fit trên tập train của từng fold.
    """
    from sklearn.linear_model import LogisticRegression

    if k_values is None:
        k_values = [3, 5, 8, 10]

    if estimator is None:
        estimator = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )

    all_classes = np.sort(y.unique())
    w_series = (
        pd.Series(1.0, index=X.index, dtype=np.float64)
        if sample_weight is None
        else sample_weight.reindex(X.index).astype(np.float64)
    )

    rows: List[Dict[str, Any]] = []
    for k in k_values:
        if k < 2 or k >= len(X):
            continue

        # 1. Standard K-Fold (không purge, không embargo)
        std_kf = KFold(n_splits=k, shuffle=False)
        std_losses: List[float] = []
        std_accs: List[float] = []
        std_overlaps = 0

        for tr_idx, te_idx in std_kf.split(X):
            t0_te_min = X.index[te_idx[0]]
            t1_te_max = t1.iloc[te_idx].max()
            std_overlaps += int(
                np.sum((X.index[tr_idx] <= t1_te_max) & (t1.iloc[tr_idx] >= t0_te_min))
            )

            m_std = clone(estimator)
            w_tr = w_series.iloc[tr_idx].to_numpy()
            w_te = w_series.iloc[te_idx].to_numpy()

            if isinstance(m_std, Pipeline):
                step_name = m_std.steps[-1][0]
                m_std.fit(X.iloc[tr_idx], y.iloc[tr_idx], **{f"{step_name}__sample_weight": w_tr})
            else:
                m_std.fit(X.iloc[tr_idx], y.iloc[tr_idx], sample_weight=w_tr)

            prob_std = _align_proba_columns(
                m_std.predict_proba(X.iloc[te_idx]), m_std.classes_, all_classes
            )
            prob_std = np.clip(prob_std, 1e-15, 1.0 - 1e-15)
            prob_std /= prob_std.sum(axis=1, keepdims=True)
            std_losses.append(
                float(log_loss(y.iloc[te_idx], prob_std, sample_weight=w_te, labels=all_classes))
            )
            std_accs.append(
                float(accuracy_score(y.iloc[te_idx], m_std.predict(X.iloc[te_idx]), sample_weight=w_te))
            )

        # 2. Purged K-Fold + Embargo
        pkf = PurgedKFold(
            n_splits=k,
            t1=t1,
            pct_embargo=pct_embargo,
            min_embargo_bars=min_embargo_bars,
            bar_index=bar_index,
        )
        purged_neg_losses = purged_cv_score(
            clf=estimator,
            X=X,
            y=y,
            sample_weight=w_series,
            scoring="neg_log_loss",
            cv_gen=pkf,
        )
        purged_accs = purged_cv_score(
            clf=estimator,
            X=X,
            y=y,
            sample_weight=w_series,
            scoring="accuracy",
            cv_gen=pkf,
        )

        rows.append(
            {
                "n_splits_k": int(k),
                "std_kf_leaked_overlaps": int(std_overlaps),
                "std_kf_log_loss": round(float(np.mean(std_losses)), 5),
                "purged_kf_log_loss": round(float(-np.mean(purged_neg_losses)), 5),
                "std_kf_accuracy": round(float(np.mean(std_accs)), 4),
                "purged_kf_accuracy": round(float(np.mean(purged_accs)), 4),
                "leakage_gap_log_loss": round(
                    float(-np.mean(purged_neg_losses) - np.mean(std_losses)), 5
                ),
            }
        )

    return pd.DataFrame(rows)