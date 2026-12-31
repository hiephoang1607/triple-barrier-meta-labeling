from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, silhouette_samples
from threadpoolctl import threadpool_limits

from src.fast_sfi import SingleFeatureForest
from src.cv import PurgedKFold, _align_proba_columns

EPS = 1e-12


# 0. TÁCH TẬP TRAIN / LOCKED OOS TEST CHỐNG RÒ RỈ DỮ LIỆU (ZERO-LEAKAGE SPLIT)

def split_train_test_purged(
    event_dataset_df: pd.DataFrame,
    train_end_date: str = "2022-12-31",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Tách tập huấn luyện (<= train_end_date) và tập kiểm thử OOS bị khóa (2023-2025).

    Loại bỏ (purge) mọi mẫu huấn luyện có thời điểm chạm rào t1 tràn sang
    giai đoạn OOS để đảm bảo không có rò rỉ nhãn qua ranh giới thời gian.
    """
    df = event_dataset_df.sort_index().copy()
    tz = df.index.tz

    cutoff_ts = (
        pd.Timestamp(train_end_date, tz=tz)
        + pd.Timedelta(days=1)
        - pd.Timedelta(nanoseconds=1)
    )

    t1_series = pd.to_datetime(df["t1"])
    if t1_series.dt.tz is None and tz is not None:
        t1_series = t1_series.dt.tz_localize(tz)
    elif t1_series.dt.tz is not None and tz is not None:
        t1_series = t1_series.dt.tz_convert(tz)
    df["t1"] = t1_series

    # Train: cả t0 và t1 đều kết thúc trước hoặc tại train_end_date
    train_mask = (df.index <= cutoff_ts) & (df["t1"] <= cutoff_ts)
    # Test OOS: t0 bắt đầu sau train_end_date
    test_mask = df.index > cutoff_ts

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    if train_df.empty:
        raise ValueError(
            f"Tập huấn luyện rỗng với train_end_date='{train_end_date}'. Hãy kiểm tra lại trục thời gian."
        )
    return train_df, test_df


# 1. LỌC SƠ BỘ ĐẶC TRƯNG HẰNG SỐ / NHIỀU NaN (CHỈ FIT TRÊN TRAIN)

def pre_filter_features(
    X_train: pd.DataFrame,
    max_nan_ratio: float = 0.02,
    min_std: float = 1e-8,
    max_dominant_ratio: float = 0.995,
) -> Tuple[List[str], Dict[str, List[str]]]:
    """Loại bỏ các đặc trưng hằng số, gần hằng số hoặc chứa nhiều giá trị NaN.

    Toàn bộ thống kê kiểm tra chỉ tính trên ma trận X_train.
    """
    n_rows = len(X_train)
    dropped_nan: List[str] = []
    dropped_const: List[str] = []
    dropped_quasi_const: List[str] = []
    kept_cols: List[str] = []

    for col in X_train.columns:
        s = X_train[col]
        nan_ratio = float(s.isna().mean())
        if nan_ratio > max_nan_ratio:
            dropped_nan.append(col)
            continue

        s_clean = s.dropna()
        if len(s_clean) < 10 or float(s_clean.std(ddof=1)) <= min_std or s_clean.nunique() <= 1:
            dropped_const.append(col)
            continue

        top_freq = float(s_clean.value_counts(normalize=True, dropna=True).iloc[0])
        if top_freq > max_dominant_ratio:
            dropped_quasi_const.append(col)
            continue

        kept_cols.append(col)

    audit = {
        "dropped_high_nan": dropped_nan,
        "dropped_constant": dropped_const,
        "dropped_quasi_constant": dropped_quasi_const,
    }
    return kept_cols, audit


# 2. KHOẢNG CÁCH THÔNG TIN (MLAM CH. 3) & PHÂN CỤM TỐI ƯU ONC 

def get_optimal_num_bins(n_obs: int, corr: Optional[float] = None) -> int:
    """Tính số lượng bin tối ưu cho ước lượng Entropy / Mutual Information rời rạc

    theo công thức Hacine-Gharbi et al. (MLAM Chương 3, Snippet 3.1).
    """
    if corr is None:
        # Trường hợp biên 1 chiều
        z = (8.0 + 324.0 * n_obs + 12.0 * np.sqrt(36.0 * n_obs + 729.0 * (n_obs ** 2))) ** (
            1.0 / 3.0
        )
        bins = round(z / 6.0 + 2.0 / (3.0 * z) + 1.0 / 3.0)
    else:
        # Trường hợp 2 chiều phụ thuộc hệ số tương quan corr
        c2 = min(float(corr) ** 2, 1.0 - 1e-6)
        bins = round(
            (2.0 ** (-0.5)) * np.sqrt(1.0 + np.sqrt(1.0 + 24.0 * n_obs / (1.0 - c2)))
        )
    return int(max(bins, 2))


def compute_normalized_vi_matrix(X_train: pd.DataFrame) -> pd.DataFrame:
    """Tính ma trận khoảng cách Variation of Information chuẩn hóa (NVI ∈ [0, 1])

    giữa mọi cặp đặc trưng trên X_train (MLAM Chương 3, Section 3.6–3.7):
        NVI(X, Y) = 1 - I(X, Y) / H(X, Y)
    Sử dụng rời rạc hóa theo phân vị (quantile binning) với số bin tối ưu.
    """
    cols = list(X_train.columns)
    n_samples, n_feats = X_train.shape
    n_bins = get_optimal_num_bins(n_samples)

    # Rời rạc hóa từng cột thành các nhãn nguyên [0, n_bins - 1]
    binned = np.zeros((n_samples, n_feats), dtype=np.int32)
    h_single = np.zeros(n_feats, dtype=np.float64)

    for j in range(n_feats):
        col_vals = X_train.iloc[:, j].to_numpy(dtype=np.float64)
        # Xếp hạng theo phần trăm để tránh bin rỗng khi dữ liệu lệch
        ranks = pd.Series(col_vals).rank(method="average", pct=True).to_numpy()
        codes = np.minimum((ranks * n_bins).astype(np.int32), n_bins - 1)
        binned[:, j] = codes

        counts = np.bincount(codes, minlength=n_bins).astype(np.float64)
        probs = counts[counts > 0] / n_samples
        h_single[j] = float(-np.sum(probs * np.log(probs)))

    nvi_mat = np.zeros((n_feats, n_feats), dtype=np.float64)

    for i in range(n_feats):
        ci = binned[:, i]
        hi = h_single[i]
        for j in range(i + 1, n_feats):
            cj = binned[:, j]
            hj = h_single[j]

            joint_codes = ci * n_bins + cj
            j_counts = np.bincount(joint_codes, minlength=n_bins * n_bins).astype(np.float64)
            j_probs = j_counts[j_counts > 0] / n_samples
            h_xy = float(-np.sum(j_probs * np.log(j_probs)))

            if h_xy <= EPS:
                nvi = 0.0
            else:
                mi = max(hi + hj - h_xy, 0.0)
                nvi = float(np.clip(1.0 - mi / h_xy, 0.0, 1.0))

            nvi_mat[i, j] = nvi
            nvi_mat[j, i] = nvi

    return pd.DataFrame(nvi_mat, index=cols, columns=cols)


def compute_feature_distance_matrix(
    X_train: pd.DataFrame,
    metric: str = "hybrid",
) -> pd.DataFrame:
    """Tính ma trận khoảng cách chuẩn metric giữa các đặc trưng trên X_train (MLAM Ch. 3):

    - 'correlation': d_ρ = sqrt(0.5 * (1 - ρ))
    - 'variation_of_information': NVI ∈ [0, 1]
    - 'hybrid': Trung bình cộng của khoảng cách tương quan và khoảng cách thông tin NVI
    """
    metric_lower = metric.lower()
    cols = list(X_train.columns)

    corr = X_train.corr(method="spearman").fillna(0.0).clip(-1.0, 1.0)
    corr_values = corr.to_numpy(dtype=np.float64, copy=True)
    np.fill_diagonal(corr_values, 1.0)
    d_corr = np.sqrt(np.maximum(0.5 * (1.0 - corr_values), 0.0))
    np.fill_diagonal(d_corr, 0.0)
    df_d_corr = pd.DataFrame(d_corr, index=cols, columns=cols)

    if metric_lower == "correlation":
        return df_d_corr
    elif metric_lower == "variation_of_information":
        return compute_normalized_vi_matrix(X_train)
    elif metric_lower == "hybrid":
        df_nvi = compute_normalized_vi_matrix(X_train)
        return 0.5 * df_d_corr + 0.5 * df_nvi
    else:
        raise ValueError(
            f"metric='{metric}' không hợp lệ. Chọn 'correlation', 'variation_of_information', hoặc 'hybrid'."
        )


def _cluster_kmeans_base(
    dist_df: pd.DataFrame,
    max_num_clusters: Optional[int] = None,
    n_init: int = 10,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[int, List[str]], pd.Series]:
    """Thuật toán phân cụm cơ sở ONC Base Clustering (MLAM Chương 4, Snippet 4.1).

    Đánh giá chất lượng phân cụm bằng t-statistic của Silhouette scores:
        q = mean(S) / std(S)
    """
    n_items = dist_df.shape[0]
    if n_items <= 2:
        clstrs = {0: list(dist_df.index)}
        silh = pd.Series(1.0, index=dist_df.index)
        return dist_df, clstrs, silh

    if max_num_clusters is None:
        max_k = max(2, n_items // 2)
    else:
        max_k = min(int(max_num_clusters), n_items - 1)
    max_k = max(max_k, 2)

    X_obs = dist_df.to_numpy(dtype=np.float64)
    best_silh: Optional[np.ndarray] = None
    best_kmeans: Optional[KMeans] = None
    best_q = -np.inf

    for init_i in range(n_init):
        for k in range(2, max_k + 1):
            km = KMeans(
                n_clusters=k,
                n_init=1,
                random_state=random_state + init_i * 1000 + k,
            )
            with threadpool_limits(limits=1, user_api="openmp"):
                labels = km.fit_predict(X_obs)
            if len(np.unique(labels)) < 2:
                continue

            silh = silhouette_samples(X_obs, labels)
            silh_std = float(np.std(silh))
            if silh_std <= EPS:
                q_stat = float(np.mean(silh)) * 1e6
            else:
                q_stat = float(np.mean(silh)) / silh_std

            if q_stat > best_q:
                best_q = q_stat
                best_silh = silh
                best_kmeans = km

    if best_kmeans is None or best_silh is None:
        clstrs = {0: list(dist_df.index)}
        silh_series = pd.Series(0.0, index=dist_df.index)
        return dist_df, clstrs, silh_series

    ordered_idx = np.argsort(best_kmeans.labels_)
    dist_sorted = dist_df.iloc[ordered_idx, ordered_idx]
    clstrs = {
        int(c): list(dist_df.index[np.where(best_kmeans.labels_ == c)[0]])
        for c in np.unique(best_kmeans.labels_)
    }
    silh_series = pd.Series(best_silh, index=dist_df.index)
    return dist_sorted, clstrs, silh_series


def _make_new_outputs(
    dist_df: pd.DataFrame,
    clstrs: Dict[int, List[str]],
    clstrs2: Dict[int, List[str]],
) -> Tuple[pd.DataFrame, Dict[int, List[str]], pd.Series]:
    """Hợp nhất các cụm tốt và các cụm được phân cụm lại (MLAM Snippet 4.2)."""
    clstrs_new: Dict[int, List[str]] = {}
    for k in clstrs:
        clstrs_new[len(clstrs_new)] = list(clstrs[k])
    for k in clstrs2:
        clstrs_new[len(clstrs_new)] = list(clstrs2[k])

    new_idx = [feat for k in clstrs_new for feat in clstrs_new[k]]
    dist_new = dist_df.loc[new_idx, new_idx]

    labels = np.zeros(len(new_idx), dtype=np.int32)
    pos = 0
    for k, feats in clstrs_new.items():
        labels[pos : pos + len(feats)] = k
        pos += len(feats)

    if len(np.unique(labels)) >= 2:
        silh_vals = silhouette_samples(dist_new.to_numpy(dtype=np.float64), labels)
    else:
        silh_vals = np.ones(len(new_idx), dtype=np.float64)

    silh_new = pd.Series(silh_vals, index=new_idx)
    return dist_new, clstrs_new, silh_new


def cluster_features_onc(
    dist_df: pd.DataFrame,
    max_num_clusters: Optional[int] = 45,
    n_init: int = 10,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[int, List[str]], pd.Series]:
    """Thuật toán phân cụm đệ quy Optimal Number of Clusters (ONC).

    Tự động phát hiện các cụm có chất lượng t-stat Silhouette thấp hơn trung bình
    và tái phân cụm cục bộ nếu việc chia tách làm tăng chất lượng tổng thể.
    """
    if max_num_clusters is None:
        max_num_clusters = max(2, dist_df.shape[0] // 2)

    dist1, clstrs, silh = _cluster_kmeans_base(
        dist_df=dist_df,
        max_num_clusters=max_num_clusters,
        n_init=n_init,
        random_state=random_state,
    )

    cluster_tstats: Dict[int, float] = {}
    for c_id, feats in clstrs.items():
        s_sub = silh.loc[feats]
        s_std = float(s_sub.std(ddof=0))
        cluster_tstats[c_id] = float(s_sub.mean()) / s_std if s_std > EPS else 0.0

    tstat_mean = float(np.mean(list(cluster_tstats.values())))
    redo_clusters = [c_id for c_id, t_val in cluster_tstats.items() if t_val < tstat_mean]

    if len(redo_clusters) <= 1:
        return dist1, clstrs, silh

    keys_redo = [feat for c_id in redo_clusters for feat in clstrs[c_id]]
    if len(keys_redo) <= 2:
        return dist1, clstrs, silh

    mean_tstat_top = float(np.mean([cluster_tstats[c_id] for c_id in redo_clusters]))

    _, clstrs2, _ = cluster_features_onc(
        dist_df=dist_df.loc[keys_redo, keys_redo],
        max_num_clusters=min(max_num_clusters, len(keys_redo) - 1),
        n_init=n_init,
        random_state=random_state + 77,
    )

    kept_clstrs = {c_id: clstrs[c_id] for c_id in clstrs if c_id not in redo_clusters}
    dist_new, clstrs_new, silh_new = _make_new_outputs(dist_df, kept_clstrs, clstrs2)

    new_tstats = []
    for feats in clstrs_new.values():
        s_sub = silh_new.loc[feats]
        s_std = float(s_sub.std(ddof=0))
        new_tstats.append(float(s_sub.mean()) / s_std if s_std > EPS else 0.0)

    if float(np.mean(new_tstats)) <= mean_tstat_top:
        return dist1, clstrs, silh
    return dist_new, clstrs_new, silh_new


# 3. CLUSTERED MDI, CLUSTERED MDA & SFI TRÊN PURGED K-FOLD CV 

def _build_base_rf(
    n_estimators: int = 200,
    max_features: Any = 1,
    min_weight_fraction_leaf: float = 0.05,
    max_samples: Optional[float] = None,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Khởi tạo Random Forest theo đúng khuyến nghị."""
    ms_param: Optional[float] = None
    if max_samples is not None:
        ms_param = float(np.clip(max_samples, 0.05, 0.99))

    return RandomForestClassifier(
        n_estimators=n_estimators,
        criterion="entropy",
        bootstrap=True,
        class_weight="balanced_subsample",
        max_features=max_features,
        min_weight_fraction_leaf=min_weight_fraction_leaf,
        max_samples=ms_param,
        n_jobs=-1,
        random_state=random_state,
    )


def compute_clustered_importance_purged_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weight: pd.Series,
    t1_train: pd.Series,
    clusters: Dict[int, List[str]],
    n_splits: int = 5,
    pct_embargo: float = 0.02,
    min_embargo_bars: int = 20,
    rf_n_estimators: int = 200,
    sfi_n_estimators: int = 60,
    min_weight_fraction_leaf: float = 0.05,
    max_samples_avg_u: Optional[float] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Tính đồng thời Clustered MDI, Clustered MDA và Single Feature Importance (SFI)

    trên Purged K-Fold CV.

    Trả về:
    -------
    - feat_summary_df : Bảng điểm cho từng đặc trưng (MDI, Cluster_MDI, Cluster_MDA, SFI, Combined_Score).
    - cluster_summary_df : Bảng điểm cho từng cụm (Cluster_MDI, Cluster_MDA, Mean_SFI, Combined_Cluster_Score).
    """
    cv = PurgedKFold(
        n_splits=n_splits,
        t1=t1_train,
        pct_embargo=pct_embargo,
        min_embargo_bars=min_embargo_bars,
    )

    feat_cols = list(X_train.columns)
    n_feats = len(feat_cols)
    cluster_ids = sorted(clusters.keys())
    classes_ = np.sort(y_train.unique())
    rng = np.random.default_rng(random_state)

    mdi_folds: List[np.ndarray] = []
    mda_cluster_folds: Dict[int, List[float]] = {c_id: [] for c_id in cluster_ids}

    # 1. CLUSTERED MDI & CLUSTERED MDA TRÊN PURGED K-FOLD
    for fold_idx, (trn_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        if len(trn_idx) < 20 or len(val_idx) < 5:
            continue

        X_tr = X_train.iloc[trn_idx]
        y_tr = y_train.iloc[trn_idx]
        w_tr = sample_weight.iloc[trn_idx]

        X_va = X_train.iloc[val_idx]
        y_va = y_train.iloc[val_idx]
        w_va = sample_weight.iloc[val_idx]

        clf = _build_base_rf(
            n_estimators=rf_n_estimators,
            max_features=1,  # Tránh hiệu ứng che lấp (masking) theo AFML 8.2
            min_weight_fraction_leaf=min_weight_fraction_leaf,
            max_samples=max_samples_avg_u,
            random_state=random_state + fold_idx * 31,
        )
        clf.fit(X_tr, y_tr, sample_weight=w_tr.to_numpy())

        # 1a. Tính MDI trên từng cây (thay 0 bằng NaN cho feature không được cây chọn)
        tree_imps = np.array(
            [est.feature_importances_ for est in clf.estimators_],
            dtype=np.float64,
        )
        tree_imps[tree_imps == 0.0] = np.nan
        valid_tree_counts = np.sum(~np.isnan(tree_imps), axis=0)
        fold_mdi = np.divide(
            np.nansum(tree_imps, axis=0),
            valid_tree_counts,
            out=np.zeros(n_feats, dtype=np.float64),
            where=valid_tree_counts > 0,
        )
        mdi_sum = float(np.sum(fold_mdi))
        if mdi_sum > 0.0:
            fold_mdi /= mdi_sum
        mdi_folds.append(fold_mdi)

        # 1b. Tính Clustered MDA bằng Negative Log-Loss trên tập Validation đã purge
        prob_base = np.clip(_align_proba_columns(clf.predict_proba(X_va), clf.classes_, classes_), 1e-15, 1.0 - 1e-15)
        score_base = -float(
            log_loss(
                y_va.to_numpy(),
                prob_base,
                sample_weight=w_va.to_numpy(),
                labels=classes_,
            )
        )

        X_va_np = X_va.to_numpy(dtype=np.float64)
        col_to_pos = {c: idx for idx, c in enumerate(feat_cols)}

        for c_id in cluster_ids:
            c_feats = clusters[c_id]
            c_positions = [col_to_pos[c] for c in c_feats]
            perm_order = rng.permutation(len(val_idx))

            X_va_perm = X_va_np.copy()
            X_va_perm[:, c_positions] = X_va_np[perm_order][:, c_positions]
            X_va_perm_df = pd.DataFrame(X_va_perm, index=X_va.index, columns=feat_cols)

            prob_perm = np.clip(_align_proba_columns(clf.predict_proba(X_va_perm_df), clf.classes_, classes_), 1e-15, 1.0 - 1e-15)
            score_perm = -float(
                log_loss(
                    y_va.to_numpy(),
                    prob_perm,
                    sample_weight=w_va.to_numpy(),
                    labels=classes_,
                )
            )
            denom = max(abs(score_perm), EPS)
            mda_imp = (score_base - score_perm) / denom
            mda_cluster_folds[c_id].append(mda_imp)

    if not mdi_folds:
        raise RuntimeError("Không có fold PurgedKFold nào đủ mẫu để tính Feature Importance.")

    mdi_mat = np.vstack(mdi_folds)
    feat_mdi_mean = np.mean(mdi_mat, axis=0)
    feat_mdi_std = np.std(mdi_mat, axis=0) / np.sqrt(len(mdi_folds))

    feat_mdi_series = pd.Series(feat_mdi_mean, index=feat_cols, name="mdi_mean")
    feat_mdi_se = pd.Series(feat_mdi_std, index=feat_cols, name="mdi_se")

    # Tổng hợp MDI và MDA theo cụm
    cluster_rows = []
    feat_to_cluster: Dict[str, int] = {}
    for c_id in cluster_ids:
        c_feats = clusters[c_id]
        for f_name in c_feats:
            feat_to_cluster[f_name] = c_id

        c_mdi_vals = mdi_mat[:, [feat_cols.index(f) for f in c_feats]].sum(axis=1)
        c_mdi_mean = float(np.mean(c_mdi_vals))
        c_mdi_se = float(np.std(c_mdi_vals) / np.sqrt(len(c_mdi_vals)))

        c_mda_arr = np.array(mda_cluster_folds[c_id], dtype=np.float64)
        c_mda_mean = float(np.mean(c_mda_arr)) if len(c_mda_arr) > 0 else 0.0
        c_mda_se = (
            float(np.std(c_mda_arr) / np.sqrt(len(c_mda_arr)))
            if len(c_mda_arr) > 0
            else 0.0
        )

        cluster_rows.append(
            {
                "cluster_id": c_id,
                "cluster_size": len(c_feats),
                "cluster_mdi_mean": c_mdi_mean,
                "cluster_mdi_se": c_mdi_se,
                "cluster_mda_mean": c_mda_mean,
                "cluster_mda_se": c_mda_se,
            }
        )

    cluster_summary_df = pd.DataFrame(cluster_rows).set_index("cluster_id")

    # 2. SINGLE FEATURE IMPORTANCE TRÊN PURGED K-FOLD 
    # Đánh giá sức mạnh dự đoán độc lập của từng feature qua mức cải thiện log-loss so với dự đoán prior
    splits_cache = list(cv.split(X_train, y_train))
    sfi_means = np.zeros(n_feats, dtype=np.float64)
    sfi_ses = np.zeros(n_feats, dtype=np.float64)
    sfi_forests: Dict[int, SingleFeatureForest] = {}

    for j, f_name in enumerate(feat_cols):
        fold_sfi_scores: List[float] = []
        x_col_df = X_train[[f_name]]

        for fold_idx, (trn_idx, val_idx) in enumerate(splits_cache):
            if len(trn_idx) < 20 or len(val_idx) < 5:
                continue

            y_tr = y_train.iloc[trn_idx].to_numpy()
            w_tr = sample_weight.iloc[trn_idx].to_numpy()
            y_va = y_train.iloc[val_idx].to_numpy()
            w_va = sample_weight.iloc[val_idx].to_numpy()

            # Baseline prior log-loss có trọng số trên tập validation
            prior_probs = np.array(
                [np.sum(w_tr[y_tr == c]) / max(np.sum(w_tr), EPS) for c in classes_],
                dtype=np.float64,
            )
            prior_probs = np.clip(prior_probs / np.sum(prior_probs), 1e-15, 1.0 - 1e-15)
            prior_mat = np.tile(prior_probs, (len(val_idx), 1))
            loss_prior = float(
                log_loss(y_va, prior_mat, sample_weight=w_va, labels=classes_)
            )

            # Trong một fold, mẫu bootstrap giống nhau với mọi đặc trưng nên chỉ cần tính một lần.
            # Kết quả trùng từng bit với RandomForestClassifier (xem src/fast_sfi.py).
            if fold_idx not in sfi_forests:
                sfi_forests[fold_idx] = SingleFeatureForest(
                    y=y_tr,
                    sample_weight=w_tr,
                    n_estimators=sfi_n_estimators,
                    max_depth=3,
                    min_weight_fraction_leaf=min_weight_fraction_leaf,
                    max_samples=float(np.clip(max_samples_avg_u, 0.05, 0.99))
                    if max_samples_avg_u is not None
                    else None,
                    random_state=random_state + 900 + fold_idx,
                )
            forest = sfi_forests[fold_idx]
            x_col = x_col_df[f_name].to_numpy()
            prob_va = np.clip(_align_proba_columns(forest.predict_proba(x_col[trn_idx], x_col[val_idx]), forest.classes_, classes_), 1e-15, 1.0 - 1e-15)
            loss_sfi = float(
                log_loss(y_va, prob_va, sample_weight=w_va, labels=classes_)
            )

            # Skill score > 0 nghĩa là feature đơn lẻ giảm được log-loss ngoài mẫu so với prior
            sfi_skill = (loss_prior - loss_sfi) / max(loss_prior, EPS)
            fold_sfi_scores.append(sfi_skill)

        if fold_sfi_scores:
            sfi_means[j] = float(np.mean(fold_sfi_scores))
            sfi_ses[j] = float(np.std(fold_sfi_scores) / np.sqrt(len(fold_sfi_scores)))

    # 3. HỢP NHẤT ĐIỂM QUAN TRỌNG CẤP CỤM & CẤP ĐẶC TRƯNG 
    feat_summary_df = pd.DataFrame(
        {
            "cluster_id": [feat_to_cluster[f] for f in feat_cols],
            "mdi_mean": feat_mdi_series.values,
            "mdi_se": feat_mdi_se.values,
            "sfi_mean": sfi_means,
            "sfi_se": sfi_ses,
        },
        index=feat_cols,
    )
    feat_summary_df.index.name = "feature"

    # Gắn điểm cụm vào từng đặc trưng
    feat_summary_df["cluster_mdi_mean"] = feat_summary_df["cluster_id"].map(
        cluster_summary_df["cluster_mdi_mean"]
    )
    feat_summary_df["cluster_mda_mean"] = feat_summary_df["cluster_id"].map(
        cluster_summary_df["cluster_mda_mean"]
    )

    # Cập nhật trung bình SFI theo cụm
    cluster_summary_df["cluster_sfi_mean"] = (
        feat_summary_df.groupby("cluster_id")["sfi_mean"].mean()
    )

    # Chuẩn hóa thứ bậc (percentile rank ∈ [0, 1]) để tổng hợp công bằng MDI, MDA và SFI
    c_mdi_rank = cluster_summary_df["cluster_mdi_mean"].rank(pct=True)
    c_mda_rank = cluster_summary_df["cluster_mda_mean"].rank(pct=True)
    c_sfi_rank = cluster_summary_df["cluster_sfi_mean"].rank(pct=True)

    # Ưu tiên OOS MDA (45%) + Clustered MDI (35%) + SFI (20%)
    cluster_summary_df["cluster_combined_score"] = (
        0.45 * c_mda_rank + 0.35 * c_mdi_rank + 0.20 * c_sfi_rank
    )

    f_mdi_rank = feat_summary_df["mdi_mean"].rank(pct=True)
    f_sfi_rank = feat_summary_df["sfi_mean"].rank(pct=True)
    c_score_mapped = feat_summary_df["cluster_id"].map(
        cluster_summary_df["cluster_combined_score"]
    )

    feat_summary_df["combined_score"] = (
        0.55 * c_score_mapped + 0.25 * f_mdi_rank + 0.20 * f_sfi_rank
    )

    cluster_summary_df = cluster_summary_df.sort_values(
        by="cluster_combined_score", ascending=False
    )
    feat_summary_df = feat_summary_df.sort_values(
        by="combined_score", ascending=False
    )

    return feat_summary_df, cluster_summary_df


# 4. TRÍCH CHỌN 20-60 ĐẶC TRƯNG ĐẠI DIỆN TỪ CÁC CỤM & KIỂM ĐỊNH CHẤT LƯỢNG

def select_representative_features(
    feat_summary_df: pd.DataFrame,
    cluster_summary_df: pd.DataFrame,
    min_features: int = 20,
    max_features: int = 60,
    target_features: int = 40,
    max_per_cluster: int = 2,
) -> List[str]:
    """Chọn lọc từ 20 đến 60 đặc trưng ít đa cộng tuyến nhất bằng cách duyệt qua các cụm

    theo thứ tự điểm quan trọng giảm dần và lấy các đặc trưng đại diện xuất sắc nhất.
    """
    if not (20 <= min_features <= target_features <= max_features <= 60):
        raise ValueError(
            "Tham số số lượng feature phải thỏa mãn: 20 <= min_features <= target_features <= max_features <= 60."
        )

    ordered_clusters = list(cluster_summary_df.index)
    selected: List[str] = []

    # Vòng 1: Lấy tối đa max_per_cluster đại diện từ các cụm có điểm cao nhất
    for round_idx in range(max_per_cluster):
        for c_id in ordered_clusters:
            if len(selected) >= target_features:
                break
            c_feats_df = feat_summary_df[feat_summary_df["cluster_id"] == c_id].sort_values(
                by="combined_score", ascending=False
            )
            if round_idx < len(c_feats_df):
                cand = str(c_feats_df.index[round_idx])
                if cand not in selected:
                    selected.append(cand)
        if len(selected) >= target_features:
            break

    # Vòng 2 (dự phòng): Nếu số cụm ít hơn target_features, lấy bổ sung theo combined_score
    if len(selected) < target_features:
        for cand in feat_summary_df.index:
            cand_str = str(cand)
            if cand_str not in selected:
                selected.append(cand_str)
            if len(selected) >= target_features:
                break

    # Đảm bảo nằm trong biên [min_features, max_features]
    selected = selected[:max_features]
    if len(selected) < min_features:
        raise ValueError(
            f"Chỉ chọn được {len(selected)} features, thấp hơn ngưỡng tối thiểu {min_features}!"
        )

    return selected


def _select_features_on_train(
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    s_cfg: Dict[str, Any],
    c_cfg: Dict[str, Any],
    max_samples_avg_u: Optional[float] = None,
) -> Dict[str, Any]:
    """Chạy lọc sơ bộ + ONC + Clustered MDI/MDA/SFI + chọn đại diện chỉ trên train_df."""
    X_train_raw = train_df[list(feature_cols)].copy()
    y_train = train_df["bin"].astype(int)
    w_train = (
        train_df["sample_weight"].astype(float)
        if "sample_weight" in train_df.columns
        else pd.Series(1.0, index=train_df.index)
    )
    t1_train = train_df["t1"]

    # Bước 7.1: Bỏ feature hằng số hoặc nhiều NaN (chỉ trên X_train)
    kept_cols, filter_audit = pre_filter_features(
        X_train=X_train_raw,
        max_nan_ratio=float(s_cfg.get("max_nan_ratio", 0.02)),
        min_std=float(s_cfg.get("min_std", 1e-8)),
        max_dominant_ratio=float(s_cfg.get("max_dominant_ratio", 0.995)),
    )
    X_train_clean = X_train_raw[kept_cols].ffill().bfill()

    # Bước 7.2: Khoảng cách thông tin / tương quan & Phân cụm ONC (MLAM Ch. 3-4)
    dist_metric = str(s_cfg.get("distance_metric", "hybrid"))
    dist_df = compute_feature_distance_matrix(X_train_clean, metric=dist_metric)
    _, clusters, silh_series = cluster_features_onc(
        dist_df=dist_df,
        max_num_clusters=int(s_cfg.get("max_num_clusters", 45)),
        n_init=int(s_cfg.get("onc_n_init", 10)),
        random_state=int(s_cfg.get("random_state", 42)),
    )

    # Bước 7.3: Chạy Clustered MDI / MDA / SFI trên Purged K-Fold CV
    feat_summary_df, cluster_summary_df = compute_clustered_importance_purged_cv(
        X_train=X_train_clean,
        y_train=y_train,
        sample_weight=w_train,
        t1_train=t1_train,
        clusters=clusters,
        n_splits=int(c_cfg.get("n_splits", 5)),
        pct_embargo=float(c_cfg.get("pct_embargo", 0.02)),
        min_embargo_bars=int(c_cfg.get("min_embargo_bars", 20)),
        rf_n_estimators=int(s_cfg.get("rf_n_estimators", 200)),
        sfi_n_estimators=int(s_cfg.get("sfi_n_estimators", 60)),
        min_weight_fraction_leaf=float(s_cfg.get("min_weight_fraction_leaf", 0.05)),
        max_samples_avg_u=max_samples_avg_u,
        random_state=int(s_cfg.get("random_state", 42)),
    )

    # Bước 7.4: Trích chọn 20-60 đặc trưng
    selected_features = select_representative_features(
        feat_summary_df=feat_summary_df,
        cluster_summary_df=cluster_summary_df,
        min_features=int(s_cfg.get("min_features", 20)),
        max_features=int(s_cfg.get("max_features", 60)),
        target_features=int(s_cfg.get("target_features", 40)),
        max_per_cluster=int(s_cfg.get("max_per_cluster", 2)),
    )

    return {
        "selected_features": selected_features,
        "kept_cols": kept_cols,
        "filter_audit": filter_audit,
        "clusters": clusters,
        "silh_series": silh_series,
        "feat_summary_df": feat_summary_df,
        "cluster_summary_df": cluster_summary_df,
        "X_train_clean": X_train_clean,
        "dist_metric": dist_metric,
    }


def run_feature_selection_pipeline(
    event_dataset_df: pd.DataFrame,
    feature_cols: Sequence[str],
    sel_cfg: Optional[Dict[str, Any]] = None,
    cv_cfg: Optional[Dict[str, Any]] = None,
    max_samples_avg_u: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], Dict[str, Any]]:
    """Pipeline hoàn chỉnh Bước 7 (Zero-Leakage):

      1. Tách tập Train (<= train_end_date, purge t1 tràn sang test) và khóa tập Test OOS.
      2. Lọc đặc trưng hằng số / nhiều NaN trên X_train.
      3. Tính ma trận khoảng cách thông tin / tương quan và phân cụm ONC trên X_train.
      4. Chạy Clustered MDI, Clustered MDA và SFI trên Purged K-Fold CV.
      5. Giữ lại 20-60 đặc trưng đại diện và áp dụng cùng bộ cột đó lên Train & Test.
    """
    s_cfg = sel_cfg or {}
    c_cfg = cv_cfg or {}

    train_end_date = str(s_cfg.get("train_end_date", "2022-12-31"))
    train_df, test_df = split_train_test_purged(
        event_dataset_df=event_dataset_df,
        train_end_date=train_end_date,
    )

    core = _select_features_on_train(
        train_df=train_df,
        feature_cols=feature_cols,
        s_cfg=s_cfg,
        c_cfg=c_cfg,
        max_samples_avg_u=max_samples_avg_u,
    )
    selected_features = core["selected_features"]
    kept_cols = core["kept_cols"]
    filter_audit = core["filter_audit"]
    clusters = core["clusters"]
    silh_series = core["silh_series"]
    feat_summary_df = core["feat_summary_df"]
    cluster_summary_df = core["cluster_summary_df"]
    X_train_clean = core["X_train_clean"]
    dist_metric = core["dist_metric"]

    # Chống selection bias: lặp lại toàn bộ quy trình chọn feature
    # trên phần train của từng fold Purged K-Fold, để OOF của Bước 8/10 không dùng
    # feature được chọn nhờ nhãn của chính fold kiểm thử.
    fold_feature_sets: List[Dict[str, Any]] = []
    if bool(s_cfg.get("nested_fold_selection", True)):
        t1_all = train_df["t1"]
        outer_cv = PurgedKFold(
            n_splits=int(c_cfg.get("n_splits", 5)),
            t1=t1_all,
            pct_embargo=float(c_cfg.get("pct_embargo", 0.02)),
            min_embargo_bars=int(c_cfg.get("min_embargo_bars", 20)),
        )
        for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(train_df[list(feature_cols)])):
            fold_core = _select_features_on_train(
                train_df=train_df.iloc[tr_idx],
                feature_cols=feature_cols,
                s_cfg=s_cfg,
                c_cfg=c_cfg,
                max_samples_avg_u=max_samples_avg_u,
            )
            fold_feature_sets.append(
                {
                    "fold": int(fold_idx),
                    "test_start": str(train_df.index[te_idx[0]]),
                    "test_end": str(train_df.index[te_idx[-1]]),
                    "n_train": int(len(tr_idx)),
                    "selected_features": fold_core["selected_features"],
                }
            )
            print(
                f"    -> Fold {fold_idx}: chọn {len(fold_core['selected_features'])} feature "
                f"trên {len(tr_idx)} mẫu train (không dùng nhãn fold test)"
            )

    # Lưu thêm hợp các feature của từng fold để Bước 8/10 dựng OOF lồng nhau
    union_features = list(selected_features)
    for fs in fold_feature_sets:
        for c in fs["selected_features"]:
            if c not in union_features:
                union_features.append(c)

    meta_cols = [c for c in train_df.columns if c not in feature_cols]
    train_selected_df = train_df[meta_cols + union_features].copy()
    test_selected_df = test_df[meta_cols + union_features].copy()

    # Tính tương quan chéo tuyệt đối trung bình của tập feature đã chọn trên train
    corr_sel = X_train_clean[selected_features].corr().abs().to_numpy()
    off_diag = corr_sel[~np.eye(len(selected_features), dtype=bool)]
    mean_abs_corr_selected = float(np.mean(off_diag)) if len(off_diag) > 0 else 0.0

    report: Dict[str, Any] = {
        "train_end_date": train_end_date,
        "num_train_samples": int(len(train_selected_df)),
        "num_locked_test_samples": int(len(test_selected_df)),
        "initial_features": int(len(feature_cols)),
        "pre_filter_audit": {
            "kept_after_filter": int(len(kept_cols)),
            "dropped_high_nan_count": len(filter_audit["dropped_high_nan"]),
            "dropped_constant_count": len(filter_audit["dropped_constant"]),
            "dropped_quasi_constant_count": len(filter_audit["dropped_quasi_constant"]),
        },
        "clustering": {
            "distance_metric": dist_metric,
            "num_clusters": int(len(clusters)),
            "mean_silhouette": round(float(silh_series.mean()), 4),
            "clusters_map": {str(k): v for k, v in clusters.items()},
        },
        "selected_features_count": int(len(selected_features)),
        "selected_features": selected_features,
        "fold_feature_sets": fold_feature_sets,
        "union_features_saved": union_features,
        "mean_abs_corr_selected_train": round(mean_abs_corr_selected, 4),
        "top_15_features_ranking": feat_summary_df.loc[selected_features]
        .head(15)
        .round(6)
        .reset_index()
        .to_dict(orient="records"),
        "top_10_clusters_ranking": cluster_summary_df.head(10)
        .round(6)
        .reset_index()
        .to_dict(orient="records"),
    }

    return train_selected_df, test_selected_df, selected_features, report


def validate_feature_selection(
    train_selected_df: pd.DataFrame,
    test_selected_df: pd.DataFrame,
    selected_features: List[str],
    min_features: int = 20,
    max_features: int = 60,
) -> bool:
    """Bộ kiểm định chất lượng đầu ra Bước 7 (Data & Anti-Leakage Sanity Checks)."""
    # 1. Số lượng feature nằm trong khoảng [20, 60]
    assert min_features <= len(selected_features) <= max_features, (
        f"LỖI VALIDATION: Số lượng feature ({len(selected_features)}) nằm ngoài khoảng [{min_features}, {max_features}]!"
    )

    # 2. Không trùng tên cột
    assert len(selected_features) == len(set(selected_features)), (
        "LỖI VALIDATION: Tồn tại tên feature trùng lặp trong danh sách chọn lọc!"
    )

    # 3. Không có chồng lấn thời gian [t0, t1] giữa Train và Test OOS (Zero Leakage)
    if not test_selected_df.empty:
        max_train_t1 = pd.to_datetime(train_selected_df["t1"]).max()
        min_test_t0 = test_selected_df.index.min()
        assert max_train_t1 < min_test_t0, (
            f"LỖI LEAKAGE: Tồn tại nhãn train (t1={max_train_t1}) chồng lấn sang tập test (t0={min_test_t0})!"
        )

    # 4. Ma trận đặc trưng sau chọn lọc hoàn toàn sạch NaN và Inf
    arr_tr = train_selected_df[selected_features].to_numpy(dtype=np.float64)
    assert not np.isnan(arr_tr).any() and not np.isinf(arr_tr).any(), (
        "LỖI VALIDATION: Tập train_selected chứa NaN hoặc Inf!"
    )

    if not test_selected_df.empty:
        arr_te = test_selected_df[selected_features].to_numpy(dtype=np.float64)
        assert not np.isnan(arr_te).any() and not np.isinf(arr_te).any(), (
            "LỖI VALIDATION: Tập test_selected chứa NaN hoặc Inf!"
        )

    return True