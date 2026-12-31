"""Chọn đặc trưng cho Bước 35 và 36: cùng các khâu và công thức điểm với src/selection.py, nhưng nhanh hơn.

Khác src/selection.py ở các điểm kỹ thuật, không đổi phương pháp:
  - ma trận khoảng cách và các cụm ONC chỉ phụ thuộc đặc trưng, nên tính một lần cho mọi bộ nhãn của cùng train;
  - cây một đặc trưng của SFI được dựng bằng numba, cùng mẫu bootstrap và trọng số với scikit-learn;
  - log-loss và silhouette tính trực tiếp, bỏ các khâu kiểm tra đầu vào lặp lại của scikit-learn.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.metrics import pairwise_distances

import src.selection as sel
from src.fast_backtest import njit
from src.fast_forest import as_fast
from src.fast_sfi import SingleFeatureForest


@njit(cache=False)
def _entropy(a, b):
    s = a + b
    out = 0.0
    if s > 0.0:
        for x in (a, b):
            if x > 0.0:
                out -= x / s * np.log2(x / s)
    return out


@njit(cache=False)
def _forest(x, order, y, weights, min_leaf, max_depth, x_test, order_test):
    """Tổng xác suất lớp 1 của các cây độ sâu max_depth trên một đặc trưng, dữ liệu đã sắp xếp theo x."""
    n, nt = len(order), len(order_test)
    xs, ys = np.empty(n), np.empty(n)
    out = np.zeros(nt)
    cw0, cw1 = np.empty(n + 1), np.empty(n + 1)
    stack = np.empty((64, 5))
    for i in range(n):
        xs[i], ys[i] = x[order[i]], y[order[i]]
    xt = np.empty(nt)
    for i in range(nt):
        xt[i] = x_test[order_test[i]]
    m_x, m_c0, m_c1 = np.empty(n), np.empty(n + 1), np.empty(n + 1)
    for t in range(weights.shape[0]):
        w = weights[t]
        m, a, b = 0, 0.0, 0.0
        m_c0[0], m_c1[0] = 0.0, 0.0
        for i in range(n):                      # bỏ các mẫu không được bốc
            wi = w[order[i]]
            if wi > 0.0:
                if ys[i] > 0.5:
                    b += wi
                else:
                    a += wi
                m_x[m] = xs[i]
                m += 1
                m_c0[m], m_c1[m] = a, b
        leaf_min = min_leaf[t] * (1.0 - 1e-10)   # sai số làm tròn khi trọng số đúng bằng mức tối thiểu
        top = 1
        stack[0, 0], stack[0, 1], stack[0, 2], stack[0, 3], stack[0, 4] = 0, m, 0, -np.inf, np.inf
        while top > 0:
            top -= 1
            lo, hi, depth, xlo, xhi = int(stack[top, 0]), int(stack[top, 1]), stack[top, 2], stack[top, 3], stack[top, 4]
            a, b = m_c0[hi] - m_c0[lo], m_c1[hi] - m_c1[lo]
            best, best_i = -1.0, -1
            if depth < max_depth and hi - lo >= 2 and a + b >= 2 * leaf_min and a > 1e-12 and b > 1e-12:
                parent = (a + b) * _entropy(a, b)
                for i in range(lo + 1, hi):
                    if m_x[i] <= m_x[i - 1] + 1e-7:
                        continue
                    la, lb = m_c0[i] - m_c0[lo], m_c1[i] - m_c1[lo]
                    if la + lb < leaf_min or a + b - la - lb < leaf_min:
                        continue
                    gain = parent - (la + lb) * _entropy(la, lb) - (a + b - la - lb) * _entropy(a - la, b - lb)
                    if gain > best:
                        best, best_i = gain, i
            if best_i < 0:
                p = b / (a + b) if a + b > 0 else 0.0
                i, j = np.searchsorted(xt, xlo, side="right"), np.searchsorted(xt, xhi, side="right")
                out[i:j] += p
                continue
            cut = 0.5 * (m_x[best_i - 1] + m_x[best_i])
            stack[top, 0], stack[top, 1], stack[top, 2], stack[top, 3], stack[top, 4] = lo, best_i, depth + 1, xlo, cut
            top += 1
            stack[top, 0], stack[top, 1], stack[top, 2], stack[top, 3], stack[top, 4] = best_i, hi, depth + 1, cut, xhi
            top += 1
    res = np.empty(nt)
    for i in range(nt):
        res[order_test[i]] = out[i] / weights.shape[0]
    return res


class NumbaFeatureForest(SingleFeatureForest):
    """Thay phần dựng cây của SingleFeatureForest. Chỉ dùng cho bài toán hai lớp."""

    def predict_proba(self, x_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
        if len(self.classes_) != 2:
            return super().predict_proba(x_train, x_test)
        if not self._trees:
            self._prepare()
            self._w = np.stack([tw for _, tw, _ in self._trees])
            self._min = np.array([m for _, _, m in self._trees])
        a, b = (np.asarray(x, dtype=np.float32).astype(np.float64) for x in (x_train, x_test))
        p = _forest(a, np.argsort(a, kind="stable"), self._y_encoded[:, 0], self._w, self._min,
                    self.params["max_depth"], b, np.argsort(b, kind="stable"))
        return np.column_stack([1.0 - p, p])


@njit(cache=False)
def _nvi(binned, h, n_bins):
    n, k = binned.shape
    out = np.zeros((k, k))
    joint = np.empty(n_bins * n_bins)
    for i in range(k):
        for j in range(i + 1, k):
            joint[:] = 0.0
            for r in range(n):
                joint[binned[r, i] * n_bins + binned[r, j]] += 1.0
            hxy = 0.0
            for v in joint:
                if v > 0.0:
                    hxy -= v / n * np.log(v / n)
            d = 0.0 if hxy <= 1e-12 else min(max(1.0 - max(h[i] + h[j] - hxy, 0.0) / hxy, 0.0), 1.0)
            out[i, j] = out[j, i] = d
    return out


def nvi_matrix(x: pd.DataFrame) -> pd.DataFrame:
    """Như compute_normalized_vi_matrix của src/selection.py."""
    n, k = x.shape
    n_bins = sel.get_optimal_num_bins(n)
    ranks = x.rank(method="average", pct=True).to_numpy()
    binned = np.minimum((ranks * n_bins).astype(np.int64), n_bins - 1)
    h = np.zeros(k)
    for j in range(k):
        p = np.bincount(binned[:, j], minlength=n_bins) / n
        h[j] = -np.sum(p[p > 0] * np.log(p[p > 0]))
    return pd.DataFrame(_nvi(np.asfortranarray(binned), h, n_bins), index=x.columns, columns=x.columns)


def _binary_log_loss(y_true, y_prob, sample_weight=None, labels=None) -> float:
    """Như sklearn log_loss, nhưng bỏ các khâu kiểm tra đầu vào (được gọi hơn 5.000 lần mỗi lượt chọn)."""
    y = np.asarray(y_true) == labels[-1]
    p = np.asarray(y_prob)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.average(np.log(np.where(y, p[:, -1], p[:, 0])), weights=sample_weight))


class _CachedSilhouette:
    """Như sklearn silhouette_samples, nhưng chỉ tính ma trận khoảng cách một lần cho mỗi bộ đặc trưng."""

    def __init__(self) -> None:
        self.key, self.dist = None, None

    def __call__(self, x, labels) -> np.ndarray:
        x, labels = np.asarray(x, dtype=np.float64), np.asarray(labels)
        key = (x.shape, x[0].tobytes(), x[-1].tobytes())
        if key != self.key:
            self.key, self.dist = key, pairwise_distances(x)
        uniq, code = np.unique(labels, return_inverse=True)
        onehot = np.eye(len(uniq))[code]
        size = onehot.sum(axis=0)
        total = self.dist @ onehot
        rows = np.arange(len(code))
        own = size[code]
        a = total[rows, code] / np.maximum(own - 1, 1)
        mean = total / size
        mean[rows, code] = np.inf
        b = mean.min(axis=1)
        return np.where(own > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-300), 0.0)


def cluster_features(x: pd.DataFrame, s_cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[int, List[str]]]:
    """Lọc sơ bộ rồi phân cụm ONC, không dùng nhãn."""
    kept, _ = sel.pre_filter_features(X_train=x, max_nan_ratio=float(s_cfg["max_nan_ratio"]), min_std=float(s_cfg["min_std"]),
                                      max_dominant_ratio=float(s_cfg["max_dominant_ratio"]))
    x = x[kept]
    dist = 0.5 * sel.compute_feature_distance_matrix(x, metric="correlation") + 0.5 * nvi_matrix(x)
    original = sel.silhouette_samples, sel.threadpool_limits
    sel.silhouette_samples = _CachedSilhouette()
    if os.environ.get("OMP_NUM_THREADS") == "1":   # tiến trình con đã chỉ dùng một luồng, khỏi đặt lại 440 lần
        sel.threadpool_limits = lambda **kw: nullcontext()
    try:
        _, clusters, _ = sel.cluster_features_onc(dist_df=dist, max_num_clusters=int(s_cfg["max_num_clusters"]),
                                                  n_init=int(s_cfg["onc_n_init"]), random_state=int(s_cfg["random_state"]))
    finally:
        sel.silhouette_samples, sel.threadpool_limits = original
    return x, clusters


def select_features(x: pd.DataFrame, clusters: Dict[int, List[str]], y: pd.Series, w: pd.Series, t1: pd.Series,
                    avg_u: float, s_cfg: Dict[str, Any], c_cfg: Dict[str, Any]) -> List[str]:
    """Clustered MDI, MDA và SFI trên Purged K-Fold của train, rồi lấy đại diện như Bước 7."""
    if y.nunique() != 2:
        raise ValueError("Chỉ hỗ trợ nhãn hai lớp.")
    original = sel.SingleFeatureForest, sel.log_loss, sel._build_base_rf
    sel.SingleFeatureForest, sel.log_loss = NumbaFeatureForest, _binary_log_loss
    sel._build_base_rf = lambda **kw: as_fast(original[2](**kw))
    try:
        feats, clus = sel.compute_clustered_importance_purged_cv(
            X_train=x, y_train=y, sample_weight=w, t1_train=t1, clusters=clusters, n_splits=int(c_cfg["n_splits"]),
            pct_embargo=float(c_cfg["pct_embargo"]), min_embargo_bars=int(c_cfg["min_embargo_bars"]),
            rf_n_estimators=int(s_cfg["rf_n_estimators"]), sfi_n_estimators=int(s_cfg["sfi_n_estimators"]),
            min_weight_fraction_leaf=float(s_cfg["min_weight_fraction_leaf"]), max_samples_avg_u=avg_u,
            random_state=int(s_cfg["random_state"]))
    finally:
        sel.SingleFeatureForest, sel.log_loss, sel._build_base_rf = original
    return sel.select_representative_features(
        feat_summary_df=feats, cluster_summary_df=clus, min_features=int(s_cfg["min_features"]),
        max_features=int(s_cfg["max_features"]), target_features=int(s_cfg["target_features"]),
        max_per_cluster=int(s_cfg["max_per_cluster"]))
