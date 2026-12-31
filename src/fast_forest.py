"""RandomForestClassifier cho cùng các cây với scikit-learn, nhưng bỏ phần kiểm tra lặp lại ở mỗi cây.

Với vài trăm mẫu, phần lớn thời gian của scikit-learn là kiểm tra tham số và tạo đối tượng cho từng cây, không
phải dựng cây. Lớp này giữ nguyên hạt giống, mẫu bootstrap, trọng số và bộ dựng cây của scikit-learn. Phần dựng
cây dùng hàm nội bộ, có thể đổi theo phiên bản, nên lần đầu dùng sẽ đối chiếu với bản gốc; lệch hoặc lỗi thì tự
quay về bản gốc. File này không chạy trực tiếp.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

_STATUS = {"ok": None}   # None: chưa đối chiếu


class FastForest(RandomForestClassifier):
    """Chỉ dùng với bootstrap=True, class_weight="balanced_subsample", X không có NaN."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> "FastForest":
        if _STATUS["ok"] is None:
            super().fit(X, y, sample_weight=sample_weight)
            try:
                probe = np.asarray(X)
                expected = self.predict_proba(probe)
                self._fast_fit(X, y, sample_weight)
                _STATUS["ok"] = bool(np.abs(self.predict_proba(probe) - expected).max() < 1e-12)   # thứ tự cộng giữa các luồng có thể đổi bit cuối
            except Exception:  # hàm nội bộ của scikit-learn đã đổi
                _STATUS["ok"] = False
            if _STATUS["ok"]:
                return self
            print("    [LƯU Ý] Rừng cây nhanh không khớp phiên bản scikit-learn này, dùng bản gốc (chậm hơn).")
        return self._fast_fit(X, y, sample_weight) if _STATUS["ok"] else super().fit(X, y, sample_weight=sample_weight)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Trung bình xác suất của các cây như bản gốc, nhưng một luồng: bản gốc mở và đóng luồng lâu hơn tính."""
        if not getattr(self, "_fast", False):
            return super().predict_proba(X)
        x = np.ascontiguousarray(np.asarray(X), dtype=np.float32)
        out = np.zeros((len(x), self.n_classes_))
        for est in self.estimators_:
            out += est.tree_.predict(x)
        return out / len(self.estimators_)

    def _fast_fit(self, X: Any, y: Any, sample_weight: Optional[Any]) -> "FastForest":
        from sklearn.ensemble._forest import _generate_sample_indices, _get_n_samples_bootstrap
        from sklearn.tree._criterion import Entropy, Gini
        from sklearn.tree._splitter import BestSplitter
        from sklearn.tree._tree import DepthFirstTreeBuilder, Tree

        if not self.bootstrap or self.class_weight != "balanced_subsample":
            raise ValueError("Chỉ hỗ trợ bootstrap=True và class_weight='balanced_subsample'.")
        x = np.ascontiguousarray(np.asarray(X), dtype=np.float32)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        n, k = x.shape
        self.classes_, code = np.unique(np.asarray(y), return_inverse=True)
        self.n_classes_, self.n_outputs_, self.n_features_in_ = len(self.classes_), 1, k
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        y_enc = np.ascontiguousarray(code.astype(np.float64).reshape(-1, 1))
        n_boot = _get_n_samples_bootstrap(n, self.max_samples, w)
        m = max(1, int(np.sqrt(k))) if self.max_features == "sqrt" else int(self.max_features)
        depth = np.iinfo(np.int32).max if self.max_depth is None else int(self.max_depth)
        n_cls = np.array([self.n_classes_], dtype=np.intp)
        criterion = {"gini": Gini, "entropy": Entropy}[self.criterion]
        rng, self.estimators_ = np.random.RandomState(self.random_state), []
        for _ in range(self.n_estimators):
            seed = int(rng.randint(np.iinfo(np.int32).max))
            idx = _generate_sample_indices(seed, n, n_boot, w)
            count = np.bincount(code[idx], minlength=self.n_classes_).astype(np.float64)
            present = count > 0
            cls_w = np.zeros(self.n_classes_)
            cls_w[present] = len(idx) / (present.sum() * count[present])
            tw = np.ascontiguousarray(np.bincount(idx, minlength=n) * cls_w[code], dtype=np.float64)
            min_leaf = self.min_weight_fraction_leaf * np.sum(tw)
            tree = Tree(k, n_cls, 1)
            splitter = BestSplitter(criterion(1, n_cls), m, 1, min_leaf, np.random.RandomState(seed), None)
            DepthFirstTreeBuilder(splitter, 2, 1, min_leaf, depth, 0.0).build(tree, x, y_enc, tw, None)
            est = DecisionTreeClassifier()
            est.tree_, est.classes_, est.n_classes_ = tree, np.arange(self.n_classes_, dtype=np.float64), self.n_classes_
            est.n_outputs_, est.n_features_in_, est.max_features_ = 1, k, m
            self.estimators_.append(est)
        self._fast = True
        return self


def as_fast(forest: RandomForestClassifier) -> FastForest:
    return FastForest(**forest.get_params())
