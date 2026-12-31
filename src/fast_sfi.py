"""Rừng cây một đặc trưng cho SFI, cho kết quả trùng từng bit với RandomForestClassifier nhưng nhanh hơn.

SFI huấn luyện một rừng nhỏ cho từng đặc trưng trên từng fold (hơn 2.800 rừng mỗi lần chọn đặc
trưng). Trong một fold, nhãn, trọng số và random_state giống nhau với mọi đặc trưng, nên mẫu
bootstrap và trọng số từng cây cũng giống nhau. Lớp này tính các phần đó một lần rồi chỉ dựng lại
cây, bằng chính bộ dựng cây của scikit-learn.

Phần dựng cây dùng hàm nội bộ của scikit-learn, có thể đổi theo phiên bản. Vì vậy mỗi fold đều
được đối chiếu với RandomForestClassifier ở đặc trưng đầu tiên; lệch hoặc lỗi thì tự quay về
RandomForestClassifier cho toàn bộ fold đó.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier


class SingleFeatureForest:
    """Dự báo xác suất của RandomForestClassifier(**params) khi X chỉ có một cột.

    Bộ tham số cố định của SFI: criterion="entropy", class_weight="balanced_subsample",
    bootstrap=True. Các tham số khác giữ mặc định của scikit-learn.
    """

    def __init__(self, y: np.ndarray, sample_weight: np.ndarray, n_estimators: int, max_depth: int,
                 min_weight_fraction_leaf: float, max_samples: Optional[float], random_state: int) -> None:
        self.params: Dict[str, Any] = dict(
            n_estimators=n_estimators, criterion="entropy", max_depth=max_depth,
            min_weight_fraction_leaf=min_weight_fraction_leaf, class_weight="balanced_subsample",
            bootstrap=True, max_samples=max_samples, n_jobs=1, random_state=random_state)
        self.y, self.w = y, sample_weight
        self.classes_ = np.unique(y)
        self.use_fast: Optional[bool] = None   # None: chưa đối chiếu
        self._trees: List[Tuple[int, np.ndarray, float]] = []

    def predict_proba(self, x_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
        if self.use_fast:
            return self._fast(x_train, x_test)
        slow = self._sklearn(x_train, x_test)
        if self.use_fast is None:
            try:
                self._prepare()
                self.use_fast = bool(np.array_equal(self._fast(x_train, x_test), slow))
            except Exception:  # hàm nội bộ của scikit-learn đã đổi: dùng cách chuẩn
                self.use_fast = False
            if not self.use_fast:
                print("    [LƯU Ý] SFI nhanh không khớp phiên bản scikit-learn này, dùng cách chuẩn (chậm hơn).")
        return slow

    def _sklearn(self, x_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
        clf = RandomForestClassifier(**self.params)
        clf.fit(x_train.reshape(-1, 1), self.y, sample_weight=self.w)
        return clf.predict_proba(x_test.reshape(-1, 1))

    def _prepare(self) -> None:
        from sklearn.ensemble._forest import _generate_sample_indices, _get_n_samples_bootstrap
        from sklearn.utils.class_weight import compute_sample_weight

        n = len(self.y)
        y = np.unique(self.y, return_inverse=True)[1].astype(np.float64).reshape(-1, 1)
        w = np.asarray(self.w, dtype=np.float64)
        n_boot = _get_n_samples_bootstrap(n, self.params["max_samples"], w)
        rng = np.random.RandomState(self.params["random_state"])
        trees = []
        for _ in range(self.params["n_estimators"]):
            seed = int(rng.randint(np.iinfo(np.int32).max))
            idx = _generate_sample_indices(seed, n, n_boot, w)
            tw = np.bincount(idx, minlength=n) * compute_sample_weight("balanced", y, indices=idx)
            tw = np.ascontiguousarray(tw, dtype=np.float64)
            trees.append((seed, tw, self.params["min_weight_fraction_leaf"] * np.sum(tw)))
        self._y_encoded, self._trees = np.ascontiguousarray(y), trees

    def _fast(self, x_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
        from sklearn.tree._criterion import Entropy
        from sklearn.tree._splitter import BestSplitter
        from sklearn.tree._tree import DepthFirstTreeBuilder, Tree

        n_classes = np.array([len(self.classes_)], dtype=np.intp)
        a, b = (np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 1) for x in (x_train, x_test))
        out = np.zeros((len(b), len(self.classes_)), dtype=np.float64)
        for seed, tw, min_leaf in self._trees:
            tree = Tree(1, n_classes, 1)
            splitter = BestSplitter(Entropy(1, n_classes), 1, 1, min_leaf, np.random.RandomState(seed), None)
            DepthFirstTreeBuilder(splitter, 2, 1, min_leaf, self.params["max_depth"], 0.0).build(
                tree, a, self._y_encoded, tw, None)
            out += tree.predict(b)[:, : len(self.classes_)]
        return out / len(self._trees)
