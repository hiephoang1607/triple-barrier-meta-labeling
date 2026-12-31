"""Huấn luyện một lần chia CPCV với nhãn riêng cho từng chiều lệnh (Bước 35 và 36).

Trong mỗi lần chia, chỉ dùng train để:
  1. chọn đặc trưng riêng cho nhãn mua và nhãn bán;
  2. học hai mô hình primary: P(lệnh mua có lãi) và P(lệnh bán có lãi), cùng siêu tham số cố định của Project 14;
  3. đổi xác suất về tỷ lệ thật (mô hình học với hai lớp cân bằng) và tính kỳ vọng sau phí của từng chiều;
  4. chọn chiều: "both" lấy chiều có kỳ vọng cao hơn, "long" luôn mua;
  5. học meta trên dự báo OOF của primary, rồi chọn ngưỡng bằng cách cũ (walk-forward).
Dự báo OOF của meta được lưu lại để Bước 37 thử cách đặt ngưỡng khác mà không phải huấn luyện lại.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import models as tbl_models
from src.fast_forest import as_fast
from src.improve_selection import cluster_features, select_features
from src.models import (
    MetaLabelingSystem,
    PrimaryEnsembleClassifier,
    generate_meta_oof_predictions,
    generate_oof_predictions,
    optimize_meta_threshold_walkforward,
)

VERSION = 1   # Tăng khi đổi logic huấn luyện, để không chạy tiếp trên kết quả cũ
LONG, SHORT = 1, -1


@dataclass
class SplitData:
    """Dữ liệu của một nguồn. index là t0, tăng dần và không trùng."""

    x: pd.DataFrame                                    # đặc trưng ứng viên
    labels: Dict[Tuple[str, int], pd.DataFrame]        # (rào, chiều) -> nhãn, xem src/improve_labels.py
    vol: pd.Series                                     # volatility tại t0


@dataclass
class SideModel:
    """Mô hình P(lệnh có lãi) của một chiều, đã đổi về tỷ lệ thật."""

    features: List[str]
    model: PrimaryEnsembleClassifier
    shift: float          # chênh lệch log-odds giữa tỷ lệ thật và tỷ lệ cân bằng lúc học
    avg_win: float        # lãi và lỗ trung bình của lệnh trong train, theo đơn vị volatility
    avg_loss: float
    oof: pd.Series

    def true_prob(self, p: pd.Series) -> pd.Series:
        z = np.log(p / (1.0 - p)) + self.shift
        return 1.0 / (1.0 + np.exp(-z))

    def expected(self, prob: pd.Series) -> pd.Series:
        return prob * self.avg_win - (1.0 - prob) * self.avg_loss

    def predict(self, x: pd.DataFrame) -> pd.Series:
        return self.true_prob(self.model.predict_proba_df(x[self.features])["prob_1"])


def prior_shift(y: np.ndarray, w: np.ndarray) -> float:
    """Mô hình học với trọng số w * n / n_lớp. Trả về log-odds cần cộng để xác suất về tỷ lệ thật của train."""
    n1, n0 = float((y == 1).sum()), float((y == 0).sum())
    learned = (w[y == 1].sum() / n1) / (w[y == 0].sum() / n0)
    return float(np.log(n1 / n0) - np.log(learned))


def fit_side(x: pd.DataFrame, clusters: Dict[int, List[str]], lab: pd.DataFrame, vol: pd.Series, cfg: Dict[str, Any]) -> SideModel:
    s_cfg, c_cfg, pm, cp = cfg["selection"], cfg["cv"], cfg["primary_model"], cfg["cpcv"]
    lab = lab[lab["usable"]]
    x = x.loc[lab.index]
    y, w, t1, avg_u = lab["label"], lab["sample_weight"], lab["t1"], float(lab["avg_uniqueness"].mean())
    features = select_features(x, clusters, y, w, t1, avg_u, s_cfg, c_cfg)
    kwargs = dict(avg_uniqueness=avg_u, model_family=str(pm["model_family"]), rf_params=dict(cp["primary_rf_params"]),
                  xgb_params=dict(cp["primary_xgb_params"]), max_selected_features=int(pm["max_selected_features"]),
                  recall_threshold=float(pm["recall_threshold"]), val_split_ratio=float(pm["xgb"]["val_split_ratio"]),
                  random_state=int(cp["random_state"]))
    # Rừng cây có cùng các cây với scikit-learn, chỉ nhanh hơn (src/fast_forest.py)
    original = tbl_models.build_primary_rf
    tbl_models.build_primary_rf = lambda **kw: as_fast(original(**kw))
    try:
        oof, model = _fit_primary(x[features], y, t1, w, kwargs, cfg)
    finally:
        tbl_models.build_primary_rf = original
    r = lab["net_ret"] / vol.loc[lab.index]
    out = SideModel(features, model, prior_shift(y.to_numpy(), w.to_numpy()), float(r[y == 1].mean()), float(-r[y == 0].mean()), oof)
    out.oof = out.true_prob(oof)
    return out


def _fit_primary(x: pd.DataFrame, y: pd.Series, t1: pd.Series, w: pd.Series, kwargs: Dict[str, Any],
                 cfg: Dict[str, Any]) -> Tuple[pd.Series, PrimaryEnsembleClassifier]:
    oof = generate_oof_predictions(X=x, y=y, t1=t1, sample_weights=w, **kwargs, **inner_cv(cfg))
    model = PrimaryEnsembleClassifier(**kwargs).fit(x, y, t1=t1, sample_weights=w)
    return oof.loc[oof["cv_fold"] >= 0, "prob_1"], model


def inner_cv(cfg: Dict[str, Any]) -> Dict[str, Any]:
    c = cfg["cv"]
    return dict(n_splits=int(c["n_splits"]), pct_embargo=float(c["pct_embargo"]), min_embargo_bars=int(c["min_embargo_bars"]))


def chosen_side(probs: Dict[int, pd.Series], models: Dict[int, SideModel], mode: str) -> pd.Series:
    """Chiều có kỳ vọng sau phí cao hơn, hoặc luôn mua."""
    index = probs[LONG].index if mode == "long" else probs[LONG].index.intersection(probs[SHORT].index)
    if mode == "long":
        return pd.Series(LONG, index=index)
    ev = {s: models[s].expected(probs[s].loc[index]) for s in (LONG, SHORT)}
    return pd.Series(np.where(ev[LONG] >= ev[SHORT], LONG, SHORT), index=index)


def meta_matrix(x: pd.DataFrame, side: pd.Series, probs: Dict[int, pd.Series], models: Dict[int, SideModel], mode: str) -> pd.DataFrame:
    """Đặc trưng của primary, xác suất và kỳ vọng từng chiều, chiều đã chọn."""
    sides = (LONG,) if mode == "long" else (LONG, SHORT)
    out = x.loc[side.index, list(dict.fromkeys(f for s in sides for f in models[s].features))].copy()
    ev = {s: models[s].expected(probs[s].loc[side.index]) for s in sides}
    for s, name in ((LONG, "long"), (SHORT, "short")):
        if s in ev:
            out[f"primary_prob_{name}"], out[f"primary_ev_{name}"] = probs[s].loc[side.index], ev[s]
    if mode == "both":
        out["primary_side"] = side.astype(float)
        out["primary_ev_margin"] = (ev[LONG] - ev[SHORT]).abs()
    return out


def side_lookup(labels: Dict[Tuple[str, int], pd.DataFrame], barrier: str, side: pd.Series) -> pd.DataFrame:
    parts = [labels[(barrier, s)].loc[side.index[side == s]] for s in (LONG, SHORT) if (side == s).any()]
    return pd.concat(parts).loc[side.index]


def fit_meta(x: pd.DataFrame, lab: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[MetaLabelingSystem, pd.DataFrame, float]:
    """Meta, dự báo OOF của meta và ngưỡng chọn theo cách cũ của Project 3."""
    mm, cp = cfg["meta_model"], cfg["cpcv"]
    y, w = lab["label"], lab["meta_weight"] / lab["meta_weight"].mean()
    kwargs = dict(xgb_params=dict(cp["meta_xgb_params"]), max_selected_features=int(mm["max_selected_features"]),
                  val_split_ratio=float(mm["val_split_ratio"]), random_state=int(cp["random_state"]))
    oof = generate_meta_oof_predictions(X_meta=x, y_meta=y, t1=lab["t1"], sample_weights=w, **kwargs, **inner_cv(cfg))
    thr = optimize_meta_threshold_walkforward(
        y_true=y, meta_prob=oof["meta_prob"], cv_fold=oof["cv_fold"], trade_returns=lab["net_ret"],
        metric=str(mm["threshold_metric"]), min_threshold=float(mm["min_threshold"]), max_threshold=float(mm["max_threshold"]),
        n_grid=int(mm["threshold_grid_size"]), min_trades_ratio=float(mm["min_trades_ratio"]), min_train_folds=int(mm["min_train_folds"]))
    model = MetaLabelingSystem(prob_threshold=float(thr["best_threshold"]), **kwargs).fit(x, y, t1=lab["t1"], sample_weights=w)
    return model, oof[["meta_prob", "cv_fold"]], float(thr["best_threshold"])


def _auc(y: pd.Series, p: pd.Series) -> Optional[float]:
    return round(float(roc_auc_score(y, p)), 4) if y.nunique() == 2 else None


def run_split(data: SplitData, tr: np.ndarray, te: np.ndarray, barriers: List[str], modes: List[str],
              cfg: Dict[str, Any], drop: Optional[List[str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Trả về (dự báo test, dự báo OOF của meta trên train, thông tin), mỗi dòng có cột config = rào_kiểu chiều."""
    start = time.perf_counter()
    x_tr, x_te = data.x.iloc[tr], data.x.iloc[te]
    if drop:
        x_tr = x_tr.drop(columns=drop)
    x_sel, clusters = cluster_features(x_tr, cfg["selection"])
    preds, oofs, info = [], [], {"n_train": len(tr), "n_test": len(te), "n_clusters": len(clusters), "configs": {}}
    for b in barriers:
        sides = (LONG, SHORT) if "both" in modes else (LONG,)
        fitted = {s: fit_side(x_sel, clusters, data.labels[(b, s)].iloc[tr], data.vol, cfg) for s in sides}
        p_te = {s: m.predict(x_te) for s, m in fitted.items()}
        for mode in modes:
            name = f"{b}_{mode}"
            side_tr = chosen_side({s: m.oof for s, m in fitted.items()}, fitted, mode)
            lab_tr = side_lookup(data.labels, b, side_tr)
            lab_tr = lab_tr[lab_tr["usable"]]
            side_tr = side_tr.loc[lab_tr.index]
            meta, oof, thr = fit_meta(meta_matrix(x_tr, side_tr, {s: m.oof for s, m in fitted.items()}, fitted, mode), lab_tr, cfg)
            side_te = chosen_side(p_te, fitted, mode)
            lab_te = side_lookup(data.labels, b, side_te)
            prob = pd.Series(meta.predict_proba(meta_matrix(x_te, side_te, p_te, fitted, mode))[:, 1], index=x_te.index)
            pred = pd.DataFrame({"config": name, "side": side_te, "meta_prob": prob, "meta_threshold": thr,
                                 "prob_long": p_te[LONG], "prob_short": p_te.get(SHORT, pd.Series(np.nan, x_te.index)),
                                 **{k: lab_te[k] for k in ("label", "net_ret", "t1", "usable")}})
            preds.append(pred)
            oofs.append(oof.assign(config=name, side=side_tr, label=lab_tr["label"], net_ret=lab_tr["net_ret"],
                                   vol=data.vol.loc[lab_tr.index], meta_weight=lab_tr["meta_weight"]))
            ok = pred["usable"]
            info["configs"][name] = {
                "threshold": thr, "long_share": round(float((side_te == LONG).mean()), 4),
                "kept_share": round(float((prob >= thr).mean()), 4),
                "meta_auc_test": _auc(pred.loc[ok, "label"], prob[ok]),
                "long_auc_test": _auc(*(z[data.labels[(b, LONG)].iloc[te]["usable"]] for z in (data.labels[(b, LONG)].iloc[te]["label"], p_te[LONG]))),
                "short_auc_test": _auc(*(z[data.labels[(b, SHORT)].iloc[te]["usable"]] for z in (data.labels[(b, SHORT)].iloc[te]["label"], p_te[SHORT]))) if SHORT in p_te else None,
                "win_rate_train": round(float(lab_tr["label"].mean()), 4),
            }
        info[f"features_{b}"] = {str(s): m.features for s, m in fitted.items()}
    info["seconds"] = round(time.perf_counter() - start, 1)
    return pd.concat(preds), pd.concat(oofs), info
