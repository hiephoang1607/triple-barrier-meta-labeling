"""Huấn luyện lại toàn bộ pipeline TBL trong từng lần chia CPCV.

Trong mỗi lần chia, chỉ dùng tập train để: chọn feature -> primary -> dự báo OOF của primary
-> meta -> ngưỡng meta. Tập test chỉ được dùng để dự báo.

Giới hạn cần ghi trong báo cáo:
  - Siêu tham số được cố định theo kết quả tune của Bước 8 và 10 trên toàn bộ giai đoạn dev,
    nên các lần chia không hoàn toàn độc lập với việc tune đó. Bậc fracdiff cũng vậy (Bước 6).
  - Feature được chọn một lần trên train của mỗi lần chia rồi dùng cho cả OOF bên trong, nên
    OOF của primary (dữ liệu train của meta) hơi lạc quan. Dự báo trên test không bị ảnh hưởng.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.cpcv import CombinatorialPurgedCV
from src.models import (
    MetaLabelingSystem,
    PrimaryEnsembleClassifier,
    avg_active_signals,
    build_meta_features,
    build_meta_training_weights,
    derive_meta_labels,
    discrete_signal,
    generate_meta_oof_predictions,
    generate_oof_predictions,
    get_meta_bet_signals,
    optimize_meta_threshold,
    optimize_meta_threshold_walkforward,
    predict_high_recall_side,
)
from src.selection import _select_features_on_train

# Tăng số này khi đổi logic huấn luyện, để không chạy tiếp trên kết quả cũ
PIPELINE_VERSION = 1

EVENT_META_COLS = (
    "t1", "trgt", "side", "barrier_type", "ret", "bin",
    "avg_uniqueness", "ret_weight", "time_decay", "sample_weight",
)


@dataclass
class CPCVData:
    """Dữ liệu dev dùng chung cho mọi lần chia."""

    events: pd.DataFrame          # đủ cột nhãn, trọng số và toàn bộ feature ứng viên
    feature_cols: List[str]
    side_labels: Dict[int, pd.DataFrame]  # nhãn meta nếu lệnh là mua (+1) hoặc bán (-1)
    t1_purge: pd.Series           # t1 muộn nhất trong hai chiều
    bar_index: pd.DatetimeIndex


def prepare_cpcv_data(
    events: pd.DataFrame, bars: pd.DataFrame, cfg: Dict[str, Any]
) -> CPCVData:
    """Lọc giai đoạn dev và tính sẵn nhãn meta cho cả hai chiều lệnh.

    Nhãn primary dùng rào của lệnh mua. Nếu primary chọn bán, rào đảo chiều và nhãn meta có
    thể kết thúc MUỘN hơn t1 gốc. Vì vậy purge phải theo t1 muộn nhất của hai chiều, nếu
    không nhãn meta trong train sẽ lấn vào khối test.
    """
    tb = cfg["triple_barrier"]
    oos_start = pd.Timestamp(cfg["cv"]["oos_start_date"])
    if events.index.tz is not None and oos_start.tz is None:
        oos_start = oos_start.tz_localize(events.index.tz)

    events = events.sort_index()
    dev = events[(events.index < oos_start) & (events["t1"] < oos_start)].copy()
    bars = bars.sort_index()

    side_labels: Dict[int, pd.DataFrame] = {}
    for side in (1, -1):
        lab = derive_meta_labels(
            close=bars["Close"],
            primary_side=pd.Series(side, index=dev.index),
            trgt=bars[tb["vol_col"]],
            pt_sl=[float(tb["pt_mult"]), float(tb["sl_mult"])],
            vertical_days=int(tb["vertical_days"]),
            min_ret=float(tb["min_ret"]),
            ohlc=bars[["Open", "High", "Low", "Close"]],
            execution=str(tb["execution"]),
        )
        if not lab.index.equals(dev.index):
            raise ValueError(f"Thiếu nhãn meta chiều {side:+d} cho một số sự kiện dev.")
        # Như Bước 10: nhãn kết thúc trong giai đoạn OOS thì không được dùng
        lab["usable"] = lab["t1"] < oos_start
        side_labels[side] = lab

    t1_purge = pd.concat(
        [dev["t1"], side_labels[1]["t1"], side_labels[-1]["t1"]], axis=1
    ).max(axis=1).rename("t1_purge")
    feature_cols = [c for c in dev.columns if c not in EVENT_META_COLS]
    return CPCVData(dev, feature_cols, side_labels, t1_purge, pd.DatetimeIndex(bars.index))


def make_splitter(
    data: CPCVData, n_groups: int, n_test_groups: int, purge_days: int, embargo_days: int
) -> CombinatorialPurgedCV:
    return CombinatorialPurgedCV(
        n_groups=n_groups,
        n_test_groups=n_test_groups,
        t1=data.t1_purge,
        bar_index=data.bar_index,
        purge_days=purge_days,
        embargo_days=embargo_days,
    )


def lookup_meta_labels(data: CPCVData, side: pd.Series) -> pd.DataFrame:
    """Nhãn meta theo chiều primary đã chọn cho từng sự kiện (bỏ sự kiện side = 0)."""
    parts = [
        data.side_labels[s].loc[side.index[side == s]] for s in (1, -1) if (side == s).any()
    ]
    if not parts:
        return data.side_labels[1].iloc[:0]
    return pd.concat(parts).sort_index()


def _auc(y: pd.Series, p: pd.Series) -> float | None:
    return round(float(roc_auc_score(y, p)), 4) if y.nunique() == 2 else None


def run_cpcv_split(
    data: CPCVData,
    splitter: CombinatorialPurgedCV,
    split_id: int,
    cfg: Dict[str, Any],
    selected: Optional[List[str]] = None,
    model_family: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Học lại từ đầu trên train của một lần chia và dự báo tập test.

    selected: feature đã được chọn trên train của ĐÚNG lần chia này, để bỏ qua khâu chọn lại.
    model_family: thay loại primary trong cấu hình ("rf", "xgb" hoặc "ensemble").
    """
    cv_cfg, sel_cfg = cfg["cv"], cfg["selection"]
    pm, mm, bet, cp = cfg["primary_model"], cfg["meta_model"], cfg["bet_sizing"], cfg["cpcv"]
    seed = int(cp["random_state"])
    inner = dict(
        n_splits=int(cv_cfg["n_splits"]),
        pct_embargo=float(cv_cfg["pct_embargo"]),
        min_embargo_bars=int(cv_cfg["min_embargo_bars"]),
    )
    timing: Dict[str, float] = {}
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timing[name] = round(now - clock, 2)
        clock = now

    tr, te = splitter.split_indices(split_id)
    train, test = data.events.iloc[tr], data.events.iloc[te]

    # Lớp quá hiếm (nhãn 0 chỉ có 3 sự kiện trên AAPL dev) có thể vắng mặt ở một fold bên
    # trong và làm XGBoost báo lỗi, nên bỏ khỏi train theo cùng một quy tắc ở mọi lần chia.
    counts = train["bin"].value_counts()
    rare = counts.index[counts < int(cp["min_class_count"])]
    train = train[~train["bin"].isin(rare)]
    avg_u = float(train["avg_uniqueness"].mean())

    # 1. Chọn feature
    if selected is None:
        selected = _select_features_on_train(
            train_df=train,
            feature_cols=data.feature_cols,
            s_cfg=sel_cfg,
            c_cfg=cv_cfg,
            max_samples_avg_u=avg_u,
        )["selected_features"]
    lap("selection")

    X_tr, y_tr = train[selected], train["bin"].astype(int)
    t1_tr, w_tr = train["t1"], train["sample_weight"].astype(float)
    primary_kwargs = dict(
        avg_uniqueness=avg_u,
        model_family=str(model_family or pm["model_family"]),
        rf_params=dict(cp["primary_rf_params"]),
        xgb_params=dict(cp["primary_xgb_params"]),
        max_selected_features=int(pm["max_selected_features"]),
        recall_threshold=float(pm["recall_threshold"]),
        val_split_ratio=float(pm["xgb"]["val_split_ratio"]),
        random_state=seed,
    )

    # 2. Primary: dự báo OOF bên trong train (để dạy meta) rồi fit trên toàn bộ train
    oof = generate_oof_predictions(
        X=X_tr, y=y_tr, t1=t1_tr, sample_weights=w_tr, **primary_kwargs, **inner
    )
    oof = oof[oof["cv_fold"] >= 0]
    primary = PrimaryEnsembleClassifier(**primary_kwargs).fit(
        X_tr, y_tr, t1=t1_tr, sample_weights=w_tr
    )
    lap("primary")

    # 3. Meta: nhãn theo chiều primary đã chọn trên OOF
    prob_cols = [c for c in oof.columns if c.startswith("prob_")]
    lab_tr = lookup_meta_labels(data, oof["primary_side"])
    lab_tr = lab_tr[lab_tr["usable"]]
    X_meta = build_meta_features(X_tr, oof[prob_cols], oof["primary_side"]).loc[lab_tr.index]
    y_meta = lab_tr["meta_label"].astype(int)
    w_meta = build_meta_training_weights(data.events, lab_tr.index, mode=str(mm["weight_mode"]))
    meta_params = dict(cp["meta_xgb_params"])
    meta_kwargs = dict(
        xgb_params=meta_params,
        max_selected_features=int(mm["max_selected_features"]),
        val_split_ratio=float(mm["val_split_ratio"]),
        random_state=seed,
    )
    meta_oof = generate_meta_oof_predictions(
        X_meta=X_meta, y_meta=y_meta, t1=lab_tr["t1"], sample_weights=w_meta,
        **meta_kwargs, **inner,
    )

    # 4. Ngưỡng meta chỉ chọn trên OOF của train
    thr_kwargs = dict(
        y_true=y_meta,
        meta_prob=meta_oof["meta_prob"],
        trade_returns=lab_tr["meta_ret"],
        metric=str(mm["threshold_metric"]),
        min_threshold=float(mm["min_threshold"]),
        max_threshold=float(mm["max_threshold"]),
        n_grid=int(mm["threshold_grid_size"]),
        min_trades_ratio=float(mm["min_trades_ratio"]),
    )
    if str(mm["threshold_selection"]) == "walk_forward":
        thr = optimize_meta_threshold_walkforward(
            cv_fold=meta_oof["cv_fold"], min_train_folds=int(mm["min_train_folds"]), **thr_kwargs
        )
    else:
        thr = optimize_meta_threshold(**thr_kwargs)
    threshold = float(thr["best_threshold"])
    meta = MetaLabelingSystem(prob_threshold=threshold, **meta_kwargs).fit(
        X_meta, y_meta, t1=lab_tr["t1"], sample_weights=w_meta
    )
    lap("meta")

    # 5. Dự báo test. Chưa trung bình hóa lệnh đồng thời: việc đó làm trên cả path.
    X_te = test[selected]
    proba = primary.predict_proba_df(X_te)
    side = predict_high_recall_side(proba, recall_threshold=float(pm["recall_threshold"]))
    meta_prob = pd.Series(
        meta.predict_proba(build_meta_features(X_te, proba, side))[:, 1], index=X_te.index
    )
    raw = get_meta_bet_signals(
        meta_prob=meta_prob,
        primary_side=side,
        t1=test["t1"],
        prob_threshold=threshold,
        step_size=0.0,
        average_active=False,
        size_mode=str(bet["size_mode"]),
    )
    lab_te = lookup_meta_labels(data, side).reindex(X_te.index)
    usable = lab_te["usable"].eq(True)
    pred = proba.copy()
    pred.insert(0, "split_id", int(split_id))
    pred.insert(1, "group_id", splitter.group_ids[te])
    pred["primary_side"] = side
    pred["meta_prob"] = meta_prob
    pred["meta_threshold"] = threshold
    pred["raw_bet_signal"] = raw["raw_bet_signal"]
    pred["t1"] = lab_te["t1"]
    pred["meta_label"] = lab_te["meta_label"].where(usable).astype("float64")
    pred["meta_ret"] = lab_te["meta_ret"].where(usable)
    lap("predict")

    kept = usable & pred["raw_bet_signal"].ne(0)
    directional = test["bin"].isin([-1, 1])
    info = {
        "split_id": int(split_id),
        "test_groups": list(splitter.test_combinations[split_id]),
        "n_train": int(len(train)),
        "n_test": int(len(te)),
        "n_purged_or_embargoed": int(len(data.events) - len(tr) - len(te)),
        "n_rare_class_dropped": int(len(tr) - len(train)),
        "meta_threshold": threshold,
        "meta_train_win_rate": float(y_meta.mean()),
        "primary_auc_test": _auc(test.loc[directional, "bin"], proba.loc[directional, "prob_1"]),
        "meta_auc_test": _auc(pred.loc[usable, "meta_label"], pred.loc[usable, "meta_prob"]),
        "win_rate_all": round(float(pred.loc[usable, "meta_label"].mean()), 4),
        "win_rate_kept": round(float(pred.loc[kept, "meta_label"].mean()), 4) if kept.any() else None,
        "n_kept": int(pred["raw_bet_signal"].ne(0).sum()),
        "selected_features": selected,
        "seconds": {**timing, "total": round(sum(timing.values()), 2)},
    }
    return pred, info


def assemble_path_signals(
    predictions: pd.DataFrame,
    splitter: CombinatorialPurgedCV,
    step_size: float = 0.05,
    average_active: bool = True,
) -> pd.DataFrame:
    """Ghép dự báo các lần chia thành chuỗi tín hiệu của từng path (cột path_id).

    Trung bình hóa lệnh đồng thời và rời rạc hóa chạy trên cả path, vì các lệnh ở hai nhóm
    cạnh nhau có thể cùng mở. Kết quả của một path đưa thẳng được vào run_event_driven_backtest.
    """
    by_key = {key: df for key, df in predictions.groupby(["split_id", "group_id"], sort=False)}
    out = []
    for path_id, row in enumerate(splitter.path_matrix()):
        missing = [(int(s), g) for g, s in enumerate(row) if (int(s), g) not in by_key]
        if missing:
            raise ValueError(f"Path {path_id} thiếu dự báo (lần chia, nhóm): {missing[:5]}")
        path = pd.concat([by_key[(int(s), g)] for g, s in enumerate(row)])
        if not path.index.equals(splitter.t1.index):
            raise ValueError(f"Path {path_id} không phủ đúng một lần mọi sự kiện.")
        raw = path["raw_bet_signal"]
        kept = raw.ne(0)
        size = raw[kept].abs()
        if average_active and kept.any():
            size = avg_active_signals(size, t1=path.loc[kept, "t1"])
        signal = pd.Series(0.0, index=path.index)
        signal.loc[kept] = (np.sign(raw[kept]) * size).to_numpy()
        path = path.assign(bet_signal=discrete_signal(signal, step_size=step_size))
        path["bet_size"] = path["bet_signal"].abs()
        path.insert(0, "path_id", path_id)
        out.append(path)
    return pd.concat(out)
