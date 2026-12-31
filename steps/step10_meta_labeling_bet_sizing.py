from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.models import (
    MetaLabelingSystem,
    build_meta_features,
    derive_meta_labels,
    evaluate_primary_vs_meta,
    generate_meta_oof_predictions,
    get_meta_bet_signals,
    load_primary_model,
    build_meta_training_weights,
    optimize_meta_threshold,
    optimize_meta_threshold_walkforward,
    tune_meta_xgb_purged,
)


def _print_comparison_block(title: str, rep: dict) -> None:
    p_only = rep["primary_only"]
    p_meta = rep["primary_plus_meta"]
    imp = rep["improvements"]
    print(f"\n--- {title} (N = {rep['n_candidate_trades']}, Threshold = {rep['threshold_used']}) ---")
    print(
        f"  [Primary Only]        Trades={p_only['n_signals_taken']:4d} | "
        f"Prec={p_only['precision']:.4f} | Rec={p_only['recall']:.4f} | "
        f"F1={p_only['f1_score']:.4f} | AUC={p_only['roc_auc']} | CM={p_only['confusion_matrix_labels_0_1']}"
    )
    print(
        f"  [Primary + Meta]      Trades={p_meta['n_signals_taken']:4d} | "
        f"Prec={p_meta['precision']:.4f} | Rec={p_meta['recall']:.4f} | "
        f"F1={p_meta['f1_score']:.4f} | AUC={p_meta['roc_auc']} | CM={p_meta['confusion_matrix_labels_0_1']}"
    )
    print(
        f"  [Cải thiện nhờ Meta]  Delta Precision = {imp['precision_delta']:+.4f} | "
        f"Delta F1 = {imp['f1_delta']:+.4f} | "
        f"Loại bỏ {imp['false_positives_removed']} False Positives (-{imp['false_positives_reduction_pct']}%)"
    )


def run_step_10() -> None:
    print("=" * 74)
    print("BƯỚC 10: META-LABELING (AFML 3.6) & BET SIZING (AFML CHƯƠNG 10)")
    print("=" * 74)

    config_path = BASE_DIR / "configs" / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}

    data_cfg = cfg.get("data", {})
    tb_cfg = cfg.get("triple_barrier", {})
    cv_cfg = cfg.get("cv", {})
    meta_cfg = cfg.get("meta_model", {})
    xgb_cfg = meta_cfg.get("xgb", {})
    bet_cfg = cfg.get("bet_sizing", {})

    vol_file = BASE_DIR / data_cfg.get("volatility_path", "data/processed/AAPL_ohlcv_volatility.parquet")
    weights_file = BASE_DIR / data_cfg.get("weights_path", "data/processed/AAPL_sample_weights.parquet")
    train_selected_file = BASE_DIR / data_cfg.get(
        "train_selected_path", "data/processed/AAPL_train_selected.parquet"
    )
    test_selected_file = BASE_DIR / data_cfg.get(
        "test_selected_path", "data/processed/AAPL_test_selected.parquet"
    )
    selection_report_file = BASE_DIR / data_cfg.get(
        "selection_report_path", "data/processed/AAPL_selection_report.json"
    )
    primary_oof_file = BASE_DIR / data_cfg.get("primary_oof_path", "data/processed/AAPL_primary_oof.parquet")
    primary_model_file = BASE_DIR / data_cfg.get("primary_model_path", "models/AAPL_primary_model.joblib")

    meta_oof_out = BASE_DIR / data_cfg.get("meta_oof_path", "data/processed/AAPL_meta_oof.parquet")
    meta_oos_out = BASE_DIR / data_cfg.get("meta_oos_signals_path", "data/processed/AAPL_meta_oos_signals.parquet")
    meta_model_out = BASE_DIR / data_cfg.get("meta_model_path", "models/AAPL_meta_model.joblib")
    report_out = BASE_DIR / data_cfg.get("meta_report_path", "data/processed/AAPL_meta_evaluation_report.json")

    for req_file, hint in [
        (vol_file, "step02_compute_volatility.py"),
        (weights_file, "step05_compute_sample_weights.py"),
        (train_selected_file, "step06_build_features.py / step07_select_features.py"),
        (test_selected_file, "step06_build_features.py / step07_select_features.py"),
        (selection_report_file, "step07_select_features.py"),
        (primary_oof_file, "step08_train_primary_model.py"),
        (primary_model_file, "step08_train_primary_model.py"),
    ]:
        if not req_file.exists():
            raise FileNotFoundError(
                f"Không tìm thấy tệp dữ liệu bắt buộc: {req_file}. Vui lòng chạy {hint} trước."
            )

    print("[1/7] Đang nạp dữ liệu giá, đặc trưng, trọng số và dự báo OOF của Primary Model")
    df_bars = pd.read_parquet(vol_file)
    df_train_selected = pd.read_parquet(train_selected_file)
    df_test_selected = pd.read_parquet(test_selected_file)
    with open(selection_report_file, "r", encoding="utf-8") as f:
        selection_report = json.load(f)
    feature_cols = selection_report.get("selected_features")
    if not isinstance(feature_cols, list) or not all(
        isinstance(col, str) for col in feature_cols
    ):
        raise ValueError(
            f"Báo cáo chọn feature không có danh sách 'selected_features': "
            f"{selection_report_file}"
        )
    if not feature_cols:
        raise ValueError(
            f"Danh sách 'selected_features' rỗng trong: {selection_report_file}"
        )
    for selected_file, selected_df in (
        (train_selected_file, df_train_selected),
        (test_selected_file, df_test_selected),
    ):
        missing_features = [col for col in feature_cols if col not in selected_df.columns]
        if missing_features:
            raise KeyError(
                f"Tập đặc trưng {selected_file} thiếu feature trong báo cáo: "
                f"{missing_features}"
            )
    fold_feature_sets = selection_report.get("fold_feature_sets") or None
    union_cols = selection_report.get("union_features_saved") or feature_cols
    union_cols = [c for c in union_cols if c in df_train_selected.columns]
    df_X = pd.concat(
        [
            df_train_selected.loc[:, union_cols],
            df_test_selected.loc[:, union_cols],
        ]
    ).sort_index()
    df_weights = pd.read_parquet(weights_file)
    df_prim_oof = pd.read_parquet(primary_oof_file)
    primary_model = load_primary_model(primary_model_file)

    # Đảm bảo chỉ dùng các mẫu OOF hợp lệ từ Bước 8 (chống rò rỉ in-sample)
    valid_oof = df_prim_oof[df_prim_oof["cv_fold"] >= 0].copy()
    oos_start = pd.Timestamp(cv_cfg.get("oos_start_date", "2023-01-01"))
    if df_X.index.tz is not None and oos_start.tz is None:
        oos_start = oos_start.tz_localize(df_X.index.tz)

    assert (valid_oof.index < oos_start).all(), (
        "Phát hiện dữ liệu OOS nằm trong tập OOF Development của Primary Model!"
    )

    weight_col = "sample_weight" if "sample_weight" in df_weights.columns else df_weights.columns[0]
    pt_sl = [float(tb_cfg.get("pt_mult", 2.0)), float(tb_cfg.get("sl_mult", 1.0))]
    vertical_days = int(tb_cfg.get("vertical_days", 20))
    min_ret = float(tb_cfg.get("min_ret", 0.001))
    label_execution = str(tb_cfg.get("execution", "close"))

    print("[2/7] Sinh Meta-Labels {0, 1} trên các tín hiệu kích hoạt của Primary (Development OOF)")
    meta_labels_dev = derive_meta_labels(
        close=df_bars["Close"],
        primary_side=valid_oof["primary_side"],
        trgt=df_bars["vol_yang_zhang"],
        pt_sl=pt_sl,
        vertical_days=vertical_days,
        min_ret=min_ret,
        ohlc=df_bars[["Open", "High", "Low", "Close"]],
        execution=label_execution,
    )
    # Giữ các sự kiện hoàn tất trước mốc OOS 2023-01-01
    meta_labels_dev = meta_labels_dev[meta_labels_dev["t1"] < oos_start]

    X_meta_dev = build_meta_features(
        X_base=df_X,
        primary_proba_df=valid_oof[["prob_-1", "prob_0", "prob_1"]],
        primary_side=valid_oof["primary_side"],
    ).loc[meta_labels_dev.index]

    y_meta_dev = meta_labels_dev["meta_label"].astype(int)
    t1_meta_dev = meta_labels_dev["t1"]
    meta_weight_mode = str(meta_cfg.get("weight_mode", "uniqueness_decay"))
    w_meta_dev = build_meta_training_weights(
        df_weights=df_weights,
        index=meta_labels_dev.index,
        mode=meta_weight_mode,
    )
    print(f"      -> Trọng số huấn luyện Meta: {meta_weight_mode}")

    print(
        f"      -> Tổng sự kiện ứng viên Meta (Development): {len(X_meta_dev)} | "
        f"Tỷ lệ dương tính (meta_label=1): {y_meta_dev.mean():.2%}"
    )

    # Tinh chỉnh siêu tham số Meta-XGBoost trên PurgedKFold + Embargo
    n_splits = int(cv_cfg.get("n_splits", 5))
    pct_embargo = float(cv_cfg.get("pct_embargo", 0.015))
    min_embargo_bars = int(cv_cfg.get("min_embargo_bars", 20))
    n_iter = int(meta_cfg.get("n_iter_search", 20))
    max_sel_feats = int(meta_cfg.get("max_selected_features", 45))
    val_split_ratio = float(meta_cfg.get("val_split_ratio", 0.15))
    random_state = int(meta_cfg.get("random_state", 42))

    print(f"[3/7] Tinh chỉnh Meta-XGBoost ({n_iter} trials) trên PurgedKFold + Embargo")
    xgb_grid = {
        "n_estimators": [xgb_cfg.get("n_estimators", 500)],
        "max_depth": xgb_cfg.get("max_depth_grid", [2, 3, 4]),
        "learning_rate": xgb_cfg.get("learning_rate_grid", [0.015, 0.02, 0.03]),
        "subsample": xgb_cfg.get("subsample_grid", [0.65, 0.80]),
        "colsample_bytree": xgb_cfg.get("colsample_bytree_grid", [0.55, 0.75]),
        "reg_lambda": xgb_cfg.get("reg_lambda_grid", [1.5, 3.0, 5.0]),
        "early_stopping_rounds": [xgb_cfg.get("early_stopping_rounds", 30)],
    }
    meta_tune = tune_meta_xgb_purged(
        X_meta=X_meta_dev,
        y_meta=y_meta_dev,
        t1=t1_meta_dev,
        sample_weights=w_meta_dev,
        n_iter=n_iter,
        n_splits=n_splits,
        pct_embargo=pct_embargo,
        min_embargo_bars=min_embargo_bars,
        max_selected_features=max_sel_feats,
        param_distributions=xgb_grid,
        random_state=random_state,
        fold_feature_sets=fold_feature_sets,
    )
    print(
        f"      -> Best Meta-XGB Log-Loss: {meta_tune.best_cv_log_loss:.5f} | "
        f"Params: {meta_tune.best_params}"
    )

    print("[4/7] Tạo dự báo Out-of-Fold cho Meta-Model & tối ưu ngưỡng trên Validation (không chạm OOS)")
    meta_oof_df = generate_meta_oof_predictions(
        X_meta=X_meta_dev,
        y_meta=y_meta_dev,
        t1=t1_meta_dev,
        sample_weights=w_meta_dev,
        xgb_params=meta_tune.best_params,
        n_splits=n_splits,
        pct_embargo=pct_embargo,
        min_embargo_bars=min_embargo_bars,
        max_selected_features=max_sel_feats,
        val_split_ratio=val_split_ratio,
        random_state=random_state,
        fold_feature_sets=fold_feature_sets,
    )

    thresh_kwargs = dict(
        y_true=y_meta_dev,
        meta_prob=meta_oof_df["meta_prob"],
        trade_returns=meta_labels_dev["meta_ret"],
        metric=str(meta_cfg.get("threshold_metric", "sharpe")),
        min_threshold=float(meta_cfg.get("min_threshold", 0.45)),
        max_threshold=float(meta_cfg.get("max_threshold", 0.90)),
        n_grid=int(meta_cfg.get("threshold_grid_size", 91)),
        min_trades_ratio=float(meta_cfg.get("min_trades_ratio", 0.15)),
    )
    if str(meta_cfg.get("threshold_selection", "walk_forward")) == "walk_forward":
        thresh_res = optimize_meta_threshold_walkforward(
            cv_fold=meta_oof_df["cv_fold"],
            min_train_folds=int(meta_cfg.get("min_train_folds", 2)),
            **thresh_kwargs,
        )
        for wf in thresh_res["walk_forward"]:
            print(f"      -> Walk-forward fold {wf}")
    else:
        thresh_res = optimize_meta_threshold(**thresh_kwargs)
        thresh_res["selection"] = "full_oof"
    best_threshold = thresh_res["best_threshold"]
    print(
        f"      -> Ngưỡng tối ưu chọn trên Validation ({thresh_res['metric']}): "
        f"tau* = {best_threshold:.4f} (Val Score = {thresh_res['best_val_score']:.4f})"
    )

    # Quy đổi xác suất Meta thành Bet Size (AFML Chương 10) trên tập Development OOF
    step_size = float(bet_cfg.get("step_size", 0.05))
    average_active = bool(bet_cfg.get("average_active", True))
    size_mode = str(bet_cfg.get("size_mode", "afml"))

    dev_bet_df = get_meta_bet_signals(
        meta_prob=meta_oof_df["meta_prob"].fillna(0.0),
        primary_side=meta_labels_dev["side"],
        t1=t1_meta_dev,
        prob_threshold=best_threshold,
        step_size=step_size,
        average_active=average_active,
        size_mode=size_mode,
    )
    meta_oof_export = pd.concat(
        [
            meta_oof_df,
            dev_bet_df.drop(columns=["meta_prob"]),
            meta_labels_dev[["meta_ret", "barrier_type"]],
        ],
        axis=1,
    )

    dev_eval = evaluate_primary_vs_meta(
        y_meta_true=y_meta_dev,
        primary_chosen_prob=X_meta_dev["primary_chosen_prob"],
        meta_prob=meta_oof_df["meta_prob"],
        threshold=best_threshold,
        trade_returns=meta_labels_dev["meta_ret"],
    )
    _print_comparison_block("BÁO CÁO DEVELOPMENT OOF (2012–2022)", dev_eval)

    print("\n[5/7] Huấn luyện MetaLabelingSystem trên Development và đánh giá trên Locked OOS (2023–2025)")
    final_meta_system = MetaLabelingSystem(
        xgb_params=meta_tune.best_params,
        max_selected_features=max_sel_feats,
        prob_threshold=best_threshold,
        step_size=step_size,
        average_active=average_active,
        val_split_ratio=val_split_ratio,
        random_state=random_state,
        size_mode=size_mode,
    )
    extra_union = [c for c in union_cols if c not in feature_cols]
    final_meta_system.fit(
        X_meta_dev.drop(columns=extra_union), y_meta_dev, t1=t1_meta_dev, sample_weights=w_meta_dev
    )

    # Suy luận ngoài mẫu hoàn toàn trên giai đoạn khóa 2023-2025
    X_oos_raw = df_X.loc[df_X.index >= oos_start, feature_cols]
    oos_prim_proba = primary_model.predict_proba_df(X_oos_raw)
    oos_prim_side = primary_model.predict_side(X_oos_raw)

    meta_labels_oos = derive_meta_labels(
        close=df_bars["Close"],
        primary_side=oos_prim_side,
        trgt=df_bars["vol_yang_zhang"],
        pt_sl=pt_sl,
        vertical_days=vertical_days,
        min_ret=min_ret,
        ohlc=df_bars[["Open", "High", "Low", "Close"]],
        execution=label_execution,
    )

    X_meta_oos = build_meta_features(
        X_base=X_oos_raw,
        primary_proba_df=oos_prim_proba,
        primary_side=oos_prim_side,
    ).loc[meta_labels_oos.index]

    oos_signals_df = final_meta_system.predict_signals(
        X_meta=X_meta_oos,
        primary_side=meta_labels_oos["side"],
        t1=meta_labels_oos["t1"],
    )
    oos_signals_df["t1"] = meta_labels_oos["t1"]
    oos_signals_df["meta_true"] = meta_labels_oos["meta_label"]
    oos_signals_df["meta_ret"] = meta_labels_oos["meta_ret"]
    oos_signals_df["barrier_type"] = meta_labels_oos["barrier_type"]

    oos_eval = evaluate_primary_vs_meta(
        y_meta_true=meta_labels_oos["meta_label"],
        primary_chosen_prob=X_meta_oos["primary_chosen_prob"],
        meta_prob=oos_signals_df["meta_prob"],
        threshold=best_threshold,  # Dùng đúng ngưỡng đã chọn trên Validation!
        trade_returns=meta_labels_oos["meta_ret"],
    )
    _print_comparison_block("BÁO CÁO LOCKED OUT-OF-SAMPLE (2023–2025)", oos_eval)

    # Lưu toàn bộ artifacts phục vụ Bước 11 (Backtest)
    print("\n[6/7] Lưu trữ Meta-Model, OOF predictions, OOS signals và báo cáo đối chiếu")
    meta_oof_out.parent.mkdir(parents=True, exist_ok=True)
    meta_model_out.parent.mkdir(parents=True, exist_ok=True)

    meta_oof_export.to_parquet(meta_oof_out, engine="pyarrow", compression="snappy")
    oos_signals_df.to_parquet(meta_oos_out, engine="pyarrow", compression="snappy")
    joblib.dump(final_meta_system, meta_model_out)

    full_report = {
        "threshold_optimization": {
            "best_threshold": thresh_res["best_threshold"],
            "best_val_score": thresh_res["best_val_score"],
            "metric": thresh_res["metric"],
            "selection": thresh_res.get("selection"),
            "full_oof_threshold": thresh_res.get("full_oof_threshold"),
            "walk_forward": thresh_res.get("walk_forward"),
            "weight_mode": meta_weight_mode,
        },
        "development_oof_evaluation": dev_eval,
        "locked_oos_evaluation": oos_eval,
    }
    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    print(f"      -> Đã lưu Meta OOF          : {meta_oof_out}")
    print(f"      -> Đã lưu Meta OOS Signals  : {meta_oos_out}")
    print(f"      -> Đã lưu Meta Model        : {meta_model_out}")
    print(f"      -> Đã lưu Evaluation Report : {report_out}")
    print("HOÀN TẤT BƯỚC 10.")

    # Vẽ biểu đồ vào figures/step10/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 10")
    plot_step_10()


def plot_step_10(base_dir: Path = BASE_DIR) -> list:
    """
    Vẽ biểu đồ (Bước 10: meta-labeling).

    Đọc AAPL_meta_oof.parquet, AAPL_meta_oos_signals.parquet và
    AAPL_meta_evaluation_report.json, lưu vào figures/step10/:
      - 01_anh_huong_nguong_meta.png : trên tập phát triển, số lệnh được giữ (trái) và tỷ lệ
        thắng của lệnh được giữ (phải) theo ngưỡng τ; đường ngang là tỷ lệ thắng khi nhận hết.
      - 02_xac_suat_meta_dev_vs_oos.png : phân phối xác suất meta OOF (phát triển) và OOS.
    """
    import json

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from src import plotting as pl

    pl.apply_style()
    paths = pl.data_paths(base_dir)
    out_dir = pl.figure_dir(base_dir, 10)
    meta_oof = pd.read_parquet(paths["meta_oof_path"])
    meta_oos = pd.read_parquet(paths["meta_oos_signals_path"])
    with open(paths["meta_report_path"], "r", encoding="utf-8") as f:
        report = json.load(f)
    tau = report["threshold_optimization"]["best_threshold"]
    base_win = report["development_oof_evaluation"]["primary_only"]["precision"] * 100
    saved = []

    # (1) Quét ngưỡng quanh τ* chỉ trên OOF phát triển (không dùng OOS để chọn ngưỡng)
    grid = np.round(np.arange(tau - 0.02, tau + 0.0601, 0.005), 3)
    kept = [(meta_oof["meta_prob"] >= t).sum() for t in grid]
    win = [meta_oof.loc[meta_oof["meta_prob"] >= t, "meta_true"].mean() * 100 if n > 0 else np.nan
           for t, n in zip(grid, kept)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.5))
    a1.plot(grid, kept, color=pl.BLUE, marker="o", ms=3)
    a1.axvline(tau, color=pl.GREY, ls="--", lw=0.8)
    a1.set_xlabel("Ngưỡng τ")
    a1.set_ylabel("Số lệnh được giữ (tập phát triển)")
    a2.plot(grid, win, color=pl.AQUA, marker="o", ms=3)
    a2.axhline(base_win, color=pl.ORANGE, ls="--", lw=0.8)
    a2.text(grid[0], base_win + 0.5, f"Primary nhận hết: {pl.vn_number(base_win, 1)}%",
            fontsize=7, color=pl.TEXT_2)
    a2.axvline(tau, color=pl.GREY, ls="--", lw=0.8)
    a2.set_xlabel("Ngưỡng τ")
    a2.set_ylabel("Tỷ lệ thắng của lệnh giữ (%)")
    saved.append(pl.save_fig(fig, out_dir, "01_anh_huong_nguong_meta"))

    # (2) Xác suất meta dồn trong một dải hẹp quanh τ* ở cả phát triển và OOS
    lo = min(meta_oof["meta_prob"].min(), meta_oos["meta_prob"].min()) - 0.01
    hi = max(meta_oof["meta_prob"].max(), meta_oos["meta_prob"].max()) + 0.01
    bins = np.linspace(lo, hi, 45)
    oos_years = pl.to_utc_date(meta_oos.index).year
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.hist(meta_oof["meta_prob"], bins=bins, color=pl.BLUE, histtype="step", lw=1.8, density=True,
            label=f"OOF phát triển ({len(meta_oof)})")
    ax.hist(meta_oos["meta_prob"], bins=bins, color=pl.ORANGE, histtype="step", lw=1.8, density=True,
            label=f"OOS {oos_years.min()}-{oos_years.max()} ({len(meta_oos)})")
    ax.axvline(tau, color=pl.TEXT, ls="--", lw=1)
    ax.text(tau - 0.002, ax.get_ylim()[1] * 0.93, f"τ* = {pl.vn_number(tau)}", fontsize=8, ha="right")
    ax.set_xlabel("Xác suất meta")
    ax.set_ylabel("Mật độ")
    ax.legend(loc="upper right")
    saved.append(pl.save_fig(fig, out_dir, "02_xac_suat_meta_dev_vs_oos"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step10_meta_labeling_bet_sizing.py              -> chạy Bước 10 rồi vẽ biểu đồ
    # python step10_meta_labeling_bet_sizing.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_10()
    else:
        run_step_10()
