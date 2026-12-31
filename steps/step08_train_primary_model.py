from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.models import (
    PrimaryEnsembleClassifier,
    evaluate_primary_predictions,
    generate_oof_predictions,
    purged_random_search,
    save_primary_model,
)


def run_step_8() -> None:
    print("=" * 72)
    print("BƯỚC 8: HUẤN LUYỆN & TINH CHỈNH PRIMARY MODEL (RF + XGBOOST ON PURGED CV)")
    print("=" * 72)

    # [1/6] Đọc cấu hình
    config_path = BASE_DIR / "configs" / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {}

    data_cfg = cfg.get("data", {})
    cv_cfg = cfg.get("cv", {})
    pm_cfg = cfg.get("primary_model", {})
    rf_cfg = pm_cfg.get("rf", {})
    xgb_cfg = pm_cfg.get("xgb", {})

    labels_file = BASE_DIR / data_cfg.get(
        "labels_path", "data/processed/AAPL_triple_barrier_labels.parquet"
    )
    weights_file = BASE_DIR / data_cfg.get(
        "weights_path", "data/processed/AAPL_sample_weights.parquet"
    )
    train_selected_file = BASE_DIR / data_cfg.get(
        "train_selected_path", "data/processed/AAPL_train_selected.parquet"
    )
    selection_report_file = BASE_DIR / data_cfg.get(
        "selection_report_path", "data/processed/AAPL_selection_report.json"
    )
    oof_output_file = BASE_DIR / data_cfg.get(
        "primary_oof_path", "data/processed/AAPL_primary_oof.parquet"
    )
    model_output_file = BASE_DIR / data_cfg.get(
        "primary_model_path", "models/AAPL_primary_model.joblib"
    )

    for req_file, step_hint in [
        (labels_file, "step04_label_triple_barrier.py"),
        (weights_file, "step05_compute_sample_weights.py"),
    ]:
        if not req_file.exists():
            raise FileNotFoundError(
                f"Không tìm thấy tệp dữ liệu bắt buộc: {req_file}. "
                f"Vui lòng chạy {step_hint} trước."
            )

    if not train_selected_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tập đặc trưng Train đã chọn: {train_selected_file}. "
            "Vui lòng chạy 'python step06_build_features.py' rồi 'python step07_select_features.py' trước."
        )
    if not selection_report_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy báo cáo chọn feature: {selection_report_file}. "
            "Vui lòng chạy 'python step07_select_features.py' trước."
        )

    # [2/6] Nạp dữ liệu và khóa cứng tập Out-of-Sample (2023-2025)
    print(f"[1/6] Đang nạp dữ liệu từ:\n      - Features: {train_selected_file.name}\n      - Labels  : {labels_file.name}\n      - Weights : {weights_file.name}")
    df_X = pd.read_parquet(train_selected_file)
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
    missing_features = [col for col in feature_cols if col not in df_X.columns]
    if missing_features:
        raise KeyError(
            f"Tập Train thiếu feature được liệt kê trong báo cáo: {missing_features}"
        )
    df_labels = pd.read_parquet(labels_file)
    df_weights = pd.read_parquet(weights_file)

    common_idx = df_X.index.intersection(df_labels.index).intersection(df_weights.index)
    common_idx = common_idx.sort_values()

    # Nested selection: X_all chứa hợp feature của các fold; mỗi fold OOF chỉ dùng tập riêng của nó
    fold_feature_sets = selection_report.get("fold_feature_sets") or None
    union_cols = selection_report.get("union_features_saved") or feature_cols
    union_cols = [c for c in union_cols if c in df_X.columns]
    X_all = df_X.loc[common_idx, union_cols]
    labels_all = df_labels.loc[common_idx]
    weights_all = df_weights.loc[common_idx]

    weight_col = "sample_weight" if "sample_weight" in weights_all.columns else weights_all.columns[0]
    uniqueness_col = "avg_uniqueness" if "avg_uniqueness" in weights_all.columns else None

    oos_start = pd.Timestamp(cv_cfg.get("oos_start_date", "2023-01-01"))
    if X_all.index.tz is not None and oos_start.tz is None:
        oos_start = oos_start.tz_localize(X_all.index.tz)

    # Khóa giai đoạn OOS (2023-2025): toàn bộ tuning và OOF chỉ chạy trên dữ liệu < oos_start
    dev_mask = (X_all.index < oos_start) & (labels_all["t1"] < oos_start)
    X_dev = X_all.loc[dev_mask]
    y_dev = labels_all.loc[dev_mask, "bin"].astype(int)
    t1_dev = labels_all.loc[dev_mask, "t1"]
    w_dev = weights_all.loc[dev_mask, weight_col].astype(float)

    if uniqueness_col is not None:
        avg_u = float(weights_all.loc[dev_mask, uniqueness_col].mean())
    else:
        avg_u = 0.50

    print(
        f"[2/6] Khóa giai đoạn OOS từ {oos_start.date()}: "
        f"Sử dụng {len(X_dev)} sự kiện In-Sample Development "
        f"(avgU = {avg_u:.4f}, số features đầu vào = {X_dev.shape[1]})."
    )

    n_splits = int(cv_cfg.get("n_splits", 5))
    pct_embargo = float(cv_cfg.get("pct_embargo", 0.02))
    min_embargo_bars = int(cv_cfg.get("min_embargo_bars", 20))
    n_iter = int(pm_cfg.get("n_iter_search", 25))
    max_sel_feats = int(pm_cfg.get("max_selected_features", 40))
    random_state = int(pm_cfg.get("random_state", 42))
    model_family = str(pm_cfg.get("model_family", "ensemble")).lower()
    recall_threshold = float(pm_cfg.get("recall_threshold", 0.32))
    min_target_recall = float(pm_cfg.get("min_target_recall", 0.65))
    val_split_ratio = float(xgb_cfg.get("val_split_ratio", 0.15))

    best_rf_params: dict = {}
    best_xgb_params: dict = {}

    # [3/6] Random Search trên PurgedKFold (Scoring: Log-Loss)
    if model_family in ("rf", "ensemble"):
        print(f"[3/6] Đang chạy Purged Random Search ({n_iter} trials) cho Random Forest")
        rf_grid = {
            "n_estimators": [rf_cfg.get("n_estimators", 300)],
            "max_features": rf_cfg.get("max_features_grid", ["sqrt", 1]),
            "min_weight_fraction_leaf": rf_cfg.get(
                "min_weight_fraction_leaf_grid", [0.03, 0.05, 0.07]
            ),
        }
        rf_tune = purged_random_search(
            X=X_dev,
            y=y_dev,
            t1=t1_dev,
            sample_weights=w_dev,
            model_type="rf",
            avg_uniqueness=avg_u,
            n_iter=min(n_iter, 12),
            n_splits=n_splits,
            pct_embargo=pct_embargo,
            min_embargo_bars=min_embargo_bars,
            max_selected_features=max_sel_feats,
            param_distributions=rf_grid,
            random_state=random_state,
            fold_feature_sets=fold_feature_sets,
        )
        best_rf_params = rf_tune.best_params
        print(
            f"      -> Best RF Log-Loss: {rf_tune.best_cv_log_loss:.5f} | Params: {best_rf_params}"
        )

    if model_family in ("xgb", "ensemble"):
        print(f"[3/6] Đang chạy Purged Random Search ({n_iter} trials) cho XGBoost")
        xgb_grid = {
            "n_estimators": [xgb_cfg.get("n_estimators", 600)],
            "max_depth": xgb_cfg.get("max_depth_grid", [3, 4]),
            "learning_rate": xgb_cfg.get("learning_rate_grid", [0.015, 0.02, 0.03]),
            "subsample": xgb_cfg.get("subsample_grid", [0.6, 0.75, 0.85]),
            "colsample_bytree": xgb_cfg.get("colsample_bytree_grid", [0.5, 0.7, 0.85]),
            "reg_lambda": xgb_cfg.get("reg_lambda_grid", [1.0, 2.0, 5.0]),
            "early_stopping_rounds": [xgb_cfg.get("early_stopping_rounds", 35)],
        }
        xgb_tune = purged_random_search(
            X=X_dev,
            y=y_dev,
            t1=t1_dev,
            sample_weights=w_dev,
            model_type="xgb",
            avg_uniqueness=avg_u,
            n_iter=n_iter,
            n_splits=n_splits,
            pct_embargo=pct_embargo,
            min_embargo_bars=min_embargo_bars,
            max_selected_features=max_sel_feats,
            param_distributions=xgb_grid,
            random_state=random_state + 99,
            fold_feature_sets=fold_feature_sets,
        )
        best_xgb_params = xgb_tune.best_params
        print(
            f"      -> Best XGB Log-Loss: {xgb_tune.best_cv_log_loss:.5f} | Params: {best_xgb_params}"
        )

    # [4/6] Sinh Out-of-Fold (OOF) Probabilities & High-Recall Side cho Bước 10
    print("[4/6] Đang tạo dự báo Out-of-Fold (OOF) chống rò rỉ cho Meta-Labeling (Bước 10)")
    oof_df = generate_oof_predictions(
        X=X_dev,
        y=y_dev,
        t1=t1_dev,
        sample_weights=w_dev,
        avg_uniqueness=avg_u,
        model_family=model_family,
        rf_params=best_rf_params,
        xgb_params=best_xgb_params,
        n_splits=n_splits,
        pct_embargo=pct_embargo,
        min_embargo_bars=min_embargo_bars,
        max_selected_features=max_sel_feats,
        recall_threshold=recall_threshold,
        val_split_ratio=val_split_ratio,
        random_state=random_state,
        fold_feature_sets=fold_feature_sets,
    )

    # [5/6] Kiểm định hiệu năng OOF & Mục tiêu High-Recall
    metrics = evaluate_primary_predictions(
        oof_df=oof_df,
        sample_weights=w_dev,
        min_target_recall=min_target_recall,
    )
    print("[5/6] Báo cáo kiểm định Out-of-Fold Primary Model:")
    print(f"      - OOF Log-Loss              : {metrics['oof_log_loss']}")
    print(f"      - Directional Recall (-1/+1): {metrics['directional_recall']} (Mục tiêu >= {min_target_recall})")
    print(f"      - Recall Long (+1)          : {metrics['recall_long_1']} | Precision: {metrics['precision_long_1']}")
    print(f"      - Recall Short (-1)         : {metrics['recall_short_minus1']} | Precision: {metrics['precision_short_minus1']}")
    print(f"      - Tỷ lệ phát tín hiệu       : {metrics['trade_coverage_pct']}% ({metrics['active_trade_signals']}/{metrics['n_oof_samples']})")

    if not metrics["meets_high_recall_goal"]:
        print(
            "      [CẢNH BÁO] Directional Recall thấp hơn kỳ vọng. "
            "Hãy cân nhắc giảm 'recall_threshold' trong configs/config.yaml để tăng độ phủ cho Meta-Model."
        )

    # [6/6] Huấn luyện mô hình Primary cuối cùng trên tập Development và lưu artifacts
    print("[6/6] Đang huấn luyện Primary Model trên toàn bộ tập Development và xuất artifacts")
    final_primary = PrimaryEnsembleClassifier(
        avg_uniqueness=avg_u,
        model_family=model_family,
        rf_params=best_rf_params,
        xgb_params=best_xgb_params,
        max_selected_features=max_sel_feats,
        recall_threshold=recall_threshold,
        val_split_ratio=val_split_ratio,
        random_state=random_state,
    )
    final_primary.fit(X_dev[feature_cols], y_dev, t1=t1_dev, sample_weights=w_dev)

    oof_output_file.parent.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(oof_output_file, engine="pyarrow", compression="snappy")
    save_primary_model(final_primary, model_output_file)

    print(f"      -> Đã lưu OOF predictions : {oof_output_file}")
    print(f"      -> Đã lưu Primary model   : {model_output_file}")
    print("HOÀN TẤT BƯỚC 8.")

    # Vẽ biểu đồ vào figures/step08/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 8")
    plot_step_8()


def plot_step_8(base_dir: Path = BASE_DIR) -> list:
    """
    Vẽ biểu đồ (Bước 8: mô hình sơ cấp RF + XGBoost).

    Đọc AAPL_primary_oof.parquet, lưu vào figures/step08/:
      - 01_xac_suat_oof_theo_nhan.png : phân phối xác suất OOF của lớp +1 tách theo nhãn thật.
        Hai đường gần trùng nhau nghĩa là mô hình phân biệt hai lớp rất yếu (AUC ~ 0,53).
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from src import plotting as pl

    pl.apply_style()
    paths = pl.data_paths(base_dir)
    out_dir = pl.figure_dir(base_dir, 8)
    oof = pd.read_parquet(paths["primary_oof_path"])
    saved = []

    bins = np.linspace(0, 1, 31)
    pos = oof.loc[oof["true_bin"] == 1, "prob_1"]
    neg = oof.loc[oof["true_bin"] == -1, "prob_1"]
    fig, ax = plt.subplots(figsize=(7, 2.5))
    ax.hist(pos, bins=bins, color=pl.BLUE, histtype="step", lw=1.8, label=f"Nhãn thật +1 ({len(pos)})")
    ax.hist(neg, bins=bins, color=pl.ORANGE, histtype="step", lw=1.8, label=f"Nhãn thật −1 ({len(neg)})")
    ax.axvline(0.5, color=pl.GREY, ls="--", lw=0.8)
    ax.set_xlabel("Xác suất OOF của lớp +1")
    ax.set_ylabel("Số sự kiện")
    ax.legend(loc="upper left")
    saved.append(pl.save_fig(fig, out_dir, "01_xac_suat_oof_theo_nhan"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step08_train_primary_model.py              -> chạy Bước 8 rồi vẽ biểu đồ
    # python step08_train_primary_model.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_8()
    else:
        run_step_8()
