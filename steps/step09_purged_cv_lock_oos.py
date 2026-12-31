from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.cv import (
    PurgedKFold,
    audit_purged_splits,
    compare_standard_vs_purged_cv,
    lock_oos_holdout_split,
)


def run_step_9() -> None:
    print("=" * 74)
    print("BƯỚC 9: PURGED K-FOLD + EMBARGO & KHÓA GIAI ĐOẠN TEST OOS (2023–2025)")
    print("=" * 74)

    # [1/5] Nạp cấu hình dự án
    config_path = BASE_DIR / "configs" / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {}

    data_cfg = cfg.get("data", {})
    cv_cfg = cfg.get("cv", {})

    vol_file = BASE_DIR / data_cfg.get(
        "volatility_path", "data/processed/AAPL_ohlcv_volatility.parquet"
    )
    labels_file = BASE_DIR / data_cfg.get(
        "labels_path", "data/processed/AAPL_triple_barrier_labels.parquet"
    )
    weights_file = BASE_DIR / data_cfg.get(
        "weights_path", "data/processed/AAPL_sample_weights.parquet"
    )
    train_selected_file = BASE_DIR / data_cfg.get(
        "train_selected_path", "data/processed/AAPL_train_selected.parquet"
    )
    test_selected_file = BASE_DIR / data_cfg.get(
        "test_selected_path", "data/processed/AAPL_test_selected.parquet"
    )
    selection_report_file = BASE_DIR / data_cfg.get(
        "selection_report_path", "data/processed/AAPL_selection_report.json"
    )

    manifest_out = BASE_DIR / data_cfg.get(
        "cv_manifest_path", "data/processed/AAPL_cv_splits_manifest.json"
    )
    locked_dev_out = BASE_DIR / data_cfg.get(
        "locked_dev_path", "data/processed/AAPL_locked_dev_dataset.parquet"
    )
    locked_oos_out = BASE_DIR / data_cfg.get(
        "locked_oos_path", "data/processed/AAPL_locked_oos_dataset.parquet"
    )

    for req_file, hint in [
        (labels_file, "step04_label_triple_barrier.py"),
        (weights_file, "step05_compute_sample_weights.py"),
        (train_selected_file, "step06_build_features.py / step07_select_features.py"),
        (test_selected_file, "step06_build_features.py / step07_select_features.py"),
        (selection_report_file, "step07_select_features.py"),
    ]:
        if not req_file.exists():
            raise FileNotFoundError(
                f"Không tìm thấy tệp bắt buộc: {req_file}. Vui lòng chạy {hint} trước."
            )

    # [2/5] Đồng bộ dữ liệu sự kiện và trục thời gian thanh giá
    print("[1/5] Đang nạp dữ liệu đặc trưng, nhãn Triple-Barrier và trọng số mẫu")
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

    df_X = pd.concat(
        [
            df_train_selected.loc[:, feature_cols],
            df_test_selected.loc[:, feature_cols],
        ]
    ).sort_index()
    df_labels = pd.read_parquet(labels_file)
    df_weights = pd.read_parquet(weights_file)

    bar_index: pd.DatetimeIndex | None = None
    if vol_file.exists():
        df_bars = pd.read_parquet(vol_file)
        bar_index = pd.DatetimeIndex(df_bars.index).sort_values()

    common_idx = (
        df_X.index.intersection(df_labels.index)
        .intersection(df_weights.index)
        .sort_values()
    )
    X_all = df_X.loc[common_idx]
    labels_all = df_labels.loc[common_idx]
    weights_all = df_weights.loc[common_idx]

    weight_col = (
        "sample_weight"
        if "sample_weight" in weights_all.columns
        else weights_all.columns[0]
    )

    # [3/5] Khóa cứng giai đoạn kiểm thử ngoài mẫu cuối cùng (2023–2025)
    oos_start_date = str(cv_cfg.get("oos_start_date", "2023-01-01"))
    print(f"[2/5] Khóa cứng giai đoạn kiểm thử cuối (OOS >= {oos_start_date})")
    dev_bundle, oos_bundle, oos_summary = lock_oos_holdout_split(
        X=X_all,
        labels_df=labels_all,
        weights_df=weights_all,
        oos_start_date=oos_start_date,
    )
    assert oos_summary.zero_boundary_overlap, (
        "LỖI NGHIÊM TRỌNG: Phát hiện chồng lấn thời gian tại ranh giới Development và OOS!"
    )

    print(
        f"      - Tổng số sự kiện                : {oos_summary.total_events}\n"
        f"      - Tập Development (In-Sample)   : {oos_summary.dev_events_kept} sự kiện "
        f"({oos_summary.dev_date_range[0]} -> {oos_summary.dev_date_range[1]})\n"
        f"      - Mẫu ranh giới cuối 2022 bị purge: {oos_summary.boundary_purged_events}\n"
        f"      - Tập Holdout OOS (ĐÃ KHÓA)     : {oos_summary.oos_events_locked} sự kiện "
        f"({oos_summary.oos_date_range[0]} -> {oos_summary.oos_date_range[1]})"
    )

    # [4/5] Khởi tạo PurgedKFold + Embargo trên tập Development và kiểm toán
    n_splits = int(cv_cfg.get("n_splits", 5))
    pct_embargo = float(cv_cfg.get("pct_embargo", 0.015))
    min_embargo_bars = int(cv_cfg.get("min_embargo_bars", 20))
    random_state = int(cv_cfg.get("random_state", 42))
    k_grid = list(cv_cfg.get("k_leakage_audit_grid", [3, 5, 8, 10]))

    X_dev = dev_bundle["X"]
    y_dev = dev_bundle["y"]
    t1_dev = dev_bundle["t1"]
    w_dev = dev_bundle["weights"][weight_col]

    print(
        f"[3/5] Khởi tạo PurgedKFold (n_splits={n_splits}, pct_embargo={pct_embargo:.2%}, "
        f"min_embargo_bars={min_embargo_bars}) và kiểm toán rò rỉ..."
    )
    pkf = PurgedKFold(
        n_splits=n_splits,
        t1=t1_dev,
        pct_embargo=pct_embargo,
        min_embargo_bars=min_embargo_bars,
        bar_index=bar_index,
    )
    audit_report = audit_purged_splits(X=X_dev, t1=t1_dev, cv_gen=pkf)
    assert audit_report.passed, (
        f"Kiểm toán PurgedKFold thất bại: overlap_violations={audit_report.total_overlap_violations}, "
        f"embargo_violations={audit_report.total_embargo_violations}"
    )

    print(
        f"      - Kết quả kiểm toán Zero-Leakage : PASS "
        f"(Overlap violations = {audit_report.total_overlap_violations}, "
        f"Embargo violations = {audit_report.total_embargo_violations}, "
        f"Embargo size = {audit_report.effective_embargo_size} mẫu)"
    )
    for f_rec in audit_report.folds:
        print(
            f"        * Fold {f_rec.fold}: Train={f_rec.n_train:4d} | Test={f_rec.n_test:3d} "
            f"({f_rec.test_start} -> {f_rec.test_end}) | Purged+Embargoed={f_rec.n_purged_or_embargoed:3d}"
        )

    # [5/5] Thí nghiệm đối chiếu Standard K-Fold vs Purged K-Fold + Embargo theo số fold k
    print("[4/5] Đối chiếu Standard K-Fold (rò rỉ) vs Purged K-Fold + Embargo theo lưới k")
    leakage_df = compare_standard_vs_purged_cv(
        X=X_dev,
        y=y_dev,
        t1=t1_dev,
        sample_weight=w_dev,
        k_values=k_grid,
        pct_embargo=pct_embargo,
        min_embargo_bars=min_embargo_bars,
        bar_index=bar_index,
        random_state=random_state,
    )
    print(leakage_df.to_string(index=False))

    # Xuất các gói dữ liệu đã khóa và biên bản kiểm toán CV
    print("[5/5] Lưu tập Development, tập Holdout OOS đã khóa và biên bản kiểm toán CV")
    locked_dev_out.parent.mkdir(parents=True, exist_ok=True)

    dev_export = X_dev.copy()
    dev_export["t1"] = t1_dev
    dev_export["bin"] = y_dev
    dev_export["sample_weight"] = w_dev
    dev_export.to_parquet(locked_dev_out, engine="pyarrow", compression="snappy")

    oos_export = oos_bundle["X"].copy()
    oos_export["t1"] = oos_bundle["t1"]
    oos_export["bin"] = oos_bundle["y"]
    oos_export["sample_weight"] = oos_bundle["weights"][weight_col]
    oos_export.to_parquet(locked_oos_out, engine="pyarrow", compression="snappy")

    manifest_payload = {
        "oos_lock_summary": asdict(oos_summary),
        "purged_cv_audit": audit_report.to_dict(),
        "standard_vs_purged_comparison": leakage_df.to_dict(orient="records"),
    }
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(manifest_payload, f, indent=2, ensure_ascii=False)

    print(f"      -> Đã lưu Development dataset : {locked_dev_out}")
    print(f"      -> Đã lưu Locked OOS dataset  : {locked_oos_out}")
    print(f"      -> Đã lưu CV Audit Manifest   : {manifest_out}")
    print("HOÀN TẤT BƯỚC 9.")

    # Vẽ biểu đồ vào figures/step09/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 9")
    plot_step_9()


def plot_step_9(base_dir: Path = BASE_DIR) -> list:
    """
    Vẽ biểu đồ (Bước 9: Purged K-Fold, embargo, khóa OOS).

    Đọc AAPL_locked_dev_dataset.parquet, AAPL_locked_oos_dataset.parquet và
    AAPL_cv_splits_manifest.json, lưu vào figures/step09/:
      - 01_so_do_purged_kfold.png : với mỗi fold, sự kiện nào là train / test / bị purge
        hoặc embargo trên trục thời gian, kèm khối OOS khóa (bảng Purged 5-Fold ở mục 3.9).
      - 02_kfold_thuong_vs_purged.png : log-loss của K-Fold thường và Purged K-Fold theo K
        cùng số mẫu chồng lấn bị lọt (bảng thí nghiệm ở mục 3.9).
    """
    import json

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.patches import Patch
    from src import plotting as pl
    from src.cv import PurgedKFold

    pl.apply_style()
    cfg = pl.load_config(base_dir)
    cv_cfg = cfg.get("cv", {})
    paths = pl.data_paths(base_dir, cfg)
    out_dir = pl.figure_dir(base_dir, 9)
    dev = pd.read_parquet(paths["locked_dev_path"])
    oos = pd.read_parquet(paths["locked_oos_path"])
    bars = pd.read_parquet(paths["volatility_path"]).index
    with open(paths["cv_manifest_path"], "r", encoding="utf-8") as f:
        manifest = json.load(f)
    saved = []

    # (1) Tái tạo đúng bộ chia của Bước 9 rồi tô màu vai trò từng sự kiện trong mỗi fold
    pkf = PurgedKFold(
        n_splits=int(cv_cfg.get("n_splits", 5)),
        t1=dev["t1"],
        pct_embargo=float(cv_cfg.get("pct_embargo", 0.02)),
        min_embargo_bars=int(cv_cfg.get("min_embargo_bars", 20)),
        bar_index=bars,
    )
    t0 = pl.to_utc_date(dev.index)
    t0_oos = pl.to_utc_date(oos.index)
    role_color = {0: "#c9d9ee", 1: pl.ORANGE, 2: "#3b3b3b"}  # train / test / purge+embargo
    fig, ax = plt.subplots(figsize=(7, 2.8))
    folds = list(pkf.split(dev))
    for k, (train_idx, test_idx) in enumerate(folds):
        role = np.full(len(dev), 2)
        role[train_idx] = 0
        role[test_idx] = 1
        ax.scatter(t0, np.full(len(dev), k), c=[role_color[r] for r in role], marker="|", s=120, lw=1.2)
        n_drop = int((role == 2).sum())
        ax.text(t0_oos.max(), k, f"  train {len(train_idx)}, test {len(test_idx)}, loại {n_drop}",
                va="center", fontsize=7, color=pl.TEXT_2)
    ax.scatter(t0_oos, np.full(len(oos), -1), color=pl.GREY, marker="|", s=120, lw=1.2)
    ax.text(t0_oos.max(), -1, f"  OOS khóa {len(oos)}", va="center", fontsize=7, color=pl.TEXT_2)
    ax.set_yticks(list(range(-1, len(folds))))
    ax.set_yticklabels(["OOS"] + [f"Fold {k}" for k in range(len(folds))])
    ax.invert_yaxis()
    ax.set_xlim(t0.min() - pd.Timedelta(days=60), t0_oos.max() + pd.Timedelta(days=1400))
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=role_color[0], label="Train"), Patch(color=role_color[1], label="Test"),
                       Patch(color=role_color[2], label="Bị purge / embargo"),
                       Patch(color=pl.GREY, label="OOS khóa (không dùng khi tune)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=7)
    saved.append(pl.save_fig(fig, out_dir, "01_so_do_purged_kfold"))

    # (2) K-Fold thường so với Purged K-Fold (Logistic Regression, log-loss có trọng số)
    comp = pd.DataFrame(manifest["standard_vs_purged_comparison"])
    x = np.arange(len(comp))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
    a1.bar(x - 0.18, comp["std_kf_log_loss"], 0.34, color=pl.ORANGE, label="K-Fold thường")
    a1.bar(x + 0.18, comp["purged_kf_log_loss"], 0.34, color=pl.BLUE, label="Purged K-Fold")
    for i, gap in enumerate(comp["leakage_gap_log_loss"]):
        top = max(comp["std_kf_log_loss"].iloc[i], comp["purged_kf_log_loss"].iloc[i])
        a1.text(i, top + 0.01, f"{gap:+.4f}".replace(".", ","), ha="center", fontsize=7)
    a1.set_xticks(x)
    a1.set_xticklabels([f"K = {k}" for k in comp["n_splits_k"]])
    lo = min(comp["std_kf_log_loss"].min(), comp["purged_kf_log_loss"].min())
    a1.set_ylim(lo * 0.9, comp[["std_kf_log_loss", "purged_kf_log_loss"]].to_numpy().max() * 1.06)
    a1.set_ylabel("Log-loss (thấp hơn = lạc quan hơn)")
    a1.legend(loc="upper left", fontsize=7)
    a2.bar(x, comp["std_kf_leaked_overlaps"], color=pl.ORANGE, width=0.55)
    for i, v in enumerate(comp["std_kf_leaked_overlaps"]):
        a2.text(i, v + 0.3, str(int(v)), ha="center", fontsize=7)
    a2.set_xticks(x)
    a2.set_xticklabels([str(k) for k in comp["n_splits_k"]])
    a2.set_xlabel("K")
    a2.set_ylabel("Mẫu chồng lấn bị lọt (K-Fold thường)")
    saved.append(pl.save_fig(fig, out_dir, "02_kfold_thuong_vs_purged"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step09_purged_cv_lock_oos.py              -> chạy Bước 9 rồi vẽ biểu đồ
    # python step09_purged_cv_lock_oos.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_9()
    else:
        run_step_9()
