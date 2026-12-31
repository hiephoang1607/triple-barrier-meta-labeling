import json
from pathlib import Path
import sys
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.selection import run_feature_selection_pipeline, validate_feature_selection


def run_step_7():
    print("=" * 60)
    print("BẮT ĐẦU BƯỚC 7: CHỌN LỌC ĐẶC TRƯNG (ONC + CLUSTERED MDI/MDA/SFI)")
    print("=" * 60)

    # 1. Đọc cấu hình từ configs/config.yaml
    config_path = BASE_DIR / "configs" / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            data_cfg = cfg["data"]
            cv_cfg = cfg.get("cv", {})
            sel_cfg = cfg.get("selection", {})
    else:
        data_cfg = {
            "event_features_path": "data/processed/AAPL_event_features.parquet",
            "weights_meta_path": "data/processed/AAPL_weights_meta.json",
            "train_selected_path": "data/processed/AAPL_train_selected.parquet",
            "test_selected_path": "data/processed/AAPL_test_selected.parquet",
            "selection_report_path": "data/processed/AAPL_selection_report.json",
        }
        cv_cfg = {"n_splits": 5, "pct_embargo": 0.02, "min_embargo_bars": 20}
        sel_cfg = {
            "train_end_date": "2022-12-31",
            "min_features": 20,
            "max_features": 60,
            "target_features": 40,
        }

    event_features_file = BASE_DIR / data_cfg.get(
        "event_features_path", "data/processed/AAPL_event_features.parquet"
    )
    weights_meta_file = BASE_DIR / data_cfg.get(
        "weights_meta_path", "data/processed/AAPL_weights_meta.json"
    )
    train_out = BASE_DIR / data_cfg.get(
        "train_selected_path", "data/processed/AAPL_train_selected.parquet"
    )
    test_out = BASE_DIR / data_cfg.get(
        "test_selected_path", "data/processed/AAPL_test_selected.parquet"
    )
    report_out = BASE_DIR / data_cfg.get(
        "selection_report_path", "data/processed/AAPL_selection_report.json"
    )

    if not event_features_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu Bước 6: {event_features_file}. Hãy chạy 'python step06_build_features.py' trước."
        )

    # 2. Nạp ma trận sự kiện 540+ features từ Bước 6 và tham số avgU từ Bước 5
    print(f"[1/4] Nạp ma trận đặc trưng sự kiện từ: {event_features_file.name}")
    event_dataset_df = pd.read_parquet(event_features_file)

    known_meta_cols = {
        "t1",
        "trgt",
        "side",
        "barrier_type",
        "ret",
        "bin",
        "avg_uniqueness",
        "ret_weight",
        "time_decay",
        "sample_weight",
    }
    feature_cols = [c for c in event_dataset_df.columns if c not in known_meta_cols]

    avg_u = None
    if weights_meta_file.exists():
        with open(weights_meta_file, "r", encoding="utf-8") as f:
            w_meta = json.load(f)
            avg_u = w_meta.get("avg_uniqueness_rf_max_samples")

    print(
        f"    -> Tổng sự kiện: {len(event_dataset_df)} | Tổng features đầu vào: {len(feature_cols)} | avgU={avg_u}"
    )

    # 3. Thực thi pipeline chọn lọc đặc trưng (chỉ fit trên Train <= train_end_date)
    train_end = sel_cfg.get("train_end_date", "2022-12-31")
    print(
        f"[2/4] Khóa giai đoạn OOS sau '{train_end}', lọc nhiễu, phân cụm ONC & chạy Clustered MDI/MDA/SFI trên Purged CV"
    )
    train_selected_df, test_selected_df, selected_features, report = (
        run_feature_selection_pipeline(
            event_dataset_df=event_dataset_df,
            feature_cols=feature_cols,
            sel_cfg=sel_cfg,
            cv_cfg=cv_cfg,
            max_samples_avg_u=avg_u,
        )
    )

    # 4. Kiểm định chất lượng và in báo cáo chọn lọc
    print("[3/4] Kiểm định chống rò rỉ (Zero-Leakage) & Báo cáo kết quả chọn lọc:")
    min_f = int(sel_cfg.get("min_features", 20))
    max_f = int(sel_cfg.get("max_features", 60))
    if validate_feature_selection(
        train_selected_df=train_selected_df,
        test_selected_df=test_selected_df,
        selected_features=selected_features,
        min_features=min_f,
        max_features=max_f,
    ):
        print("    -> PASS: Tập đặc trưng hợp lệ (20-60 features), không rò rỉ sang OOS 2023-2025.")

    pf = report["pre_filter_audit"]
    cl = report["clustering"]
    print("    --------------------------------------------------")
    print(
        f"    - Mẫu Train (<= {train_end}, đã purge)  : {report['num_train_samples']} sự kiện"
    )
    print(
        f"    - Mẫu Test OOS bị khóa (2023-2025)        : {report['num_locked_test_samples']} sự kiện"
    )
    print(
        f"    - Lọc sơ bộ (NaN / Const / Quasi-const)   : "
        f"loại {pf['dropped_high_nan_count']} / {pf['dropped_constant_count']} / {pf['dropped_quasi_constant_count']} "
        f"-> còn {pf['kept_after_filter']} features"
    )
    print(
        f"    - Phân cụm ONC ({cl['distance_metric']})          : "
        f"{cl['num_clusters']} cụm (Mean Silhouette = {cl['mean_silhouette']})"
    )
    print(
        f"    - Số lượng Feature giữ lại cuối cùng      : {report['selected_features_count']} features "
        f"(Mean |corr| = {report['mean_abs_corr_selected_train']})"
    )
    print("    --------------------------------------------------")
    print("    Top 10 đặc trưng được chọn hàng đầu:")
    for rank_i, row in enumerate(report["top_15_features_ranking"][:10], 1):
        print(
            f"      {rank_i:2d}. {row['feature']:<30} | Cluster {row['cluster_id']:2d} | "
            f"C-MDA={row['cluster_mda_mean']:+.4f} | C-MDI={row['cluster_mdi_mean']:.4f} | SFI={row['sfi_mean']:+.4f}"
        )

    # 5. Xuất dữ liệu Train/Test đã chọn lọc và báo cáo JSON
    print("[4/4] Xuất dữ liệu train_selected, test_selected và selection_report")
    train_out.parent.mkdir(parents=True, exist_ok=True)
    train_selected_df.to_parquet(train_out, engine="pyarrow", compression="snappy")
    test_selected_df.to_parquet(test_out, engine="pyarrow", compression="snappy")

    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[SUCCESS] Đã lưu tập Train đã lọc tại : {train_out.resolve()}")
    print(f"[SUCCESS] Đã lưu tập Test OOS tại     : {test_out.resolve()}")
    print(f"[SUCCESS] Đã lưu báo cáo chọn lọc tại : {report_out.resolve()}")

    print("=" * 60)
    print("HOÀN THÀNH BƯỚC 7 THÀNH CÔNG!")
    print("=" * 60)

    # Vẽ biểu đồ vào figures/step07/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 7")
    plot_step_7()


def plot_step_7(base_dir: Path = BASE_DIR) -> list:
    """
    Vẽ biểu đồ (Bước 7: kết quả chọn đặc trưng).

    Đọc AAPL_selection_report.json + AAPL_fracdiff_meta.json, lưu vào figures/step07/:
      - 01_dac_trung_theo_nhom.png : số đặc trưng theo nhóm, toàn bộ (trái) và được chọn (phải).
      - 02_do_on_dinh_theo_fold.png : số đặc trưng theo số fold chọn chúng trong chọn lồng.
    """
    import collections
    import json

    import matplotlib.pyplot as plt
    import numpy as np
    from src import plotting as pl

    pl.apply_style()
    paths = pl.data_paths(base_dir)
    out_dir = pl.figure_dir(base_dir, 7)
    with open(paths["selection_report_path"], "r", encoding="utf-8") as f:
        report = json.load(f)
    with open(paths["fracdiff_meta_path"], "r", encoding="utf-8") as f:
        group_all = json.load(f)["feature_counts_by_group"]
    saved = []

    # Tên nhóm hiển thị và tiền tố cột tương ứng trong src/features.py
    groups = {
        "technical": ("Kỹ thuật", "tech"),
        "fracdiff_ffd": ("FFD", "ffd"),
        "volatility": ("Độ biến động", "vol"),
        "microstructure": ("Vi cấu trúc", "micro"),
        "structural_break": ("Đứt gãy cấu trúc", "sbreak"),
        "market_context": ("Bối cảnh thị trường", "mkt"),
        "calendar_regime": ("Lịch", "cal"),
    }
    selected = report["selected_features"]
    group_sel = {k: sum(1 for c in selected if c.split("_")[0] == pre) for k, (_, pre) in groups.items()}
    keys = list(groups)[::-1]
    y = np.arange(len(keys))
    n_all = group_all.get("total_features", sum(group_all[k] for k in groups))

    # (1) Cơ cấu nhóm trước và sau khi chọn
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    a1.barh(y, [group_all[k] for k in keys], color=pl.GREY, height=0.6)
    a1.set_yticks(y)
    a1.set_yticklabels([groups[k][0] for k in keys])
    a1.set_title(f"{n_all} đặc trưng ban đầu", fontsize=9)
    for i, k in enumerate(keys):
        a1.text(group_all[k] + 3, i, str(group_all[k]), va="center", fontsize=7)
    a1.set_xlim(0, max(group_all[k] for k in keys) * 1.16)
    a2.barh(y, [group_sel[k] for k in keys], color=pl.BLUE, height=0.6)
    a2.set_title(f"{len(selected)} đặc trưng được chọn", fontsize=9)
    for i, k in enumerate(keys):
        a2.text(group_sel[k] + 0.3, i, str(group_sel[k]), va="center", fontsize=7)
    a2.set_xlim(0, max(group_sel.values()) * 1.16 + 1)
    saved.append(pl.save_fig(fig, out_dir, "01_dac_trung_theo_nhom"))

    # (2) Độ ổn định: mỗi đặc trưng được chọn ở bao nhiêu fold của Purged K-Fold
    fold_sets = report["fold_feature_sets"]
    n_folds = len(fold_sets)
    times = collections.Counter(c for fs in fold_sets for c in fs["selected_features"])
    hist = collections.Counter(times.values())
    xs = list(range(1, n_folds + 1))
    fig, ax = plt.subplots(figsize=(5, 2.3))
    ax.bar(xs, [hist.get(i, 0) for i in xs], color=pl.BLUE, width=0.6)
    for i in xs:
        ax.text(i, hist.get(i, 0) + 0.6, str(hist.get(i, 0)), ha="center", fontsize=8)
    ax.set_xlabel("Số fold chọn đặc trưng")
    ax.set_ylabel("Số đặc trưng")
    ax.set_title(f"{len(times)} đặc trưng xuất hiện ở ít nhất một fold", fontsize=9)
    saved.append(pl.save_fig(fig, out_dir, "02_do_on_dinh_theo_fold"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step07_select_features.py              -> chạy Bước 7 rồi vẽ biểu đồ
    # python step07_select_features.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_7()
    else:
        run_step_7()
