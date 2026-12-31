import json
from pathlib import Path
import sys
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.weights import compute_sample_weights, validate_sample_weights


def run_step_5():
    print("=" * 60)
    print("BẮT ĐẦU BƯỚC 5: CONCURRENCY & SAMPLE WEIGHTS (AFML CHƯƠNG 4)")
    print("=" * 60)

    # 1. Đọc cấu hình từ configs/config.yaml
    config_path = BASE_DIR / "configs" / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            data_cfg = cfg["data"]
            weights_cfg = cfg.get("weights", {})
    else:
        data_cfg = {
            "volatility_path": "data/processed/AAPL_ohlcv_volatility.parquet",
            "labels_path": "data/processed/AAPL_triple_barrier_labels.parquet",
            "concurrency_path": "data/processed/AAPL_concurrency.parquet",
            "weights_path": "data/processed/AAPL_sample_weights.parquet",
            "weights_meta_path": "data/processed/AAPL_weights_meta.json",
        }
        weights_cfg = {
            "time_decay_last_w": 0.5,
            "normalize_weights": True,
            "min_weight": 1e-8,
        }

    vol_file = BASE_DIR / data_cfg.get(
        "volatility_path", "data/processed/AAPL_ohlcv_volatility.parquet"
    )
    labels_file = BASE_DIR / data_cfg.get(
        "labels_path", "data/processed/AAPL_triple_barrier_labels.parquet"
    )
    concurrency_out = BASE_DIR / data_cfg.get(
        "concurrency_path", "data/processed/AAPL_concurrency.parquet"
    )
    weights_out = BASE_DIR / data_cfg.get(
        "weights_path", "data/processed/AAPL_sample_weights.parquet"
    )
    meta_out = BASE_DIR / data_cfg.get(
        "weights_meta_path", "data/processed/AAPL_weights_meta.json"
    )

    if not vol_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu Bước 2: {vol_file}. Hãy chạy 'python step02_compute_volatility.py' trước."
        )
    if not labels_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu Bước 4: {labels_file}. Hãy chạy 'python step04_label_triple_barrier.py' trước."
        )

    # 2. Tải dữ liệu thanh giá liên tục và bảng nhãn Triple-Barrier [t0, t1]
    print(f"[1/4] Đọc chuỗi giá từ {vol_file.name} và nhãn từ {labels_file.name}")
    df_bars = pd.read_parquet(vol_file)
    df_labels = pd.read_parquet(labels_file)
    print(f"    -> Đã nạp {len(df_bars)} thanh giá và {len(df_labels)} nhãn sự kiện.")

    # 3. Tính Concurrency, Average Uniqueness, Return Attribution & Time Decay
    clf_last_w = float(weights_cfg.get("time_decay_last_w", 0.5))
    normalize = bool(weights_cfg.get("normalize_weights", True))
    min_weight = float(weights_cfg.get("min_weight", 1e-8))

    print(
        f"[2/4] Tính Concurrency & Sample Weights (clf_last_w={clf_last_w}, normalize={normalize})"
    )
    weighted_df, num_co_events, stats = compute_sample_weights(
        close=df_bars["Close"],
        labels_df=df_labels,
        clf_last_w=clf_last_w,
        normalize=normalize,
        min_weight=min_weight,
    )

    # 4. Kiểm định chất lượng trọng số & in báo cáo chẩn đoán
    print("[3/4] Kiểm định chất lượng trọng số mẫu (Sanity Check):")
    if validate_sample_weights(weighted_df, num_co_events):
        print("    -> PASS: Trọng số hợp lệ, không có NaN/Inf và bảo toàn tính đơn điệu.")

    print("    --------------------------------------------------")
    print(f"    - Tổng số mẫu huấn luyện (N)               : {stats['num_samples']}")
    print(
        f"    - Average Uniqueness (avgU -> RF max_samples): {stats['avg_uniqueness_rf_max_samples']}"
    )
    print(
        f"    - Uniqueness nhỏ nhất / lớn nhất           : {stats['min_uniqueness']} / {stats['max_uniqueness']}"
    )
    print(
        f"    - Concurrency TB / Tối đa trên phiên       : "
        f"{stats['mean_concurrency_active_bars']} / {stats['max_concurrency']} sự kiện"
    )
    print(
        f"    - Kích thước mẫu hiệu dụng (Kish ESS)      : "
        f"{stats['effective_sample_size_ess']} ({stats['ess_ratio_pct']}%)"
    )
    print(
        f"    - Trọng số mẫu nhỏ nhất / lớn nhất         : "
        f"{stats['min_sample_weight']} / {stats['max_sample_weight']}"
    )
    print("    --------------------------------------------------")

    # 5. Xuất kết quả ra Parquet & JSON metadata (lưu avgU cho Bước 8)
    print("[4/4] Xuất dữ liệu trọng số mẫu, chuỗi concurrency và metadata")
    weights_out.parent.mkdir(parents=True, exist_ok=True)
    weighted_df.to_parquet(weights_out, engine="pyarrow", compression="snappy")

    concurrency_df = num_co_events.to_frame()
    concurrency_df.to_parquet(concurrency_out, engine="pyarrow", compression="snappy")

    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"[SUCCESS] Đã lưu bảng trọng số tại     : {weights_out.resolve()}")
    print(f"[SUCCESS] Đã lưu chuỗi concurrency tại : {concurrency_out.resolve()}")
    print(f"[SUCCESS] Đã lưu metadata (avgU) tại   : {meta_out.resolve()}")

    print("=" * 60)
    print("HOÀN THÀNH BƯỚC 5 THÀNH CÔNG!")
    print("=" * 60)

    # Vẽ biểu đồ vào figures/step05/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 5...")
    plot_step_5()


def plot_step_5(base_dir: Path = BASE_DIR, weight_axis_cap: float = 6.0) -> list:
    """
    Vẽ biểu đồ (Bước 5: concurrency và trọng số mẫu).

    Đọc AAPL_concurrency.parquet + AAPL_sample_weights.parquet, lưu vào figures/step05/:
      - 01_dong_thoi_va_do_duy_nhat.png : trái là phân phối số nhãn đồng thời c_t theo phiên,
                                          phải là phân phối độ duy nhất trung bình của nhãn.
      - 02_trong_so_theo_thoi_gian.png  : trọng số cuối từng nhãn và hệ số suy giảm thời gian
                                          (trục y cắt ở weight_axis_cap để thấy phần lớn điểm).
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    from src import plotting as pl

    pl.apply_style()
    paths = pl.data_paths(base_dir)
    out_dir = pl.figure_dir(base_dir, 5)
    conc = pd.read_parquet(paths["concurrency_path"])["num_concurrent_events"]
    weights = pl.read_parquet_utc(paths["weights_path"])
    saved = []

    # (1) Số nhãn đồng thời và độ duy nhất trung bình
    mean_u = weights["avg_uniqueness"].mean()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.5))
    dist = conc.value_counts().sort_index()
    a1.bar(dist.index, dist.values, color=pl.BLUE, width=0.7)
    a1.set_xlabel("Số nhãn đồng thời c_t")
    a1.set_ylabel("Số phiên")
    a2.hist(weights["avg_uniqueness"], bins=20, color=pl.AQUA, edgecolor="white")
    a2.axvline(mean_u, color=pl.TEXT, ls="--", lw=1)
    a2.text(mean_u + 0.01, a2.get_ylim()[1] * 0.9, f"TB {pl.vn_number(mean_u, 3)}", fontsize=8)
    a2.set_xlabel("Độ duy nhất trung bình ū")
    a2.set_ylabel("Số nhãn")
    saved.append(pl.save_fig(fig, out_dir, "01_dong_thoi_va_do_duy_nhat"))

    # (2) Trọng số cuối = ū × |lợi suất quy về| × hệ số suy giảm, chuẩn hóa tổng = số mẫu
    n_above = int((weights["sample_weight"] > weight_axis_cap).sum())
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.scatter(weights.index, weights["sample_weight"], s=5, color=pl.BLUE, alpha=0.5, lw=0)
    ax.plot(weights.index, weights["time_decay"], color=pl.ORANGE, lw=1.5, label="Hệ số suy giảm d")
    ax.scatter([], [], s=8, color=pl.BLUE,
               label=f"Trọng số cuối của từng nhãn (trục cắt ở {weight_axis_cap:g}, {n_above} điểm vượt)")
    ax.set_ylim(0, weight_axis_cap)
    ax.set_ylabel("Trọng số")
    ax.legend(loc="upper left", ncol=2)
    saved.append(pl.save_fig(fig, out_dir, "02_trong_so_theo_thoi_gian"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step05_compute_sample_weights.py              -> chạy Bước 5 rồi vẽ biểu đồ
    # python step05_compute_sample_weights.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_5()
    else:
        run_step_5()
