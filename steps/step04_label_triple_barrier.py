from pathlib import Path
import sys
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.labeling import (
    add_vertical_barrier,
    evaluate_triple_barrier_labels,
    get_bins,
    get_events,
)


def run_step_4():
    print("=" * 60)
    print("BẮT ĐẦU BƯỚC 4: GÁN NHÃN TRIPLE-BARRIER (AFML CHƯƠNG 3)")
    print("=" * 60)

    # 1. Đọc cấu hình từ configs/config.yaml
    config_path = BASE_DIR / "configs" / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            data_cfg = cfg["data"]
            tb_cfg = cfg.get("triple_barrier", {})
    else:
        data_cfg = {
            "volatility_path": "data/processed/AAPL_ohlcv_volatility.parquet",
            "events_path": "data/processed/AAPL_cusum_events.parquet",
            "labels_path": "data/processed/AAPL_triple_barrier_labels.parquet",
        }
        tb_cfg = {
            "vol_col": "vol_yang_zhang",
            "pt_mult": 2.0,
            "sl_mult": 1.0,
            "vertical_days": 20,
            "min_ret": 1e-5,
            "vertical_barrier_zero": True,
            "timeout_warn_threshold": 0.50,
        }

    vol_file = BASE_DIR / data_cfg.get(
        "volatility_path", "data/processed/AAPL_ohlcv_volatility.parquet"
    )
    events_file = BASE_DIR / data_cfg.get(
        "events_path", "data/processed/AAPL_cusum_events.parquet"
    )
    output_file = BASE_DIR / data_cfg.get(
        "labels_path", "data/processed/AAPL_triple_barrier_labels.parquet"
    )

    if not vol_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu Bước 2: {vol_file}. Hãy chạy 'python step02_compute_volatility.py' trước."
        )
    if not events_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu Bước 3: {events_file}. Hãy chạy 'python step03_sample_cusum_events.py' trước."
        )

    # 2. Tải dữ liệu giá + volatility và tập sự kiện CUSUM t0
    print(f"[1/5] Đọc dữ liệu giá từ {vol_file.name} và sự kiện từ {events_file.name}")
    df_bars = pd.read_parquet(vol_file)
    df_events_in = pd.read_parquet(events_file)

    vol_col = tb_cfg.get("vol_col", "vol_yang_zhang")
    if vol_col not in df_bars.columns:
        raise KeyError(f"Không tìm thấy cột '{vol_col}' trong {vol_file.name}.")

    t_events = pd.DatetimeIndex(df_events_in.index, name="t0")
    print(f"    -> Tổng số sự kiện CUSUM đầu vào: {len(t_events)}")

    # 3. Dựng đường rào dọc: vertical = t0 + 20 ngày giao dịch
    vertical_days = int(tb_cfg.get("vertical_days", 20))
    print(f"[2/5] Thiết lập đường rào dọc (Vertical Barrier = t0 + {vertical_days} ngày giao dịch)")
    t1_vertical = add_vertical_barrier(
        close_index=df_bars.index,
        t_events=t_events,
        num_trading_days=vertical_days,
    )
    dropped_tail = int(t1_vertical.isna().sum())
    if dropped_tail > 0:
        print(
            f"    -> Loại bỏ {dropped_tail} sự kiện ở cuối chuỗi chưa đủ {vertical_days} phiên quan sát."
        )

    # 4. Tìm thời điểm chạm rào đầu tiên t1 (PT = pt_mult * σ, SL = sl_mult * σ)
    pt_mult = float(tb_cfg.get("pt_mult", 2.0))
    sl_mult = float(tb_cfg.get("sl_mult", 1.0))
    min_ret = float(tb_cfg.get("min_ret", 1e-5))
    vert_zero = bool(tb_cfg.get("vertical_barrier_zero", True))

    print(
        f"[3/5] Tìm thời điểm chạm rào đầu tiên t1 (PT={pt_mult}*σ, SL={sl_mult}*σ, Tỷ lệ {pt_mult}:{sl_mult})"
    )
    # Chưa có side từ Primary Model -> side=None -> nhãn {-1, 0, 1}
    events_tb = get_events(
        close=df_bars["Close"],
        t_events=t_events,
        pt_sl=[pt_mult, sl_mult],
        trgt=df_bars[vol_col],
        min_ret=min_ret,
        t1=t1_vertical,
        side=None,
        ohlc=df_bars[["Open", "High", "Low", "Close"]],
        execution=str(tb_cfg.get("execution", "close")),
    )

    labels_df = get_bins(
        events=events_tb,
        close=df_bars["Close"],
        vertical_barrier_zero=vert_zero,
    )

    # 5. Kiểm tra phân phối nhãn & chẩn đoán độ rộng barrier
    print("[4/5] Kiểm tra phân phối nhãn & thời gian chạm rào (Sanity Check):")
    warn_thresh = float(tb_cfg.get("timeout_warn_threshold", 0.50))
    stats = evaluate_triple_barrier_labels(
        labels_df=labels_df,
        close_index=df_bars.index,
        timeout_warn_threshold=warn_thresh,
    )

    print("    --------------------------------------------------")
    print(f"    - Tổng số mẫu đã gán nhãn hợp lệ  : {stats['total_labeled_events']}")
    print(f"    - Phân phối nhãn (Counts)         : {stats['class_counts']}")
    print(f"    - Phân phối nhãn (%)              : {stats['class_pcts']}")
    print(
        f"    - Chi tiết chạm rào (PT / SL / TO): "
        f"{stats['pt_hits']} PT | {stats['sl_hits']} SL | {stats['vertical_timeouts']} Timeout ({stats['timeout_pct']}%)"
    )
    print(
        f"    - Thời gian nắm giữ TB / Trung vị : "
        f"{stats['avg_holding_bars']} / {stats['median_holding_bars']} phiên giao dịch"
    )
    print("    --------------------------------------------------")

    if stats["is_barrier_too_wide"]:
        print(
            f"    [CẢNH BÁO] Tỷ lệ chạm rào dọc (timeout = {stats['timeout_pct']}%) vượt ngưỡng "
            f"{warn_thresh * 100:.0f}%. Đường rào PT/SL có thể đang quá rộng — hãy cân nhắc giảm "
            f"'pt_mult'/'sl_mult' hoặc tăng 'vertical_days' trong configs/config.yaml."
        )

    # 6. Lưu kết quả ra file Parquet (bao gồm t0 index, t1, trgt, barrier_type, ret, bin)
    print("[5/5] Xuất kết quả gán nhãn Triple-Barrier ra file Parquet...")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    labels_df.to_parquet(output_file, engine="pyarrow", compression="snappy")
    print(f"[SUCCESS] Đã lưu {len(labels_df)} nhãn tại: {output_file.resolve()}")

    print("=" * 60)
    print("HOÀN THÀNH BƯỚC 4 THÀNH CÔNG!")
    print("=" * 60)

    # Vẽ biểu đồ vào figures/step04/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 4")
    plot_step_4()


def plot_step_4(base_dir: Path = BASE_DIR) -> list:
    """
    Vẽ biểu đồ (Bước 4: nhãn Triple-Barrier).

    Đọc AAPL_triple_barrier_labels.parquet, lưu vào figures/step04/:
      - 01_nhan_theo_nam.png : số nhãn chốt lời (+1) và cắt lỗ (-1) theo năm
                               (nhãn hết hạn 0 rất ít nên không vẽ).
      - 02_thoi_gian_giu_lenh.png : phân phối số phiên từ t0 đến t1 (gộp >= 15).
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    from src import plotting as pl

    pl.apply_style()
    paths = pl.data_paths(base_dir)
    out_dir = pl.figure_dir(base_dir, 4)
    labels_raw = pd.read_parquet(paths["labels_path"])
    bars = pd.read_parquet(paths["volatility_path"]).index  # trục phiên giao dịch gốc
    labels = labels_raw.copy()
    labels.index = pl.to_utc_date(labels.index)
    saved = []

    # (1) Nhãn theo năm
    counts = pd.crosstab(labels.index.year, labels["bin"])
    x = counts.index.to_numpy()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.bar(x - 0.18, counts.get(1, 0), 0.34, color=pl.BLUE, label=f"Chốt lời (+1): {int(counts.get(1, 0).sum())}")
    ax.bar(x + 0.18, counts.get(-1, 0), 0.34, color=pl.ORANGE, label=f"Cắt lỗ (−1): {int(counts.get(-1, 0).sum())}")
    ax.set_xticks(x)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylim(0, counts.to_numpy().max() * 1.3)
    ax.set_ylabel("Số nhãn")
    ax.legend(loc="upper left", ncol=2)
    saved.append(pl.save_fig(fig, out_dir, "01_nhan_theo_nam"))

    # (2) Thời gian giữ lệnh tính bằng số phiên giữa vị trí t1 và t0 trên trục phiên
    hold = pd.Series(bars.get_indexer(labels_raw["t1"]) - bars.get_indexer(labels_raw.index))
    dist = hold.clip(upper=15).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.bar(dist.index, dist.values, color=pl.BLUE, width=0.75)
    ax.set_xticks(range(1, 16))
    ax.set_xticklabels([str(i) for i in range(1, 15)] + ["≥15"])
    ax.text(0.98, 0.9, f"Trung bình {pl.vn_number(hold.mean())} phiên, trung vị {hold.median():.0f}",
            transform=ax.transAxes, ha="right", fontsize=8, color=pl.TEXT_2)
    ax.set_xlabel("Số phiên từ t0 đến t1")
    ax.set_ylabel("Số nhãn")
    saved.append(pl.save_fig(fig, out_dir, "02_thoi_gian_giu_lenh"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step04_label_triple_barrier.py              -> chạy Bước 4 rồi vẽ biểu đồ
    # python step04_label_triple_barrier.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_4()
    else:
        run_step_4()
