import json
from pathlib import Path
import sys
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import (
    align_event_features,
    generate_all_features,
    load_or_fetch_context_series,
    validate_features,
)


def run_step_6():
    print("=" * 60)
    print("BẮT ĐẦU BƯỚC 6: SINH ĐẶC TRƯNG ĐỊNH LƯỢNG (500+ FEATURES)")
    print("=" * 60)

    # 1. Đọc cấu hình từ configs/config.yaml
    config_path = BASE_DIR / "configs" / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            data_cfg = cfg["data"]
            feat_cfg = cfg.get("features", {})
    else:
        data_cfg = {
            "start_date": "2012-01-01",
            "end_date": "2025-12-31",
            "timezone": "America/New_York",
            "volatility_path": "data/processed/AAPL_ohlcv_volatility.parquet",
            "weights_path": "data/processed/AAPL_sample_weights.parquet",
            "features_all_path": "data/processed/AAPL_features_all.parquet",
            "event_features_path": "data/processed/AAPL_event_features.parquet",
            "fracdiff_meta_path": "data/processed/AAPL_fracdiff_meta.json",
        }
        feat_cfg = {}

    vol_file = BASE_DIR / data_cfg.get(
        "volatility_path", "data/processed/AAPL_ohlcv_volatility.parquet"
    )
    weights_file = BASE_DIR / data_cfg.get(
        "weights_path", "data/processed/AAPL_sample_weights.parquet"
    )
    features_all_out = BASE_DIR / data_cfg.get(
        "features_all_path", "data/processed/AAPL_features_all.parquet"
    )
    event_features_out = BASE_DIR / data_cfg.get(
        "event_features_path", "data/processed/AAPL_event_features.parquet"
    )
    meta_out = BASE_DIR / data_cfg.get(
        "fracdiff_meta_path", "data/processed/AAPL_fracdiff_meta.json"
    )

    if not vol_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu Bước 2: {vol_file}. Hãy chạy 'python step02_compute_volatility.py' trước."
        )
    if not weights_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu Bước 5: {weights_file}. Hãy chạy 'python step05_compute_sample_weights.py' trước."
        )

    # 2. Nạp dữ liệu thanh giá AAPL và bảng sự kiện đã gán nhãn + trọng số từ Bước 5
    print(f"[1/5] Nạp dữ liệu thanh giá từ {vol_file.name} và sự kiện từ {weights_file.name}")
    df_bars = pd.read_parquet(vol_file)
    df_weighted_events = pd.read_parquet(weights_file)
    print(
        f"    -> Đã nạp {len(df_bars)} phiên giao dịch và {len(df_weighted_events)} sự kiện t0."
    )

    # 3. Tải và đồng bộ nhân quả dữ liệu bối cảnh thị trường (SPY & ^VIX)
    mkt_cfg = feat_cfg.get("market_context", {})
    spy_ticker = mkt_cfg.get("spy_ticker", "SPY")
    vix_ticker = mkt_cfg.get("vix_ticker", "^VIX")
    spy_cache = BASE_DIR / mkt_cfg.get("spy_cache_path", "data/raw/SPY_raw.parquet")
    vix_cache = BASE_DIR / mkt_cfg.get("vix_cache_path", "data/raw/VIX_raw.parquet")

    print(f"[2/5] Tải & đồng bộ dữ liệu bối cảnh thị trường ({spy_ticker}, {vix_ticker})")
    spy_close = load_or_fetch_context_series(
        ticker=spy_ticker,
        cache_path=spy_cache,
        start_date=data_cfg.get("start_date", "2012-01-01"),
        end_date=data_cfg.get("end_date", "2025-12-31"),
        tz=data_cfg.get("timezone", "America/New_York"),
        target_index=df_bars.index,
        fallback_close=df_bars["Close"],
    )
    vix_close = load_or_fetch_context_series(
        ticker=vix_ticker,
        cache_path=vix_cache,
        start_date=data_cfg.get("start_date", "2012-01-01"),
        end_date=data_cfg.get("end_date", "2025-12-31"),
        tz=data_cfg.get("timezone", "America/New_York"),
        target_index=df_bars.index,
        fallback_close=df_bars["Close"],
    )

    # 4. Sinh toàn bộ 6 nhóm đặc trưng định lượng (500+ features)
    print("[3/5] Tính toán 6 nhóm đặc trưng (Technical, FFD, Volatility, Microstructure, SADF, Market)")
    features_all, summary_meta = generate_all_features(
        df_bars=df_bars,
        spy_close=spy_close,
        vix_close=vix_close,
        feat_cfg=feat_cfg,
    )

    group_counts = summary_meta["feature_counts_by_group"]
    print("    --------------------------------------------------")
    print(f"    - Nhóm 1 (Technical Indicators)   : {group_counts['technical']} features")
    print(f"    - Nhóm 2 (Fracdiff FFD + ADF)     : {group_counts['fracdiff_ffd']} features")
    print(f"    - Nhóm 3 (Volatility Estimators)  : {group_counts['volatility']} features")
    print(f"    - Nhóm 4 (Liquidity/Microstruct)  : {group_counts['microstructure']} features")
    print(f"    - Nhóm 5 (Structural Breaks/SADF) : {group_counts['structural_break']} features")
    print(f"    - Nhóm 6 (Market Context SPY/VIX) : {group_counts['market_context']} features")
    print(f"    - Nhóm 7 (Calendar & 52w Regime)  : {group_counts['calendar_regime']} features")
    print(f"    => TỔNG SỐ ĐẶC TRƯNG ĐƯỢC SINH    : {group_counts['total_features']} features")
    print("    --------------------------------------------------")

    # In thông tin bậc d_min tối ưu từ kiểm định ADF
    fd_calib = summary_meta["fracdiff_calibration"]
    print("    Bậc vi phân phân số d_min tối ưu (ADF p < 0.05):")
    for s_name, info in fd_calib.items():
        sel = info["selected"]
        print(
            f"      * {s_name:<15}: d* = {sel['d']:.2f} "
            f"(ADF={sel['adf_stat']}, p={sel['p_value']}, corr={sel['corr_with_original']})"
        )

    # 5. Căn chỉnh ma trận đặc trưng tại các mốc sự kiện t0 và kiểm định chất lượng
    max_warmup = int(feat_cfg.get("max_warmup_bars", 120))
    print(f"[4/5] Trích xuất ma trận đặc trưng tại các sự kiện t0 (bỏ {max_warmup} bar warmup đầu)")
    event_dataset_df = align_event_features(
        features_all=features_all,
        weighted_labels_df=df_weighted_events,
        max_warmup_bars=max_warmup,
    )

    feature_cols = list(features_all.columns)
    if validate_features(
        features_all=features_all,
        event_dataset_df=event_dataset_df,
        feature_cols=feature_cols,
        min_feature_count=500,
    ):
        print(
            f"    -> PASS: Hợp lệ {len(feature_cols)} features trên {len(event_dataset_df)} "
            f"sự kiện t0, hoàn toàn sạch NaN/Inf."
        )

    # 6. Lưu trữ kết quả ra Parquet & JSON metadata
    print("[5/5] Xuất dữ liệu features_all, event_features và fracdiff_meta")
    features_all_out.parent.mkdir(parents=True, exist_ok=True)
    features_all.to_parquet(features_all_out, engine="pyarrow", compression="snappy")
    event_dataset_df.to_parquet(event_features_out, engine="pyarrow", compression="snappy")

    summary_meta["num_valid_events"] = int(len(event_dataset_df))
    summary_meta["feature_columns"] = feature_cols
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(summary_meta, f, indent=2, ensure_ascii=False)

    print(f"[SUCCESS] Đã lưu toàn chuỗi features tại : {features_all_out.resolve()}")
    print(f"[SUCCESS] Đã lưu ma trận sự kiện X tại  : {event_features_out.resolve()}")
    print(f"[SUCCESS] Đã lưu metadata FFD tại       : {meta_out.resolve()}")

    print("=" * 60)
    print("HOÀN THÀNH BƯỚC 6 THÀNH CÔNG!")
    print("=" * 60)

    # Vẽ biểu đồ vào figures/step06/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 6")
    plot_step_6()


def plot_step_6(base_dir: Path = BASE_DIR, series: str = "log_close") -> list:
    """
    Vẽ biểu đồ (Bước 6: đặc trưng, vi phân phân số FFD).

    Đọc lịch sử dò bậc d trong AAPL_fracdiff_meta.json, lưu vào figures/step06/:
      - 01_do_bac_d_<series>.png : trái là thống kê ADF theo d so với giá trị tới hạn 5%,
                                   phải là tương quan với chuỗi gốc (mức giữ trí nhớ);
                                   đường dọc là d* nhỏ nhất đạt dừng.
    """
    import json

    import matplotlib.pyplot as plt
    import pandas as pd
    from src import plotting as pl

    pl.apply_style()
    paths = pl.data_paths(base_dir)
    out_dir = pl.figure_dir(base_dir, 6)
    with open(paths["fracdiff_meta_path"], "r", encoding="utf-8") as f:
        calib = json.load(f)["fracdiff_calibration"][series]
    hist = pd.DataFrame(calib["search_history"])
    sel = calib["selected"]
    saved = []

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.5))
    a1.plot(hist["d"], hist["adf_stat"], color=pl.BLUE, marker="o", ms=3)
    a1.axhline(sel["crit_5pct"], color=pl.ORANGE, ls="--", lw=1)
    a1.text(hist["d"].iloc[len(hist) // 2], sel["crit_5pct"] + 0.4, "Giá trị tới hạn 5%",
            fontsize=7, color=pl.TEXT_2)
    a1.axvline(sel["d"], color=pl.GREY, lw=0.8)
    a1.text(sel["d"], a1.get_ylim()[0], f" d* = {pl.vn_number(sel['d'])}", fontsize=7,
            color=pl.TEXT_2, va="bottom")
    a1.set_xlabel("Bậc d")
    a1.set_ylabel("Thống kê ADF")
    a2.plot(hist["d"], hist["corr_with_original"], color=pl.AQUA, marker="o", ms=3)
    a2.axvline(sel["d"], color=pl.GREY, lw=0.8)
    a2.set_xlabel("Bậc d")
    a2.set_ylabel("Tương quan với log giá gốc")
    saved.append(pl.save_fig(fig, out_dir, f"01_do_bac_d_{series}"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step06_build_features.py              -> chạy Bước 6 rồi vẽ biểu đồ
    # python step06_build_features.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_6()
    else:
        run_step_6()
