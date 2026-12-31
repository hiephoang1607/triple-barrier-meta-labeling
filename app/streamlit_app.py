"""
Dashboard Streamlit của TBL: triple-barrier, meta-labeling, CPCV/PBO, 30 mã Dow Jones và đặt size.

Mở file này rồi bấm Run, trình duyệt sẽ tự mở. Hoặc chạy từ thư mục TBL: streamlit run app/streamlit_app.py
App chỉ đọc kết quả đã lưu, không huấn luyện lại và không vẽ dữ liệu 2023-2025.
"""
import json
import subprocess
import sys
from itertools import combinations
from math import comb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    import plotly.graph_objects as go
    import streamlit as st
    from plotly.subplots import make_subplots
    from streamlit.runtime.scriptrunner import get_script_run_ctx
except ImportError as error:
    sys.exit(f"Thiếu thư viện {error.name}. Chạy lệnh này trong Terminal rồi bấm Run lại:\n"
             f'"{sys.executable}" -m pip install "streamlit>=1.50" plotly')

# Bấm Run trong VS Code: tự mở lại chính file này bằng Streamlit
if get_script_run_ctx(suppress_warning=True) is None:
    print("Đang mở dashboard trong trình duyệt. Muốn tắt, bấm Ctrl + C trong cửa sổ này.")
    try:
        code = subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
                               "--server.address=localhost", "--server.showEmailPrompt=false", "--browser.gatherUsageStats=false"]).returncode
    except KeyboardInterrupt:
        code = 0
    sys.exit(code)

import numpy as np
import pandas as pd

from src.backtest import compute_buy_and_hold_series, run_event_driven_backtest
from src.cpcv_backtest import build_backtest_config, dev_bars
from src.cpcv_runner import load_config
from src.cscv_pipeline import confidence_size
from src.labeling import add_vertical_barrier, get_bins, get_events
from src.models import compute_bet_size_from_prob
from src.sizing_backtest import METHOD_LABELS as SIZING_LABELS

st.set_page_config(page_title="TBL Quant Research Dashboard", page_icon="🎯", layout="wide", initial_sidebar_state="expanded")


# MÀU, TÊN VÀ ĐỊNH DẠNG DÙNG CHUNG

MAIN_COLOR, SECOND_COLOR, THIRD_COLOR, REF_COLOR = "#257DE0", "#F47230", "#00B894", "#8C8C8C"
BAND_COLOR = "rgba(37,125,224,0.18)"
LABEL_NAMES = {-1: "-1 Cắt lỗ", 0: "0 Hết hạn", 1: "+1 Chốt lời"}
LABEL_COLORS = {-1: "#EF5350", 0: "#FFA726", 1: "#66BB6A"}
BARRIER_NAMES = {"pt": "Chốt lời", "sl": "Cắt lỗ", "vertical": "Hết hạn"}
TOP_LEGEND = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
VIEW_NAMES = {"risk": "Cùng mức rủi ro", "exposure": "Cùng lượng vốn", "raw": "PnL thô"}
METHOD_LABELS = {k: v.replace("0,5", "0.5") for k, v in SIZING_LABELS.items()}
MODEL_NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "ensemble": "Ensemble"}

# Cấu hình của Bước 35-37 có kết quả riêng cho từng mã: mã cấu hình -> (tên, file)
TICKER_CONFIGS = {
    "tbl_cu": ("TBL cũ", "step35/side_labels_paths.csv"),
    "b2_both": ("Bước 35: rào 2/1, mua và bán", "step35/side_labels_paths.csv"),
    "b2_long": ("Bước 35: rào 2/1, chỉ mua", "step35/side_labels_paths.csv"),
    "b3_both": ("Bước 35: rào 3/1.5, mua và bán (được chọn)", "step35/side_labels_paths.csv"),
    "b3_long": ("Bước 35: rào 3/1.5, chỉ mua", "step35/side_labels_paths.csv"),
    "pooled_base": ("Bước 36: học chung 30 mã", "step36/pooled_paths.csv"),
    "pooled_cross": ("Bước 36: học chung, thêm hạng trong rổ (được chọn)", "step36/pooled_paths.csv"),
    "fold_mean": ("Bước 37: ngưỡng trung bình các fold", "step37/calibration_paths.csv"),
    "platt": ("Bước 37: hiệu chỉnh Platt", "step37/calibration_paths.csv"),
    "isotonic": ("Bước 37: hiệu chỉnh isotonic", "step37/calibration_paths.csv"),
}
PORTFOLIO_CONFIGS = {
    "risk_brake": "Bước 38: size theo volatility, có phanh (bản cuối)",
    "risk_no_brake": "Bước 38: size theo volatility, không phanh",
    "equal_brake": "Bước 38: size bằng nhau, có phanh",
    "equal_no_brake": "Bước 38: size bằng nhau, không phanh",
    "prob_brake": "Bước 38: size theo xác suất, có phanh",
    "prob_no_brake": "Bước 38: size theo xác suất, không phanh",
    "prob_risk_brake": "Bước 38: xác suất và volatility, có phanh",
    "prob_risk_no_brake": "Bước 38: xác suất và volatility, không phanh",
}
CONFIG_NAMES = {**{k: v[0] for k, v in TICKER_CONFIGS.items()}, **PORTFOLIO_CONFIGS}

CFG = load_config()
P_DIR = BASE_DIR / "data" / "processed"
OOS_START = pd.Timestamp(CFG["cv"]["oos_start_date"])
CAPITAL = float(CFG["backtest"]["initial_capital"])
ANN = float(CFG["backtest"]["annualization_factor"])
VOL_COL = str(CFG["triple_barrier"]["vol_col"])


def sessions(index) -> pd.DatetimeIndex:
    """Ngày phiên. TBL lưu 00:00 UTC, xem theo giờ New York sẽ lùi về ngày hôm trước."""
    index = pd.DatetimeIndex(index)
    return (index.tz_convert("UTC").tz_localize(None) if index.tz is not None else index).normalize()


# ĐỌC KẾT QUẢ ĐÃ LƯU (ST.CACHE_DATA)

def _stamp(name: str) -> int:
    """Thời gian sửa file: đổi khi chạy lại bước tương ứng, để cache tự làm mới."""
    path = P_DIR / name
    if not path.exists():
        st.error(f"⚠️ Không tìm thấy `data/processed/{name}`. Hãy giải nén lại TBL_day_du.zip, "
                 "hoặc chạy lại bước tạo ra file này (xem README.md).")
        st.stop()
    return path.stat().st_mtime_ns


@st.cache_data
def _read(name: str, stamp: int):
    path = P_DIR / name
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return pd.read_csv(path, encoding="utf-8-sig") if path.suffix == ".csv" else pd.read_parquet(path)


def read(name: str):
    return _read(name, _stamp(name))


def latest_run(kind: str, file: str) -> str:
    """Thư mục 36 path mới nhất của Bước 15 (cpcv) hoặc Bước 17 (cscv)."""
    found = sorted((P_DIR / kind).glob(f"reduced_*/{file}"), key=lambda p: p.stat().st_mtime)
    if not found:
        st.error(f"⚠️ Chưa có `{file}` trong `data/processed/{kind}`. Hãy chạy Bước 15 và Bước 17.")
        st.stop()
    return found[-1].relative_to(P_DIR).as_posix()


def aapl_bars() -> pd.DataFrame:
    """Giá AAPL trước 2023, giữ nguyên index gốc để dùng được với các hàm trong src."""
    return dev_bars(read("AAPL_ohlcv_volatility.parquet"), CFG)


@st.cache_data
def compute_labels(pt: float, sl: float, days: int, stamp: int) -> pd.DataFrame:
    """Gán lại nhãn triple-barrier bằng đúng hàm của Bước 4, chỉ dùng giá trước 2023."""
    bars, tb = aapl_bars(), CFG["triple_barrier"]
    t0 = read("AAPL_cusum_events.parquet").index
    t0 = t0[t0.isin(bars.index)]
    events = get_events(bars["Close"], t0, [pt, sl], bars[VOL_COL], min_ret=float(tb["min_ret"]),
                        t1=add_vertical_barrier(bars.index, t0, days), ohlc=bars, execution=str(tb["execution"]))
    return get_bins(events, bars["Close"]).join(events[["entry_price", "exit_price"]])


@st.cache_data(show_spinner="Đang mô phỏng 36 path từ tín hiệu đã lưu...")
def backtest_paths(name: str, stamp: int, price_stamp: int):
    """Vốn theo ngày của 36 path, danh sách lệnh, và mua và giữ. Bộ mô phỏng của Bước 16."""
    signals, bars, config = read(name), aapl_bars(), build_backtest_config(CFG)
    equity, trades = {}, []
    for pid, path in signals.groupby("path_id"):
        daily, trade = run_event_driven_backtest(bars, path, config, vol_col=VOL_COL)
        equity[int(pid)] = daily["equity"]
        trades.append(trade.assign(path_id=int(pid)))
    hold = compute_buy_and_hold_series(bars, config)["bh_equity"]
    equity = pd.DataFrame(equity)
    equity.index = hold.index = sessions(equity.index)
    return equity, pd.concat(trades, ignore_index=True), hold


def portfolio_returns(config: str) -> pd.DataFrame:
    """Lợi suất ngày của danh mục 30 mã, mỗi cột một path."""
    if config == "tbl_cu":
        frame = read("improve/step35/old_tbl_portfolio_returns.parquet")
    else:
        step = 38 if config in PORTFOLIO_CONFIGS else int(TICKER_CONFIGS[config][1][4:6])
        frame = read(f"improve/trials/step{step}_returns.parquet")
    frame = frame[[c for c in frame.columns if c.rsplit("|", 1)[0] == config]]
    return frame.set_axis(sessions(frame.index)).set_axis([int(c.rsplit("|", 1)[1]) for c in frame.columns], axis=1)


def sharpe(returns: pd.DataFrame) -> pd.Series:
    return returns.mean() / returns.std() * np.sqrt(ANN)


def max_drawdown(equity):
    return (1 - equity / equity.cummax()).max()


# BIỂU ĐỒ DÙNG CHUNG

def add_band(fig: go.Figure, frame: pd.DataFrame, name: str, color: str = MAIN_COLOR, band: str | None = BAND_COLOR,
             low: float = 0.0, high: float = 1.0) -> None:
    """Đường trung vị của các path và vùng từ phân vị low đến high."""
    if band:
        fig.add_trace(go.Scatter(x=frame.index, y=frame.quantile(high, axis=1), line=dict(width=0), showlegend=False, hoverinfo="skip"))
        label = "thấp nhất đến cao nhất" if (low, high) == (0, 1) else f"phân vị {low:.0%} đến {high:.0%}"
        fig.add_trace(go.Scatter(x=frame.index, y=frame.quantile(low, axis=1), line=dict(width=0), fill="tonexty",
                                 fillcolor=band, name=f"Các path, {label}", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=frame.index, y=frame.median(axis=1), name=name, line=dict(color=color, width=2)))


def style_equity(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(title=title, yaxis_title="Vốn ($)", hovermode="x unified", legend=TOP_LEGEND, margin_t=100)
    fig.update_yaxes(tickformat=",.0f")
    return fig


def add_range(fig: go.Figure, y, low, mid, high, name: str, range_name: str, digits: str = ".2f") -> None:
    """Chấm là giá trị chính, thanh ngang là khoảng từ thấp đến cao."""
    mid, low, high = (np.asarray(v, dtype=float) for v in (mid, low, high))
    fig.add_trace(go.Scatter(
        x=mid, y=y, mode="markers", name=f"{name} (thanh: {range_name})", marker=dict(size=10, color=MAIN_COLOR),
        error_x=dict(type="data", symmetric=False, array=high - mid, arrayminus=mid - low, color="#9CC6F5", thickness=4, width=0),
        customdata=np.column_stack([low, high]),
        hovertemplate=f"%{{y}}: %{{x:{digits}}} (%{{customdata[0]:{digits}}} đến %{{customdata[1]:{digits}}})<extra></extra>"
    ))


def fig_journey(journey: pd.DataFrame, buy_hold: float) -> go.Figure:
    names = ["TBL cũ", "Bước 35: nhãn riêng từng chiều", "Bước 36: học chung 30 mã", "Bước 37: ngưỡng và hiệu chỉnh", "Bước 38: size cấp danh mục"]
    df = journey.assign(label=names).iloc[::-1]
    fig = go.Figure()
    add_range(fig, df["label"], df["ci_low"], df["sharpe"], df["ci_high"], "Sharpe sau phí", "khoảng tin cậy 95%")
    fig.add_trace(go.Scatter(x=df["appraisal_ratio"], y=df["label"], mode="markers", name="Appraisal ratio (đã trừ thị trường)",
                             marker=dict(size=10, symbol="diamond", color=SECOND_COLOR), hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.add_vline(x=0, line_color=REF_COLOR, line_width=1)
    fig.add_vline(x=buy_hold, line_dash="dash", line_color=REF_COLOR, annotation_text=f"Mua và giữ: {buy_hold:.2f}")
    fig.update_layout(xaxis_title="Sharpe hoặc appraisal ratio", legend=TOP_LEGEND, height=420, margin_t=80)
    return fig


def fig_events(bars: pd.DataFrame, labels: pd.DataFrame) -> go.Figure:
    """Giá AAPL và các sự kiện CUSUM, tô theo nhãn."""
    fig = go.Figure(go.Scatter(x=sessions(bars.index), y=bars["Close"], name="AAPL đóng cửa", line=dict(color=REF_COLOR, width=1.3)))
    close = bars["Close"].reindex(labels.index)
    for code, name in LABEL_NAMES.items():
        mask = labels["bin"] == code
        fig.add_trace(go.Scatter(x=sessions(labels.index[mask]), y=close[mask], mode="markers", name=name,
                                 marker=dict(size=6, color=LABEL_COLORS[code])))
    fig.update_yaxes(type="log", title_text="Giá ($, thang log)", tickvals=[10, 20, 50, 100, 200])
    fig.update_layout(title="Sự kiện CUSUM và nhãn theo rào đang chọn", legend=TOP_LEGEND)
    return fig


def fig_barrier(bars: pd.DataFrame, event: pd.Series, pt: float, sl: float, days: int) -> go.Figure:
    """Ba rào của một sự kiện, vẽ trên nến ngày."""
    start = bars.index.get_loc(event.name)
    view = bars.iloc[max(0, start - 10): start + days + 4]
    dates = sessions(view.index)
    entry, exit_ = sessions(bars.index[[start + 1]])[0], sessions([event["t1"]])[0]
    last = sessions(bars.index[[start + days]])[0]
    fig = go.Figure(go.Candlestick(x=dates, open=view["Open"], high=view["High"], low=view["Low"], close=view["Close"], name="AAPL",
                                   increasing_line_color="#66BB6A", decreasing_line_color="#EF5350", showlegend=False))
    price = event["entry_price"]
    levels = ((price * (1 + pt * event["trgt"]), f"Chốt lời +{pt:g}σ", LABEL_COLORS[1]),
              (price, "Giá vào lệnh", REF_COLOR),
              (price * (1 - sl * event["trgt"]), f"Cắt lỗ -{sl:g}σ", LABEL_COLORS[-1]))
    for y, name, color in levels:
        fig.add_trace(go.Scatter(x=[entry, last], y=[y, y], mode="lines", name=name, line=dict(color=color, width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=[last, last], y=[levels[2][0], levels[0][0]], mode="lines", name=f"Hết hạn {days} phiên",
                             line=dict(color=LABEL_COLORS[0], width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=[exit_], y=[event["exit_price"]], mode="markers", name="Thoát lệnh",
                             marker=dict(size=14, symbol="x", color=MAIN_COLOR)))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], rangeslider_visible=False)
    fig.update_layout(yaxis_title="Giá ($)", legend=TOP_LEGEND, height=480)
    return fig


def fig_labels_by_year(labels: pd.DataFrame) -> go.Figure:
    counts = pd.crosstab(sessions(labels.index).year, labels["bin"].to_numpy()).reindex(columns=[-1, 0, 1], fill_value=0)
    share = counts.div(counts.sum(axis=1), axis=0)
    years = [f"{year}<br>n={n}" for year, n in counts.sum(axis=1).items()]
    fig = go.Figure([go.Bar(x=years, y=share[c], name=LABEL_NAMES[c], marker_color=LABEL_COLORS[c], text=share[c],
                            texttemplate="%{text:.0%}", textposition="inside", textangle=0) for c in (-1, 0, 1)])
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    fig.update_layout(title="Tỷ lệ nhãn theo năm (n: số sự kiện)", barmode="stack", legend=TOP_LEGEND)
    return fig


def fig_histogram(values: pd.Series, title: str, x_title: str, lines: dict, bins: int = 14) -> go.Figure:
    count, edges = np.histogram(values, bins=bins)
    top = count.max()
    fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=count, width=np.diff(edges) * 0.94, marker_color=MAIN_COLOR,
                           customdata=np.column_stack([edges[:-1], edges[1:]]),
                           hovertemplate="%{customdata[0]:.2f} đến %{customdata[1]:.2f}: %{y} path<extra></extra>"))
    for i, (name, (x, color)) in enumerate(lines.items()):
        fig.add_vline(x=x, line_dash="dash", line_color=color, line_width=2)
        fig.add_annotation(x=x, y=top * (1.45 - 0.13 * i), text=f"{name}: {x:.2f}", showarrow=False,
                           xanchor="right" if i == 1 else "left", xshift=-5 if i == 1 else 5)
    fig.update_yaxes(range=[0, top * 1.5], title_text="Số path")
    fig.update_layout(title=title, xaxis_title=x_title, showlegend=False)
    return fig


def fig_cpcv_grid(n: int, k: int, path_id: int) -> go.Figure:
    """Mỗi cột là một lần chia; ô cam là phần test ghép thành path đang chọn."""
    splits = list(combinations(range(n), k))
    grid, seen = np.zeros((n, len(splits))), [0] * n
    for col, groups in enumerate(splits):
        for g in groups:
            grid[g, col] = 2 if seen[g] == path_id else 1
            seen[g] += 1
    names = np.array(["Train", "Test", f"Test, thuộc path {path_id}"])
    fig = go.Figure(go.Heatmap(
        z=grid, x=list(range(len(splits))), y=[f"Nhóm {g}" for g in range(n)], customdata=names[grid.astype(int)],
        colorscale=[[0, "#E3E6EA"], [1 / 3, "#E3E6EA"], [1 / 3, MAIN_COLOR], [2 / 3, MAIN_COLOR], [2 / 3, SECOND_COLOR], [1, SECOND_COLOR]],
        zmin=0, zmax=2, xgap=1 if len(splits) <= 150 else 0, ygap=2,
        colorbar=dict(tickvals=[1 / 3, 1, 5 / 3], ticktext=["Train", "Test", f"Path {path_id}"]),
        hovertemplate="Lần chia %{x}, %{y}: %{customdata}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(xaxis_title="Lần chia", height=120 + 34 * n)
    return fig


def fig_tickers(table: pd.DataFrame, hold: pd.Series) -> go.Figure:
    df = table.sort_values("median")
    fig = go.Figure()
    add_range(fig, df.index, df["min"], df["median"], df["max"], "Sharpe trung vị 5 path", "thấp nhất đến cao nhất")
    fig.add_trace(go.Scatter(x=hold.reindex(df.index), y=df.index, mode="markers", name="Mua và giữ mã đó",
                             marker=dict(size=9, symbol="diamond-open", color=SECOND_COLOR, line_width=2),
                             hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    fig.add_vline(x=0, line_color=REF_COLOR, line_width=1)
    fig.update_yaxes(type="category", dtick=1)
    fig.update_layout(xaxis_title="Sharpe sau phí", legend=TOP_LEGEND, height=820, margin_t=60)
    return fig


# SIDEBAR

st.sidebar.title("🎯 TBL Quantitative Dashboard")
st.sidebar.markdown("**Triple-Barrier, Meta-Labeling, CPCV & Bet Sizing**")
menu = st.sidebar.radio("Chọn Module Khảo Sát:", [
    "1. Tổng Quan & Hành Trình Cải Tiến",
    "2. Triple Barrier & Meta-Labeling",
    "3. CPCV & PBO Trên AAPL",
    "4. Kết Quả 30 Mã Dow Jones",
    "5. Đặt Size Lệnh",
])
st.sidebar.markdown("---")
st.sidebar.info("💡 **Chỉ đọc kết quả đã lưu**, không huấn luyện lại. Mọi biểu đồ dừng ở cuối năm 2022.")
st.sidebar.caption("Dữ liệu 2023-2025 đang khóa. App chỉ nhắc lại Sharpe của AAPL đã công bố ở Bước 11. "
                   "Danh sách 30 mã là rổ Dow Jones hiện tại nên có survivorship bias.")


# TRANG 1: TỔNG QUAN & HÀNH TRÌNH CẢI TIẾN

if menu.startswith("1"):
    st.title("🎯 Trang 1: Tổng Quan & Hành Trình Cải Tiến")
    st.markdown("Kết quả danh mục 30 mã Dow Jones trên giai đoạn phát triển, đã trừ phí 5 bps mỗi chiều. Số liệu là trung vị của 5 path CPCV.")
    summary, journey = read("improve/step39/summary.json"), read("improve/step39/journey.csv")
    hold_sharpe = summary["buy_hold_sharpe"]
    old, final = journey["sharpe"].iloc[0], journey["sharpe"].iloc[-1]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Sharpe bản cuối", f"{final:.2f}", f"{final - old:+.2f} so với TBL cũ ({old:.2f})")
    col2.metric("Sharpe mua và giữ 30 mã", f"{hold_sharpe:.2f}")
    col3.metric("PBO", f"{summary['pbo']['pbo_median']:.0%}",
                help="Xác suất cấu hình tốt nhất trên train rơi xuống dưới trung vị trên test. Mục tiêu dưới 5%.")
    col4.metric("Deflated Sharpe", f"{summary['dsr_final']['dsr_median']:.2f}",
                help=f"Đã tính {summary['dsr_final']['n_trials']} lần thử. Thường cần trên 0.95.")

    low, high = summary["comparison"]["final_minus_buy_hold"]["ci95"]
    st.info(f"**Kết luận:** cải tiến đưa Sharpe từ âm lên gần 0, nhưng vẫn kém mua và giữ (chênh lệch Sharpe {final - hold_sharpe:+.2f}, "
            f"khoảng tin cậy 95% từ {low:.2f} đến {high:.2f}). Phần cải thiện đến từ bớt lệnh bán thua lỗ và giảm phí, "
            "chưa phải từ khả năng dự báo.")

    st.subheader("1. Sharpe Qua Từng Bước Cải Tiến")
    st.plotly_chart(fig_journey(journey, hold_sharpe), width="stretch")
    st.caption("Bước 37 thử ba cách khác nhưng vẫn giữ ngưỡng cũ, nên trùng với Bước 36. Bước 38 chỉ giữ tối đa 12 lệnh cùng lúc và có Sharpe thấp hơn Bước 36. Cấu hình được chọn theo appraisal ratio, không theo Sharpe.")

    st.subheader("2. Đường Vốn Của Danh Mục")
    options = ["risk_brake", *[c for c in CONFIG_NAMES if c not in ("tbl_cu", "risk_brake")]]
    chosen = st.selectbox("Cấu hình so với TBL cũ", options, format_func=CONFIG_NAMES.get)
    buy_hold = read("improve/step38/buy_hold_returns.parquet")["buy_hold"]
    buy_hold.index = sessions(buy_hold.index)
    fig = go.Figure()
    add_band(fig, CAPITAL * (1 + portfolio_returns(chosen)).cumprod(), "Trung vị của cấu hình đang chọn")
    add_band(fig, CAPITAL * (1 + portfolio_returns("tbl_cu")).cumprod(), "Trung vị của TBL cũ", SECOND_COLOR, band=None)
    fig.add_trace(go.Scatter(x=buy_hold.index, y=CAPITAL * (1 + buy_hold).cumprod(), name="Mua và giữ 30 mã",
                             line=dict(color=REF_COLOR, width=1.5, dash="dash")))
    st.plotly_chart(style_equity(fig, f"{CONFIG_NAMES[chosen]}, vốn đầu ${CAPITAL:,.0f}"), width="stretch")

    st.subheader("3. Mọi Cấu Hình Đã Thử")
    rows = []
    for name in ("tbl_cu", *options):
        r = portfolio_returns(name)
        eq = (1 + r).cumprod()
        rows.append({"Cấu hình": CONFIG_NAMES[name], "Sharpe": sharpe(r).median(), "Thấp nhất": sharpe(r).min(), "Cao nhất": sharpe(r).max(),
                     "Lợi suất cả giai đoạn": eq.iloc[-1].median() - 1, "Max drawdown": max_drawdown(eq).median()})
    st.dataframe(pd.DataFrame(rows).sort_values("Sharpe", ascending=False).style.format(
        {"Sharpe": "{:.2f}", "Thấp nhất": "{:.2f}", "Cao nhất": "{:.2f}", "Lợi suất cả giai đoạn": "{:+.1%}", "Max drawdown": "{:.1%}"}),
        width="stretch", hide_index=True)
    st.caption("Bước 38 tập trung vốn vào tối đa 12 lệnh, các bước trước chia đều cho 30 mã, nên chỉ so Sharpe, đừng so lợi suất giữa hai nhóm.")


# TRANG 2: TRIPLE BARRIER & META-LABELING

elif menu.startswith("2"):
    st.title("🚦 Trang 2: Triple Barrier & Meta-Labeling")
    st.markdown("Từ giá AAPL đến lệnh: lấy sự kiện bằng **CUSUM**, gán nhãn bằng **ba rào**, rồi dùng **meta model** để lọc lệnh.")
    tab_label, tab_meta, tab_feature = st.tabs(["🚧 Ba Rào", "🧠 Meta-Labeling", "🧬 Đặc Trưng"])

    with tab_label:
        tb = CFG["triple_barrier"]
        c1, c2, c3 = st.columns(3)
        pt = c1.slider("Rào chốt lời (σ)", 0.5, 4.0, float(tb["pt_mult"]), 0.5)
        sl = c2.slider("Rào cắt lỗ (σ)", 0.5, 4.0, float(tb["sl_mult"]), 0.5)
        days = c3.slider("Rào thời gian (phiên)", 5, 40, int(tb["vertical_days"]), 5)
        bars = aapl_bars()
        labels = compute_labels(pt, sl, days, _stamp("AAPL_ohlcv_volatility.parquet"))
        counts = labels["bin"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Số sự kiện", f"{len(labels):,}")
        for col, code in zip((c2, c3, c4), (1, -1, 0)):
            col.metric(LABEL_NAMES[code], f"{counts.get(code, 0) / len(labels):.1%}")
        st.caption(f"Kéo thanh trượt để xem nhãn đổi thế nào. TBL dùng {tb['pt_mult']:g}σ, {tb['sl_mult']:g}σ và {tb['vertical_days']} phiên. "
                   "Nhãn được tính lại ngay, mô hình và các trang khác không đổi.")
        st.plotly_chart(fig_events(bars, labels), width="stretch")

        st.subheader("Xem Từng Sự Kiện")
        dates = sessions(labels.index)
        c1, c2 = st.columns([1, 3])
        year = c1.selectbox("Năm", sorted(dates.year.unique(), reverse=True))
        rows = labels[dates.year == year]
        names = [f"{d:%d/%m/%Y}: {BARRIER_NAMES[b]}, {r:+.1%}" for d, b, r in zip(sessions(rows.index), rows["barrier_type"], rows["ret"])]
        pick = c1.selectbox("Sự kiện", range(len(rows)), format_func=lambda i: names[i])
        event = rows.iloc[pick]
        held = bars.index.get_loc(event["t1"]) - bars.index.get_loc(event.name)
        c1.metric("Kết quả", BARRIER_NAMES[event["barrier_type"]], f"{event['ret']:+.2%}")
        c1.markdown(f"Volatility ngày σ: **{event['trgt']:.2%}**  \nGiá vào: **${event['entry_price']:,.2f}**  \n"
                    f"Giá thoát: **${event['exit_price']:,.2f}**  \nGiữ: **{held} phiên**")
        c2.plotly_chart(fig_barrier(bars, event, pt, sl, days), width="stretch")
        st.caption("Vào lệnh ở giá mở cửa phiên sau tín hiệu. Nếu một phiên chạm cả hai rào thì tính là cắt lỗ. Lợi suất chưa trừ phí.")
        st.plotly_chart(fig_labels_by_year(labels), width="stretch")

    with tab_meta:
        meta, report = read("AAPL_meta_oof.parquet"), read("AAPL_meta_evaluation_report.json")
        base_threshold = float(report["threshold_optimization"]["best_threshold"])
        threshold = st.slider("Ngưỡng xác suất meta để vào lệnh", 0.40, 0.55, base_threshold, 0.005, format="%.3f")
        kept = meta[meta["meta_prob"] >= threshold]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lệnh được giữ", f"{len(kept)} / {len(meta)}")
        base_rate = meta["meta_true"].mean()
        if len(kept):
            c2.metric("Tỷ lệ thắng", f"{kept['meta_true'].mean():.1%}", f"{(kept['meta_true'].mean() - base_rate) * 100:+.1f} điểm % so với không lọc")
            c3.metric("Lợi suất TB mỗi lệnh", f"{kept['meta_ret'].mean() * 1e4:.0f} bps", f"{(kept['meta_ret'].mean() - meta['meta_ret'].mean()) * 1e4:+.0f} bps")
        c4.metric("AUC trên các lệnh ứng viên", f"{report['development_oof_evaluation']['primary_plus_meta']['roc_auc']:.2f}", help="0.50 là đoán ngẫu nhiên.")

        left, right = st.columns(2)
        edges = np.linspace(meta["meta_prob"].min(), meta["meta_prob"].max(), 31)
        fig = go.Figure()
        for value, name, color in ((0, "Lệnh thua", SECOND_COLOR), (1, "Lệnh thắng", MAIN_COLOR)):
            n = np.histogram(meta.loc[meta["meta_true"] == value, "meta_prob"], bins=edges)[0]
            fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=n, name=name, marker_color=color))
        fig.add_vline(x=threshold, line_dash="dash", line_color=REF_COLOR, annotation_text=f"Ngưỡng {threshold:.3f}")
        fig.update_yaxes(range=[0, np.histogram(meta["meta_prob"], bins=edges)[0].max() * 1.15])
        fig.update_layout(title="Phân phối xác suất meta", barmode="stack", bargap=0.08, xaxis_title="Xác suất meta (OOF)", yaxis_title="Số lệnh", legend=TOP_LEGEND)
        left.plotly_chart(fig, width="stretch")

        grid = np.round(np.arange(0.40, 0.5501, 0.005), 3)
        curve = pd.DataFrame({"n": [(meta["meta_prob"] >= g).sum() for g in grid],
                              "win": [meta.loc[meta["meta_prob"] >= g, "meta_true"].mean() for g in grid]}, index=grid)
        curve = curve[curve["n"] >= 30]
        breakeven = tb["sl_mult"] / (tb["pt_mult"] + tb["sl_mult"])
        fig = go.Figure(go.Scatter(x=curve.index, y=curve["win"], customdata=curve["n"], mode="lines+markers", line=dict(color=MAIN_COLOR, width=2),
                                   hovertemplate="Ngưỡng %{x:.3f}: thắng %{y:.1%}, %{customdata} lệnh<extra></extra>"))
        fig.add_hline(y=breakeven, line_dash="dash", line_color=REF_COLOR, annotation_text=f"Hòa vốn trước phí: {breakeven:.1%}", annotation_position="bottom right")
        fig.add_vline(x=threshold, line_dash="dash", line_color=REF_COLOR)
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(title="Tỷ lệ thắng theo ngưỡng (ít nhất 30 lệnh)", xaxis_title="Ngưỡng", yaxis_title="Tỷ lệ thắng")
        right.plotly_chart(fig, width="stretch")
        st.caption(f"Dự báo ngoài mẫu (OOF) trên AAPL 2014-2022. Pipeline chọn ngưỡng {base_threshold:g} theo walk-forward. "
                   "Thanh trượt chỉ để minh họa: chọn ngưỡng đẹp nhất trên chính biểu đồ này là overfit.")

    with tab_feature:
        report = read("AAPL_selection_report.json")
        c1, c2, c3 = st.columns(3)
        c1.metric("Đặc trưng ban đầu", report["initial_features"])
        c2.metric("Được chọn", report["selected_features_count"])
        c3.metric("Sự kiện dùng để chọn", report["num_train_samples"])
        top = pd.DataFrame(report["top_15_features_ranking"]).iloc[::-1]
        fig = go.Figure(go.Bar(x=top["combined_score"], y=top["feature"], orientation="h", marker_color=MAIN_COLOR,
                               text=top["combined_score"], texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False))
        fig.update_layout(title="15 đặc trưng có điểm tổng hợp cao nhất", xaxis_title="Điểm tổng hợp (MDI, MDA theo cụm và SFI)", height=520)
        st.plotly_chart(fig, width="stretch")
        st.caption("Đây là lần chọn trên toàn bộ 2014-2022. Trong CPCV, đặc trưng được chọn lại trên phần train của từng lần chia.")


# TRANG 3: CPCV & PBO TRÊN AAPL

elif menu.startswith("3"):
    st.title("🧪 Trang 3: CPCV & PBO Trên AAPL")
    st.markdown("Thay một đường backtest bằng **36 đường** (10 nhóm, 3 nhóm test, 120 lần chia), rồi đo xác suất overfit bằng **CSCV**.")
    paths, summary, cscv = read("AAPL_cpcv_path_results.csv").set_index("path_id"), read("AAPL_cpcv_summary.json"), read("AAPL_cscv_report.json")
    tab_dist, tab_path, tab_pbo, tab_split = st.tabs(["📊 Phân Phối 36 Path", "📈 Xem Từng Path", "🎲 PBO", "🧩 Cách Chia CPCV"])

    with tab_dist:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sharpe trung vị", f"{paths['sharpe'].median():.2f}")
        c2.metric("Sharpe phân vị 5% đến 95%", f"{paths['sharpe'].quantile(.05):.2f} đến {paths['sharpe'].quantile(.95):.2f}")
        c3.metric("Path thắng mua và giữ", f"{summary['dev_paths']['counts']['sharpe_at_least_buy_and_hold']} / {len(paths)}")
        c4.metric("Max drawdown trung vị", f"{paths['max_drawdown'].median():.1%}")
        left, right = st.columns(2)
        oos = summary["oos_2023_2025"]
        left.plotly_chart(fig_histogram(paths["sharpe"], "Phân phối Sharpe", "Sharpe sau phí", {
            "Mua và giữ": (summary["dev_buy_and_hold_sharpe"], REF_COLOR),
            "TBL một đường": (summary["dev_single_path_tbl"]["sharpe"], SECOND_COLOR),
            "2023-2025 (Bước 11)": (oos["sharpe"], THIRD_COLOR)}), width="stretch")
        right.plotly_chart(fig_histogram(paths["information_ratio"], "Phân phối Information Ratio", "IR so với mua và giữ AAPL", {
            "TBL một đường": (summary["dev_single_path_tbl"]["information_ratio"], SECOND_COLOR)}), width="stretch")
        lo, hi = oos["sharpe_ci95"]
        st.caption(f"Sharpe 2023-2025 là số đã công bố ở Bước 11 (khoảng tin cậy 95% từ {lo:.2f} đến {hi:.2f}), app không chạy lại. "
                   "Các path dùng chung dữ liệu nên không phải 36 quan sát độc lập.")
        with st.expander("Bảng 36 path"):
            st.dataframe(paths.style.format({"sharpe": "{:.2f}", "information_ratio": "{:.2f}", "max_drawdown": "{:.1%}", "net_pnl": "{:,.0f}",
                "total_return": "{:.1%}", "cagr": "{:.1%}", "volatility": "{:.1%}", "psr": "{:.2f}", "hit_rate": "{:.1%}", "profit_factor": "{:.2f}",
                "annual_turnover": "{:.1f}", "total_costs": "{:,.0f}"}), width="stretch")

    with tab_path:
        signal_file = latest_run("cpcv", "path_signals.parquet")
        equity, trades, hold = backtest_paths(signal_file, _stamp(signal_file), _stamp("AAPL_ohlcv_volatility.parquet"))
        order = paths["sharpe"].sort_values(ascending=False).index.tolist()
        c1, c2 = st.columns([2, 1])
        pid = c1.selectbox("Chọn path (xếp theo Sharpe giảm dần)", order, index=len(order) // 2,
                           format_func=lambda p: f"Path {p}: Sharpe {paths.at[p, 'sharpe']:.2f}")
        show_hold = c2.toggle("Hiện mua và giữ AAPL", value=False)
        row = paths.loc[pid]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("PnL sau phí", f"${row['net_pnl']:,.0f}")
        c2.metric("Max drawdown", f"{row['max_drawdown']:.1%}")
        c3.metric("Số lệnh", f"{int(row['n_trades'])}")
        c4.metric("Tỷ lệ thắng", f"{row['hit_rate']:.1%}")

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.06)
        for p in equity.columns:
            if p != pid:
                fig.add_trace(go.Scatter(x=equity.index, y=equity[p], line=dict(color=MAIN_COLOR, width=0.7), opacity=0.22,
                                         showlegend=False, hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=equity.index, y=equity[pid], name=f"Path {pid}", line=dict(color=SECOND_COLOR, width=2.2)), row=1, col=1)
        if show_hold:
            fig.add_trace(go.Scatter(x=hold.index, y=hold, name="Mua và giữ AAPL", line=dict(color=REF_COLOR, width=1.5, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=equity.index, y=equity[pid] / equity[pid].cummax() - 1, name="Drawdown", showlegend=False, fill="tozeroy",
                                 line=dict(color=SECOND_COLOR, width=1)), row=2, col=1)
        fig.update_yaxes(title_text="Vốn ($, thang log)" if show_hold else "Vốn ($)", type="log" if show_hold else "linear", tickformat=",.0f", row=1, col=1)
        fig.update_yaxes(title_text="Drawdown", tickformat=".0%", row=2, col=1)
        fig.update_layout(title=f"Path {pid} giữa 36 path, vốn đầu ${CAPITAL:,.0f}", legend=TOP_LEGEND, height=600, hovermode="x")
        st.plotly_chart(fig, width="stretch")
        mine = trades[trades["path_id"] == pid]
        with st.expander(f"Danh sách {len(mine)} lệnh của path {pid}"):
            st.dataframe(pd.DataFrame({
                "Vào": sessions(mine["entry_time"]).date, "Ra": sessions(mine["exit_time"]).date, "Chiều": np.where(mine["side"] > 0, "Mua", "Bán"),
                "Giá vào": mine["entry_price"].to_numpy(), "Giá ra": mine["exit_price"].to_numpy(), "PnL sau phí": mine["net_pnl"].to_numpy(),
                "Lý do thoát": mine["exit_reason"].str.split("_").str[0].map(BARRIER_NAMES).fillna(mine["exit_reason"]).to_numpy(),
            }).style.format({"Giá vào": "{:.2f}", "Giá ra": "{:.2f}", "PnL sau phí": "{:+,.0f}"}), width="stretch", hide_index=True)

    with tab_pbo:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("PBO trung vị", f"{cscv['pbo']['median']:.0%}", help="Mục tiêu dưới 5%. Gần 50% nghĩa là chọn cấu hình không hơn chọn ngẫu nhiên.")
        c2.metric("Overfitting ratio", f"{cscv['overfitting_ratio_median']:.2f}", help="Sharpe train / Sharpe test của cấu hình được chọn. Đề đặt mục tiêu dưới 1.05.")
        c3.metric("Sharpe train", f"{cscv['sharpe_train_median']:.2f}")
        c4.metric("Sharpe test", f"{cscv['sharpe_test_median']:.2f}")
        by_path = pd.DataFrame(cscv["paths"]).set_index("path_id")
        pid = st.selectbox("Path", by_path.index, format_func=lambda p: f"Path {p}: PBO {by_path.at[p, 'pbo']:.0%}")
        logits = read(latest_run("cscv", "logits.parquet"))[f"path_{pid}"]
        left, right = st.columns(2)
        edges = np.arange(-3.5, 3.51, 0.5)
        freq = np.histogram(logits, bins=edges + 1e-9)[0]  # logit = 0 tính vào phía overfit, như Bước 17
        values = (edges[:-1] + edges[1:]) / 2
        fig = go.Figure()
        for mask, name, color in ((values <= 0, "Dưới hoặc bằng trung vị (overfit)", SECOND_COLOR), (values > 0, "Trên trung vị", MAIN_COLOR)):
            fig.add_trace(go.Bar(x=values[mask], y=freq[mask] / freq.sum(), name=name, marker_color=color, width=0.46))
        fig.update_yaxes(tickformat=".0%", title_text="Tỷ lệ tổ hợp")
        fig.update_layout(title=f"Hạng trên test của cấu hình tốt nhất trên train, path {pid}", xaxis_title="Logit của hạng", legend=TOP_LEGEND, margin_t=100)
        left.plotly_chart(fig, width="stretch")
        configs = read("AAPL_cscv_configs.csv")
        configs["name"] = [f"{MODEL_NAMES[m]}, ngưỡng {t:.2f}{', size theo xác suất' if s == 'confidence' else ''}"
                           for m, t, s in zip(configs["model"], configs["threshold"], configs["size_mode"])]
        df = configs.sort_values("sharpe_median")
        fig = go.Figure()
        add_range(fig, df["name"], df["sharpe_p05"], df["sharpe_median"], df["sharpe_p95"], "Trung vị 36 path", "phân vị 5% đến 95%")
        fig.update_yaxes(type="category", dtick=1)
        fig.update_layout(title="Sharpe của 24 cấu hình", xaxis_title="Sharpe sau phí", showlegend=True, legend=TOP_LEGEND, height=640, margin_t=100)
        right.plotly_chart(fig, width="stretch")
        left.caption(f"Mỗi path có {cscv['n_combinations']:,} tổ hợp nửa train, nửa test. PBO là tổng phần màu cam. "
                     "24 cấu hình cho kết quả gần nhau, nên cấu hình đứng đầu trên train hiếm khi giữ được hạng trên test.")

    with tab_split:
        c1, c2, c3 = st.columns(3)
        n = c1.slider("Số nhóm N", 4, 12, 10)
        k = c2.slider("Số nhóm test k", 1, 3, 3)
        n_paths = comb(n, k) * k // n
        j = c3.number_input("Path cần tô màu", 0, n_paths - 1, 0)
        c1.metric("Số lần chia C(N, k)", f"{comb(n, k):,}")
        c2.metric("Số path C(N, k) × k / N", f"{n_paths:,}")
        st.plotly_chart(fig_cpcv_grid(n, k, int(j)), width="stretch")
        st.caption(f"Ô cam ghép lại thành một path phủ đủ {n} nhóm. TBL dùng N = 10, k = 3. Khi chạy thật, mẫu train sát mỗi khối test "
                   f"còn bị bỏ: purge theo nhãn cộng {CFG['cpcv']['purge_days']} phiên, và embargo {CFG['cpcv']['embargo_days']} phiên.")
        st.markdown("**Embargo ngắn có gây rò rỉ không?**")
        emb = summary["embargo_comparison"]
        st.dataframe(pd.DataFrame([{
            "Chỉ số": name, "Embargo 1 phiên": emb[key]["base"], "Embargo 20 phiên": emb[key]["longer_embargo"], "Thay đổi": emb[key]["change"],
            "Khoảng ngẫu nhiên 5% đến 95%": f"{emb[key]['placebo_change_p05']:+.3f} đến {emb[key]['placebo_change_p95']:+.3f}"}
            for key, name in (("primary_auc_test", "AUC primary"), ("meta_auc_test", "AUC meta"), ("sharpe", "Sharpe"))
        ]).style.format({"Embargo 1 phiên": "{:.3f}", "Embargo 20 phiên": "{:.3f}", "Thay đổi": "{:+.3f}"}), width="stretch", hide_index=True)
        st.caption("Mọi thay đổi đều nằm trong khoảng của phép thử bỏ ngẫu nhiên cùng số mẫu, nên không thấy dấu hiệu rò rỉ.")


# TRANG 4: KẾT QUẢ 30 MÃ DOW JONES

elif menu.startswith("4"):
    st.title("🏛️ Trang 4: Kết Quả 30 Mã Dow Jones")
    st.markdown("Cùng một quy trình chạy trên 30 mã, mỗi mã 5 path CPCV, để xem chiến lược có tổng quát hay chỉ hợp với AAPL.")
    dow = read("dow30/dow30_summary.json")
    info = pd.DataFrame(dow["tickers"]).T.astype(float)
    config = st.selectbox("Cấu hình", list(TICKER_CONFIGS), format_func=CONFIG_NAMES.get)

    def by_ticker(name: str) -> pd.DataFrame:
        frame = read(f"improve/{TICKER_CONFIGS[name][1]}")
        return frame[(frame["config"] == name) & frame["ticker"].isin(info.index)]

    rows = by_ticker(config)
    table = rows.groupby("ticker")["sharpe"].agg(["median", "min", "max"])
    old = by_ticker("tbl_cu").groupby("ticker")["sharpe"].median()
    hold = info["buy_and_hold_sharpe"]
    is_new = config != "tbl_cu"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mã có Sharpe dương", f"{(table['median'] > 0).sum()} / {len(table)}", f"{(table['median'] > 0).sum() - (old > 0).sum():+d} so với TBL cũ" if is_new else None)
    c2.metric("Sharpe của mã trung vị", f"{table['median'].median():.2f}", f"{table['median'].median() - old.median():+.2f} so với TBL cũ" if is_new else None)
    c3.metric("Mã thắng mua và giữ", f"{(table['median'] > hold.reindex(table.index)).sum()} / {len(table)}")
    c4.metric("Mã tốt nhất", f"{table['median'].idxmax()} ({table['median'].max():.2f})")

    st.subheader("1. Sharpe Của Từng Mã")
    st.plotly_chart(fig_tickers(table, hold), width="stretch")

    st.subheader("2. Xem Chi Tiết Một Mã")
    left, right = st.columns([1, 2])
    ticker = left.selectbox("Mã", sorted(table.index))
    mine = rows[rows["ticker"] == ticker].set_index("path_id")
    m1, m2 = left.columns(2)
    m1.metric("Sharpe trung vị", f"{table.at[ticker, 'median']:.2f}")
    m2.metric("Mua và giữ", f"{hold[ticker]:.2f}")
    left.dataframe(mine[["sharpe", "total_return", "n_trades", "long_share"]].rename_axis("Path").rename(columns={
        "sharpe": "Sharpe", "total_return": "Lợi suất", "n_trades": "Số lệnh", "long_share": "Lệnh mua"}).style.format(
        {"Sharpe": "{:.2f}", "Lợi suất": "{:+.1%}", "Lệnh mua": "{:.0%}"}), width="stretch")
    price = dev_bars(read(f"dow30/{ticker}/{ticker}_ohlcv_cleaned.parquet"), CFG)
    fig = go.Figure(go.Scatter(x=sessions(price.index), y=price["Close"], name=ticker, line=dict(color=MAIN_COLOR, width=1.5)))
    fig.update_layout(title=f"Giá đóng cửa đã điều chỉnh của {ticker}, 2015-2022", yaxis_title="Giá ($)")
    right.plotly_chart(fig, width="stretch")

    st.subheader("3. TBL Cũ: Lãi Trước Phí Và Phí Giao Dịch")
    df = info.sort_values("net_pnl_median", ascending=False)
    fig = go.Figure([
        go.Bar(x=df.index, y=df["gross_pnl_median"], name="PnL trước phí", marker_color=MAIN_COLOR),
        go.Bar(x=df.index, y=-df["costs_median"], name="Phí", marker_color=SECOND_COLOR),
        go.Scatter(x=df.index, y=df["net_pnl_median"], name="PnL sau phí", mode="markers", marker=dict(size=9, color=THIRD_COLOR, line=dict(color="white", width=1.5))),
    ])
    fig.update_yaxes(tickformat=",.0f", title_text=f"$ trên vốn ${CAPITAL:,.0f}")
    fig.update_layout(barmode="group", legend=TOP_LEGEND)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Trung vị 5 path của từng cột. Trước phí có {dow['gross_pnl_positive']['positive']}/30 mã lãi, sau phí còn "
               f"{dow['net_sharpe_positive']['positive']}/30 mã.")


# TRANG 5: ĐẶT SIZE LỆNH

elif menu.startswith("5"):
    st.title("⚖️ Trang 5: Đặt Size Lệnh")
    st.markdown("Cùng một tập tín hiệu, bảy cách đặt size. Câu hỏi là có cách nào thật sự hơn **size cố định 1%** hay không.")
    compare, report = read("sizing/AAPL_compare.csv"), read("sizing/AAPL_compare_report.json")
    methods = [m for m in METHOD_LABELS if m != "fixed"]
    tab_aapl, tab_dow, tab_calc, tab_brief = st.tabs(["📈 So Sánh Trên AAPL", "🏛️ Trên 30 Mã", "🧮 Máy Tính Size", "✅ Đối Chiếu Đề Bài"])

    with tab_aapl:
        view = st.radio("Góc nhìn", list(VIEW_NAMES), format_func=VIEW_NAMES.get, horizontal=True,
                        help="PnL thô bị chi phối bởi lượng vốn đặt vào. Cùng mức rủi ro là cách so công bằng nhất.")
        df = compare[compare["view"] == view].iloc[::-1]
        low, high = report["target_gain"]
        fig = go.Figure()
        add_range(fig, df["method"].map(METHOD_LABELS), df["gain_ci_low"], df["gain"], df["gain_ci_high"], "Mức tăng PnL", "khoảng tin cậy 95%", "+.0%")
        fig.add_vrect(x0=low, x1=high, fillcolor=THIRD_COLOR, opacity=0.25, line_width=0, annotation_text="Mục tiêu của đề", annotation_position="outside top")
        fig.add_vline(x=0, line_color=REF_COLOR, line_width=1)
        fig.update_xaxes(tickformat="+.0%")
        fig.update_layout(title=f"PnL so với size cố định 1%: {VIEW_NAMES[view].lower()}", xaxis_title="Mức tăng PnL", showlegend=True, legend=dict(TOP_LEGEND, y=1.08), height=440, margin_t=110)
        st.plotly_chart(fig, width="stretch")
        reached = int((df["gain"] >= low).sum())
        sure = int((df["gain_ci_low"] > 0).sum())
        st.info(f"**{VIEW_NAMES[view]}:** {reached}/6 cách tăng từ {low:.0%} trở lên, {sure}/6 cách có khoảng tin cậy nằm hẳn trên 0.")

        method = st.selectbox("Xem đường vốn của", methods, index=methods.index("ef3m"), format_func=METHOD_LABELS.get)
        base = read("sizing/AAPL_fixed_risk_daily_returns.parquet")
        other = read(f"sizing/AAPL_{method}_risk_daily_returns.parquet")
        if view == "risk":
            scale = base.std() / other.std()
        elif view == "exposure":
            used = read("sizing/AAPL_risk_paths.csv").query("scenario == 'actual_on'").set_index(["method", "path_id"])["avg_gross_exposure"]
            scale = pd.Series((used["fixed"] / used[method]).sort_index().to_numpy(), index=other.columns)
        else:
            scale = pd.Series(1.0, index=other.columns)
        curves = [CAPITAL * (1 + r).cumprod() for r in (other * scale, base)]
        for c in curves:
            c.index = sessions(c.index)
        fig = go.Figure()
        add_band(fig, curves[0], f"{METHOD_LABELS[method]}, trung vị", low=0.05, high=0.95)
        add_band(fig, curves[1], "Cố định 1%, trung vị", SECOND_COLOR, band=None)
        st.plotly_chart(style_equity(fig, f"{METHOD_LABELS[method]} so với cố định 1%, 36 path"), width="stretch")
        st.caption("Vốn thay đổi ít vì mỗi lệnh chỉ dùng khoảng 1% vốn. Ở góc nhìn cùng vốn và cùng rủi ro, lợi suất từng path được nhân một hệ số để ngang với baseline.")
        pbo = report["pbo"]
        st.markdown(f"**Chọn cách tốt nhất trên train có giúp gì không?** PBO trung vị **{pbo['pbo_median']:.0%}**, "
                    f"Sharpe giảm từ **{pbo['sharpe_train_median']:.2f}** trên train xuống **{pbo['sharpe_test_median']:.2f}** trên test.")

    with tab_dow:
        frame = read("sizing/dow30_sizing_tickers.csv")
        method = st.selectbox("Cách đặt size", methods, format_func=METHOD_LABELS.get, key="dow_method")
        df = frame[frame["method"] == method].set_index("ticker")["sharpe_change"].sort_values()
        rep = read("sizing/dow30_sizing_report.json")["methods"][method]
        c1, c2, c3 = st.columns(3)
        c1.metric("Thay đổi Sharpe, mã trung vị", f"{rep['median_sharpe_change']:+.2f}")
        c2.metric("Khoảng tin cậy 95%", f"{rep['sharpe_change_ci'][0]:.2f} đến {rep['sharpe_change_ci'][1]:.2f}")
        c3.metric("Mã hơn baseline", f"{rep['tickers_above_baseline']} / 30")
        fig = go.Figure(go.Bar(x=df.index, y=df, marker_color=np.where(df > 0, MAIN_COLOR, SECOND_COLOR), hovertemplate="%{x}: %{y:+.2f}<extra></extra>"))
        fig.update_layout(title=f"{METHOD_LABELS[method]}: thay đổi Sharpe so với cố định 1%", yaxis_title="Thay đổi Sharpe")
        st.plotly_chart(fig, width="stretch")
        st.caption("Không cách nào có khoảng tin cậy nằm hẳn trên 0. Tham số giữ nguyên như trên AAPL.")

    with tab_calc:
        tb = CFG["triple_barrier"]
        c1, c2 = st.columns(2)
        prob = c1.slider("Xác suất meta của lệnh", 0.30, 0.90, 0.52, 0.01)
        win = c2.slider("Tỷ lệ thắng trên train", 0.20, 0.60, 0.37, 0.01, help="Dùng để quy xác suất meta về tỷ lệ thắng thật. Trong CPCV, giá trị này khoảng 0.37.")

        def size_half(p):
            return compute_bet_size_from_prob(p, np.ones_like(p), 0.5)

        def size_breakeven(p):
            return confidence_size(p, np.full_like(p, win), float(tb["pt_mult"]), float(tb["sl_mult"]))

        grid = np.linspace(0.30, 0.90, 241)
        fig = go.Figure()
        for column, name, fn, color in ((c1, METHOD_LABELS["prob_half"], size_half, SECOND_COLOR), (c2, METHOD_LABELS["prob_breakeven"], size_breakeven, MAIN_COLOR)):
            size = float(fn(np.array([prob]))[0])
            column.metric(name, f"size {size:.2f} = {size / CFG['sizing']['max_concurrent_positions']:.2%} vốn")
            fig.add_trace(go.Scatter(x=grid, y=fn(grid), name=name, line=dict(color=color, width=2), hovertemplate="p = %{x:.2f}: size %{y:.2f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=[prob], y=[size], mode="markers", marker=dict(size=12, color=color, line=dict(color="white", width=2)), showlegend=False, hoverinfo="skip"))
        fig.update_layout(title="Size theo xác suất: size = 2Φ(z) − 1", xaxis_title="Xác suất meta", yaxis_title="Size", legend=TOP_LEGEND)
        st.plotly_chart(fig, width="stretch")
        st.caption("Công thức AFML mục 10.3. Bản p0 = 0.5 bỏ qua lệnh có xác suất dưới 0.5. Bản hòa vốn đặt mốc 0 tại tỷ lệ thắng 1/3, vì chốt lời gấp đôi cắt lỗ. "
                   f"Size 1 ứng với 1/{CFG['sizing']['max_concurrent_positions']} vốn. Đây là size trước khi lấy trung bình các lệnh đang mở.")

    with tab_brief:
        st.table(read("sizing/requirement_check.csv").rename(columns={"requirement": "Yêu cầu", "result": "Kết quả", "status": "Trạng thái"}).set_index("Yêu cầu"))
        outcome = read("sizing/size_vs_outcome.csv").query("sample == 'AAPL_36'").set_index("method")
        st.markdown("**Vì sao đổi size không giúp nhiều?** Size lớn gần như không đi cùng lệnh tốt hơn: tương quan hạng giữa size và lợi suất lệnh trên AAPL "
                    f"chỉ từ **{outcome['rank_corr'].min():.2f}** đến **{outcome['rank_corr'].max():.2f}**.")
        fig = go.Figure([go.Bar(x=[METHOD_LABELS[m] for m in outcome.index], y=outcome[c], name=n, marker_color=color,
                                text=outcome[c], texttemplate="%{text:.0%}", textposition="outside")
                         for c, n, color in (("win_rate_small", "Size nhỏ", "#9CC6F5"), ("win_rate_medium", "Size vừa", "#5A9FE8"), ("win_rate_large", "Size lớn", "#1B5DA8"))])
        fig.update_yaxes(tickformat=".0%", range=[0, 0.55], title_text="Tỷ lệ thắng")
        fig.update_layout(title="Tỷ lệ thắng theo nhóm size, AAPL", barmode="group", legend=TOP_LEGEND)
        st.plotly_chart(fig, width="stretch")
        st.caption("Cách Động, dự báo cập nhật có size lúc vào lệnh trùng với Động, dự báo cố định, nên không vẽ riêng.")
