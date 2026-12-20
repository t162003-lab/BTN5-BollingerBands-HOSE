"""
Ứng dụng Streamlit thuyết trình chiến lược Bollinger Bands (HOSE 2020–2023).
Thay thế Slide tĩnh bằng Dashboard tương tác trực tiếp, đồng bộ 100% với BTN5_BollingerBands.ipynb.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import bb_engine as eng

# ============================================================
# CẤU HÌNH TRANG & CSS TRÌNH CHIẾU (SÁNG, DỄ ĐỌC TRÊN MÁY CHIẾU)
# ============================================================
st.set_page_config(
    page_title="Bollinger Bands Quant Dashboard – HOSE (2020–2023)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
    [data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 700; }
    [data-testid="stMetricLabel"] { font-size: 0.92rem; font-weight: 600; color: #34495E; }
    .hero-box {
        background: linear-gradient(135deg, #1B4F72 0%, #2874A6 100%);
        color: white;
        padding: 1.15rem 1.4rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .hero-box h2 { margin: 0 0 0.25rem 0; color: white; font-size: 1.45rem; }
    .hero-box p { margin: 0; color: #EBF5FB; font-size: 0.96rem; }
    .takeaway-card {
        background-color: #F4F6F9;
        border-left: 4px solid #1B4F72;
        padding: 0.85rem 1.05rem;
        border-radius: 6px;
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HÀM CACHE DỮ LIỆU & TÍNH TOÁN (PHẢN HỒI TỨC THÌ KHI THUYẾT TRÌNH)
# ============================================================
@st.cache_data(show_spinner="Đang tải dữ liệu lịch sử HOSE (2020–2023)...")
def cached_load_data():
    df_full, date_fmt, src = eng.load_raw_data()
    tickers = eng.list_available_tickers(df_full, min_rows=400)
    return df_full, date_fmt, src, tickers


@st.cache_data(show_spinner=False)
def cached_prepare_stock(ticker: str, use_adjusted: bool):
    df_full, date_fmt, _, _ = cached_load_data()
    return eng.prepare_stock_data(
        df_full,
        ticker=ticker,
        use_adjusted_price=use_adjusted,
        date_format=date_fmt,
        invalid_ohlc="drop",
    )


@st.cache_data(show_spinner="Đang chạy tối ưu Hyperopt TPE & chọn tham số trên Validation...")
def cached_optimize_and_validate(
    ticker: str,
    use_adjusted: bool,
    commission: float,
    fitness: str,
    max_evals: int,
    cash: float,
    rf_annual: float,
):
    df = cached_prepare_stock(ticker, use_adjusted)
    best_train, trials_df = eng.optimize_params(
        df,
        *eng.TRAIN_PERIOD,
        max_evals=max_evals,
        seed=eng.SEED,
        fitness=fitness,
        min_trades=eng.MIN_TRADES,
        cash=cash,
        commission=commission,
        rf_annual=rf_annual,
    )
    if best_train is None:
        return None, dict(eng.BB_DEFAULT), trials_df, pd.DataFrame(), "Không có bộ hợp lệ trên Training."
    final_params, valid_cands, note = eng.select_on_validation(
        df,
        trials_df,
        top_k=eng.TOP_K_VALID,
        valid_period=eng.VALID_PERIOD,
        fitness=fitness,
        min_trades=eng.MIN_TRADES_VALID,
        cash=cash,
        commission=commission,
        rf_annual=rf_annual,
    )
    return best_train, final_params, trials_df, valid_cands, note


@st.cache_data(show_spinner="Đang quét toàn bộ 234 tổ hợp Full Grid Search trên Training...")
def cached_full_grid(
    ticker: str,
    use_adjusted: bool,
    commission: float,
    fitness: str,
    cash: float,
    rf_annual: float,
):
    df = cached_prepare_stock(ticker, use_adjusted)
    return eng.run_full_grid_search(
        df,
        *eng.TRAIN_PERIOD,
        fitness=fitness,
        min_trades=eng.MIN_TRADES,
        cash=cash,
        commission=commission,
        rf_annual=rf_annual,
    )


@st.cache_data(show_spinner="Đang chạy Walk-Forward Optimization (6 folds)...")
def cached_walk_forward(
    ticker: str,
    use_adjusted: bool,
    commission: float,
    fitness: str,
    cash: float,
    rf_annual: float,
):
    df = cached_prepare_stock(ticker, use_adjusted)
    return eng.walk_forward(
        df,
        cash=cash,
        commission=commission,
        fitness=fitness,
        rf_annual=rf_annual,
    )


@st.cache_data(show_spinner="Đang chạy đối chứng chéo 5 mã HOSE (ACB, FPT, VNM, HPG, SSI)...")
def cached_multi_ticker(
    use_adjusted: bool,
    commission: float,
    fitness: str,
    cash: float,
    rf_annual: float,
):
    df_full, date_fmt, _, _ = cached_load_data()
    return eng.benchmark_multi_tickers(
        df_full,
        date_format=date_fmt,
        tickers=eng.BENCHMARK_TICKERS,
        use_adjusted_price=use_adjusted,
        max_evals=eng.MAX_EVALS_MULTI,
        seed=eng.SEED,
        fitness=fitness,
        cash=cash,
        commission=commission,
        rf_annual=rf_annual,
    )


@st.cache_data(show_spinner=False)
def cached_fee_and_param_sens(
    ticker: str,
    use_adjusted: bool,
    bb_window: int,
    bb_std: float,
    commission: float,
    cash: float,
    rf_annual: float,
):
    df = cached_prepare_stock(ticker, use_adjusted)
    params = {"bb_window": bb_window, "bb_std": bb_std}
    fee_df = eng.run_fee_sensitivity(df, params, cash=cash, rf_annual=rf_annual)
    sens_df = eng.run_param_sensitivity(
        df, params, cash=cash, commission=commission, rf_annual=rf_annual
    )
    return fee_df, sens_df


# ============================================================
# TIỆN ÍCH ĐỊNH DẠNG & VẼ BIỂU ĐỒ PLOTLY
# ============================================================
def fmt_pct(v) -> str:
    return "—" if pd.isna(v) else f"{v:+.2f}%"


def fmt_num(v, digits=2) -> str:
    if pd.isna(v):
        return "—"
    if np.isinf(v):
        return "∞"
    return f"{v:.{digits}f}"


def plot_price_bb_plotly(df_full_stock: pd.DataFrame, run: dict, ticker: str, title: str) -> go.Figure:
    params = run["params"]
    bands = eng.compute_bollinger_bands(df_full_stock["Close"], params["bb_window"], params["bb_std"])
    start_ts, end_ts = run["start"], run["end"]
    df_p = df_full_stock.loc[start_ts:end_ts]
    b_p = bands.loc[start_ts:end_ts]
    trades = run["stats"]["_trades"]

    fig = go.Figure()
    # Dải trên & vùng tô nền giữa 2 dải
    fig.add_trace(
        go.Scatter(
            x=b_p.index,
            y=b_p["BB_Upper"],
            name=f"Dải trên (+{params['bb_std']:g}σ)",
            line=dict(color="rgba(231, 76, 60, 0.75)", width=1.3, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=b_p.index,
            y=b_p["BB_Lower"],
            name=f"Dải dưới (-{params['bb_std']:g}σ)",
            line=dict(color="rgba(39, 174, 96, 0.75)", width=1.3, dash="dot"),
            fill="tonexty",
            fillcolor="rgba(52, 152, 219, 0.08)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=b_p.index,
            y=b_p["BB_Middle"],
            name=f"SMA {params['bb_window']} (Đường giữa)",
            line=dict(color="#F39C12", width=1.4, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_p.index,
            y=df_p["Close"],
            name=f"Giá đóng cửa ({ticker})",
            line=dict(color="#1B4F72", width=2.0),
        )
    )

    if len(trades):
        fig.add_trace(
            go.Scatter(
                x=trades["EntryTime"],
                y=trades["EntryPrice"],
                mode="markers",
                name="Mua (Khớp mở cửa t+1)",
                marker=dict(symbol="triangle-up", size=12, color="#1E8449", line=dict(width=1, color="white")),
                customdata=np.stack([trades["ReturnPct"] * 100, trades["PnL"]], axis=-1),
                hovertemplate="<b>MUA</b><br>Ngày: %{x|%Y-%m-%d}<br>Giá khớp: %{y:.2f}<br>Lãi/Lỗ lệnh: %{customdata[0]:+.2f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=trades["ExitTime"],
                y=trades["ExitPrice"],
                mode="markers",
                name="Bán (Đóng vị thế)",
                marker=dict(symbol="triangle-down", size=12, color="#C0392B", line=dict(width=1, color="white")),
                customdata=np.stack([trades["ReturnPct"] * 100, trades["PnL"]], axis=-1),
                hovertemplate="<b>BÁN</b><br>Ngày: %{x|%Y-%m-%d}<br>Giá khớp: %{y:.2f}<br>Lãi/Lỗ lệnh: %{customdata[0]:+.2f}%<extra></extra>",
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Ngày giao dịch",
        yaxis_title="Giá cổ phiếu",
        hovermode="x unified",
        height=520,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig


def plot_equity_drawdown_plotly(
    run_sel: dict,
    run_def: dict,
    cash: float,
    commission: float,
    label_sel: str,
    period_title: str,
) -> go.Figure:
    eq_sel = run_sel["stats"]["_equity_curve"]["Equity"]
    eq_def = run_def["stats"]["_equity_curve"]["Equity"]
    eq_bh = eng.buy_and_hold_equity(run_sel["data"]["Close"], cash=cash, commission=commission)

    dd_sel = eng.compute_drawdown_series(eq_sel, cash)
    dd_def = eng.compute_drawdown_series(eq_def, cash)
    dd_bh = eng.compute_drawdown_series(eq_bh, cash)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        subplot_titles=(f"Tăng trưởng vốn (Equity Curve) – {period_title}", "Mức sụt giảm tài khoản (Drawdown %)"),
    )

    # Equity
    fig.add_trace(
        go.Scatter(x=eq_sel.index, y=eq_sel, name=label_sel, line=dict(color="#1E8449", width=2.4)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=eq_def.index, y=eq_def, name="BB mặc định (20, 2.0)", line=dict(color="#8E44AD", width=1.8, dash="dot")),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=eq_bh.index, y=eq_bh, name="Buy & Hold", line=dict(color="#566573", width=2.0, dash="dash")),
        row=1,
        col=1,
    )
    fig.add_hline(y=cash, line_width=1, line_dash="dot", line_color="#ABB2B9", row=1, col=1)

    # Drawdown
    fig.add_trace(
        go.Scatter(
            x=dd_sel.index,
            y=dd_sel,
            name=f"DD {label_sel}",
            line=dict(color="#1E8449", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(30, 132, 73, 0.14)",
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dd_def.index,
            y=dd_def,
            name="DD BB(20, 2.0)",
            line=dict(color="#8E44AD", width=1.3, dash="dot"),
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dd_bh.index,
            y=dd_bh,
            name="DD Buy & Hold",
            line=dict(color="#C0392B", width=1.8, dash="dash"),
            fill="tozeroy",
            fillcolor="rgba(192, 57, 43, 0.10)",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Giá trị tài khoản", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig.update_layout(
        hovermode="x unified",
        height=560,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig


def plot_heatmap_plotly(
    df_grid: pd.DataFrame,
    value_col: str,
    title: str,
    z_label: str,
    highlight_points: list[tuple[int, float, str, str]] | None = None,
) -> go.Figure:
    w_lo, w_hi, w_st = eng.SEARCH_SPACE_CFG["bb_window"]
    s_lo, s_hi, s_st = eng.SEARCH_SPACE_CFG["bb_std"]
    windows = list(range(w_lo, w_hi + 1, w_st))
    stds = list(np.round(np.arange(s_lo, s_hi + s_st / 2, s_st), 6))

    valid_df = df_grid[df_grid["valid"]] if "valid" in df_grid.columns else df_grid
    pv = valid_df.pivot_table(index="bb_std", columns="bb_window", values=value_col, aggfunc="mean")
    if set(pv.index).issubset(set(stds)) and len(pv.columns) > 6:
        pv = pv.reindex(index=stds, columns=windows)
    else:
        pv = pv.sort_index(axis=0).sort_index(axis=1)

    z = pv.to_numpy(dtype=float)
    text = np.where(np.isnan(z), "×", np.vectorize(lambda x: f"{x:.2f}")(np.nan_to_num(z)))

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[str(c) for c in pv.columns],
            y=[f"{r:g}" for r in pv.index],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 10},
            colorscale="RdYlGn",
            colorbar=dict(title=z_label),
            hovertemplate="bb_window: %{x}<br>bb_std: %{y}<br>" + z_label + ": %{z:.3f}<extra></extra>",
        )
    )

    if highlight_points:
        for w_pt, k_pt, lbl, clr in highlight_points:
            if w_pt in list(pv.columns) and round(k_pt, 6) in [round(float(y), 6) for y in pv.index]:
                fig.add_trace(
                    go.Scatter(
                        x=[str(w_pt)],
                        y=[f"{k_pt:g}"],
                        mode="markers+text",
                        name=lbl,
                        marker=dict(symbol="star", size=18, color=clr, line=dict(color="black", width=1.5)),
                        text=[lbl],
                        textposition="top center",
                    )
                )

    fig.update_layout(
        title=title,
        xaxis_title="bb_window (n – số phiên)",
        yaxis_title="bb_std (k – hệ số độ lệch chuẩn)",
        height=440,
        margin=dict(l=20, r=20, t=55, b=20),
        template="plotly_white",
    )
    return fig


# ============================================================
# TẢI DỮ LIỆU & THANH ĐIỀU KHIỂN SIDEBAR
# ============================================================
df_full, date_fmt, data_src, all_tickers = cached_load_data()

with st.sidebar:
    st.markdown("### 🎛️ Bảng điều khiển chiến lược")
    st.caption("Đổi mã hoặc tham số trực tiếp khi thuyết trình — biểu đồ tự cập nhật tức thì.")

    # Đưa 5 mã đối chứng lên đầu danh sách cho dễ bấm
    ordered_tickers = [t for t in eng.BENCHMARK_TICKERS if t in all_tickers] + [
        t for t in all_tickers if t not in eng.BENCHMARK_TICKERS
    ]
    ticker = st.selectbox(
        "1. Mã cổ phiếu (HOSE)",
        options=ordered_tickers,
        index=ordered_tickers.index("ACB") if "ACB" in ordered_tickers else 0,
        help="5 mã đầu là rổ đối chứng đa trạng thái thị trường trong bài nghiên cứu.",
    )

    preset = st.radio(
        "2. Bộ tham số Bollinger Bands",
        options=[
            "BB Tối ưu Validation (24, 1.25)",
            "BB Mặc định sách giáo khoa (20, 2.0)",
            "Tự động tối ưu theo mã đang chọn",
            "Tự chỉnh thủ công (Custom)",
        ],
        index=0,
    )

    st.divider()
    st.markdown("**3. Giả định thị trường**")
    commission_pct = st.slider(
        "Phí giao dịch mỗi chiều (%)",
        min_value=0.0,
        max_value=0.50,
        value=0.15,
        step=0.05,
        format="%.2f%%",
    )
    commission = commission_pct / 100.0

    use_adjusted = st.toggle("Dùng giá điều chỉnh (adj_*)", value=True)
    fitness = st.selectbox(
        "Tiêu chí tối ưu Hyperopt",
        options=["sharpe", "return"],
        format_func=lambda x: "Sharpe Ratio (Hiệu quả theo rủi ro)" if x == "sharpe" else "Total Return (%)",
    )
    rf_pct = st.number_input("Lãi suất phi rủi ro năm (%)", min_value=0.0, max_value=10.0, value=0.0, step=0.5)
    rf_annual = rf_pct / 100.0
    cash = eng.CASH

    # Xác định tham số hiện hành
    if preset == "BB Tối ưu Validation (24, 1.25)":
        sel_window, sel_std = 24, 1.25
        strategy_tag = "BB Tối ưu (24, 1.25)"
    elif preset == "BB Mặc định sách giáo khoa (20, 2.0)":
        sel_window, sel_std = 20, 2.0
        strategy_tag = "BB Mặc định (20, 2.0)"
    elif preset == "Tự động tối ưu theo mã đang chọn":
        _, auto_final, _, _, _ = cached_optimize_and_validate(
            ticker, use_adjusted, commission, fitness, eng.MAX_EVALS, cash, rf_annual
        )
        sel_window = int(auto_final["bb_window"])
        sel_std = float(auto_final["bb_std"])
        strategy_tag = f"BB Tối ưu {ticker} ({sel_window}, {sel_std:g})"
    else:
        sel_window = st.slider("bb_window (n – số phiên SMA)", 10, 60, 24, step=2)
        sel_std = st.slider("bb_std (k – độ lệch chuẩn)", 1.0, 3.0, 1.25, step=0.25)
        strategy_tag = f"BB Custom ({sel_window}, {sel_std:g})"

    selected_params = {"bb_window": sel_window, "bb_std": sel_std}
    st.info(
        f"**Đang chạy:** `{ticker}` | **`BB({sel_window}, {sel_std:g})`**\n\n"
        f"Phí: `{commission_pct:.2f}%/chiều` | Khớp lệnh: `Mở cửa t+1` | Long Only"
    )

# ============================================================
# CHẠY BACKTEST 3 KỲ CHO BỘ THAM SỐ ĐANG CHỌN & MẶC ĐỊNH
# ============================================================
df_stock = cached_prepare_stock(ticker, use_adjusted)

runs_sel = {}
runs_def = {}
eval_sel = {}
eval_def = {}

for p_name, (p_start, p_end) in eng.PERIODS.items():
    r_s = eng.run_strategy_on_period(df_stock, selected_params, p_start, p_end, cash=cash, commission=commission)
    r_d = eng.run_strategy_on_period(df_stock, eng.BB_DEFAULT, p_start, p_end, cash=cash, commission=commission)
    runs_sel[p_name] = r_s
    runs_def[p_name] = r_d
    eval_sel[p_name] = eng.evaluate_run(r_s, cash=cash, commission=commission, rf_annual=rf_annual)
    eval_def[p_name] = eng.evaluate_run(r_d, cash=cash, commission=commission, rf_annual=rf_annual)

# ============================================================
# HEADER CHÍNH (THAY SLIDE TIÊU ĐỀ)
# ============================================================
st.markdown(
    f"""
    <div class="hero-box">
        <h2>📈 Kiểm định & Tối ưu Chiến lược Bollinger Bands trên HOSE (2020–2023)</h2>
        <p>Mã phân tích: <b>{ticker}</b> &nbsp;|&nbsp; Chiến lược đang chiếu: <b>{strategy_tag}</b> &nbsp;|&nbsp;
        Nguyên tắc: <b>Mean Reversion (Long Only)</b> &nbsp;|&nbsp; Phí: <b>{commission_pct:.2f}%/chiều</b></p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 6 TAB THUYẾT TRÌNH TƯƠNG TÁC
# ============================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1️⃣ Tổng quan & KPI",
        "2️⃣ Giá & Tín hiệu Mua/Bán",
        "3️⃣ Equity & Drawdown",
        "4️⃣ Tối ưu Hyperopt & Độ nhạy",
        "5️⃣ Walk-Forward & 5 mã HOSE",
        "6️⃣ Kết luận & Tải báo cáo",
    ]
)

# ------------------------------------------------------------
# TAB 1: TỔNG QUAN & KPI
# ------------------------------------------------------------
with tab1:
    st.subheader(f"Mục tiêu nghiên cứu & Hiệu quả 3 giai đoạn — Mã {ticker}")

    c_goal1, c_goal2 = st.columns([1.35, 1])
    with c_goal1:
        st.markdown(
            """
            <div class="takeaway-card">
            <b>🎯 Mục tiêu cuối cùng:</b> Kiểm định khách quan xem chiến lược <b>Bollinger Bands (Mean Reversion, Long Only)</b>
            sau khi tối ưu tham số <code>(n, k)</code> bằng <b>Hyperopt TPE</b> trên dữ liệu quá khứ có tạo ra hiệu quả vượt trội
            (cả lợi nhuận lẫn hiệu quả điều chỉnh theo rủi ro) so với <b>Buy &amp; Hold</b> ở giai đoạn <b>ngoài mẫu (Out-of-Sample)</b> hay không.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_goal2:
        st.markdown(
            """
            <div class="takeaway-card">
            <b>⚙️ Quy tắc tín hiệu (không nhìn trước tương lai):</b><br>
            • <b>Mua (+1):</b> Giá đóng cửa cắt <b>lên dải dưới</b> (thoát vùng quá bán).<br>
            • <b>Bán (-1):</b> Giá đóng cửa cắt <b>lên dải trên</b> (chạm vùng quá mua).<br>
            • <b>Khớp lệnh:</b> Giá mở cửa phiên <code>t+1</code>; chừa 60 phiên warm-up đầu 2020.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Chỉ số nổi bật ở kỳ **Testing 2023 (Ngoài mẫu thật)**")
    ev_test = eval_sel["Testing"]
    bb_ret_t = ev_test.loc["Total Return [%]", "Chiến lược BB"]
    bh_ret_t = ev_test.loc["Total Return [%]", "Buy & Hold"]
    bb_sh_t = ev_test.loc["Sharpe Ratio", "Chiến lược BB"]
    bh_sh_t = ev_test.loc["Sharpe Ratio", "Buy & Hold"]
    bb_dd_t = ev_test.loc["Max. Drawdown [%]", "Chiến lược BB"]
    bh_dd_t = ev_test.loc["Max. Drawdown [%]", "Buy & Hold"]
    bb_tr_t = int(ev_test.loc["# Trades", "Chiến lược BB"])
    bb_exp_t = ev_test.loc["Exposure Time [%]", "Chiến lược BB"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Testing Return (BB)", fmt_pct(bb_ret_t), f"{bb_ret_t - bh_ret_t:+.2f}% vs B&H")
    k2.metric("Testing Return (B&H)", fmt_pct(bh_ret_t), "Chuẩn so sánh")
    k3.metric("Sharpe Ratio (BB)", fmt_num(bb_sh_t, 3), f"{bb_sh_t - bh_sh_t:+.3f} vs B&H")
    k4.metric(
        "Max Drawdown (BB)",
        fmt_pct(bb_dd_t),
        f"{bb_dd_t - bh_dd_t:+.2f}% (ít sụt hơn)" if bb_dd_t > bh_dd_t else f"{bb_dd_t - bh_dd_t:+.2f}% vs B&H",
    )
    k5.metric("Số lệnh / Tỷ lệ giữ cổ", f"{bb_tr_t} lệnh", f"Exposure {bb_exp_t:.1f}%")

    st.markdown("#### Bảng tổng hợp hiệu quả trên cả 3 giai đoạn (Train / Validation / Testing)")
    summary_rows = []
    for p_name in ["Training", "Validation", "Testing"]:
        s_ev = eval_sel[p_name]["Chiến lược BB"]
        d_ev = eval_def[p_name]["Chiến lược BB"]
        b_ev = eval_sel[p_name]["Buy & Hold"]
        for strat_label, ser in [
            (strategy_tag, s_ev),
            ("BB Mặc định (20, 2.0)", d_ev),
            ("Buy & Hold", b_ev),
        ]:
            summary_rows.append(
                {
                    "Giai đoạn": eng.PERIOD_LABELS[p_name],
                    "Chiến lược": strat_label,
                    "Total Return [%]": round(float(ser["Total Return [%]"]), 2),
                    "CAGR [%]": round(float(ser["CAGR [%]"]), 2) if pd.notna(ser["CAGR [%]"]) else np.nan,
                    "Volatility [%]": round(float(ser["Volatility (Ann.) [%]"]), 2),
                    "Sharpe": round(float(ser["Sharpe Ratio"]), 3) if pd.notna(ser["Sharpe Ratio"]) else np.nan,
                    "Sortino": round(float(ser["Sortino Ratio"]), 3) if pd.notna(ser["Sortino Ratio"]) else np.nan,
                    "Max DD [%]": round(float(ser["Max. Drawdown [%]"]), 2),
                    "# Trades": int(ser["# Trades"]),
                    "Win Rate [%]": round(float(ser["Win Rate [%]"]), 1) if pd.notna(ser["Win Rate [%]"]) else np.nan,
                    "Exposure [%]": round(float(ser["Exposure Time [%]"]), 1),
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, width="stretch", hide_index=True)

    # Biểu đồ cột so sánh nhanh 3 kỳ
    c_bar1, c_bar2 = st.columns(2)
    with c_bar1:
        fig_ret = go.Figure()
        for label, color in [
            (strategy_tag, "#1E8449"),
            ("BB Mặc định (20, 2.0)", "#8E44AD"),
            ("Buy & Hold", "#566573"),
        ]:
            sub = summary_df[summary_df["Chiến lược"] == label]
            fig_ret.add_trace(
                go.Bar(
                    x=["Training", "Validation", "Testing"],
                    y=sub["Total Return [%]"],
                    name=label,
                    marker_color=color,
                    text=sub["Total Return [%]"].map(lambda x: f"{x:+.1f}%"),
                    textposition="outside",
                )
            )
        fig_ret.update_layout(
            title="So sánh Total Return (%) qua 3 kỳ",
            barmode="group",
            height=370,
            margin=dict(l=20, r=20, t=45, b=20),
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.01),
        )
        st.plotly_chart(fig_ret, width="stretch")

    with c_bar2:
        fig_dd = go.Figure()
        for label, color in [
            (strategy_tag, "#1E8449"),
            ("BB Mặc định (20, 2.0)", "#8E44AD"),
            ("Buy & Hold", "#C0392B"),
        ]:
            sub = summary_df[summary_df["Chiến lược"] == label]
            fig_dd.add_trace(
                go.Bar(
                    x=["Training", "Validation", "Testing"],
                    y=sub["Max DD [%]"],
                    name=label,
                    marker_color=color,
                    text=sub["Max DD [%]"].map(lambda x: f"{x:.1f}%"),
                    textposition="outside",
                )
            )
        fig_dd.update_layout(
            title="So sánh Max Drawdown (%) (gần 0% càng an toàn)",
            barmode="group",
            height=370,
            margin=dict(l=20, r=20, t=45, b=20),
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.01),
        )
        st.plotly_chart(fig_dd, width="stretch")


# ------------------------------------------------------------
# TAB 2: GIÁ, BOLLINGER BANDS & TÍN HIỆU MUA/BÁN
# ------------------------------------------------------------
with tab2:
    st.subheader(f"Biểu đồ Giá, Dải Bollinger Bands & Điểm giao dịch — {ticker}")
    period_choice_p = st.radio(
        "Chọn giai đoạn hiển thị",
        options=["Testing", "Validation", "Training", "Toàn bộ 2020–2023"],
        horizontal=True,
        key="tab2_period",
    )

    if period_choice_p == "Toàn bộ 2020–2023":
        run_view = eng.run_strategy_on_period(
            df_stock, selected_params, eng.TRAIN_PERIOD[0], eng.TEST_PERIOD[1], cash=cash, commission=commission
        )
        title_p = f"{ticker} – Giá & BB({sel_window}, {sel_std:g}) toàn giai đoạn (03/04/2020 – 29/12/2023)"
    else:
        run_view = runs_sel[period_choice_p]
        title_p = f"{ticker} – Giá & BB({sel_window}, {sel_std:g}) – {eng.PERIOD_LABELS[period_choice_p]}"

    st.plotly_chart(plot_price_bb_plotly(df_stock, run_view, ticker, title_p), width="stretch")

    st.caption(
        "💡 **Điểm cần chỉ cho thầy trên biểu đồ:** Hãy zoom vào các nhịp tăng mạnh (ví dụ 2020–2021 hoặc nửa đầu 2023) — "
        "khi giá bám sát dải trên (**Riding Upper Band**), quy tắc Mean Reversion chốt lời ngay lần đầu chạm dải trên nên bỏ lỡ phần lớn con sóng tăng."
    )

    st.markdown("#### Danh sách giao dịch chi tiết")
    trades_df = run_view["stats"]["_trades"].copy()
    if trades_df.empty:
        st.warning("Chiến lược không phát sinh giao dịch nào trong giai đoạn này.")
    else:
        disp_trades = pd.DataFrame(
            {
                "Ngày mua": pd.to_datetime(trades_df["EntryTime"]).dt.strftime("%Y-%m-%d"),
                "Giá mua": trades_df["EntryPrice"].round(2),
                "Ngày bán": pd.to_datetime(trades_df["ExitTime"]).dt.strftime("%Y-%m-%d"),
                "Giá bán": trades_df["ExitPrice"].round(2),
                "Số ngày giữ": trades_df["Duration"].dt.days if hasattr(trades_df["Duration"], "dt") else trades_df["Duration"],
                "Lãi/Lỗ [%]": (trades_df["ReturnPct"] * 100).round(2),
                "PnL": trades_df["PnL"].round(0),
                "Đóng cuối kỳ": trades_df["ClosedAtEnd"] if "ClosedAtEnd" in trades_df.columns else False,
            }
        )
        st.dataframe(disp_trades, width="stretch", hide_index=True)


# ------------------------------------------------------------
# TAB 3: EQUITY CURVE & DRAWDOWN
# ------------------------------------------------------------
with tab3:
    st.subheader(f"So sánh đường vốn (Equity Curve) & Mức sụt giảm (Drawdown) — {ticker}")
    period_choice_eq = st.radio(
        "Chọn kỳ so sánh",
        options=["Testing", "Validation", "Training"],
        horizontal=True,
        key="tab3_period",
    )

    st.plotly_chart(
        plot_equity_drawdown_plotly(
            runs_sel[period_choice_eq],
            runs_def[period_choice_eq],
            cash=cash,
            commission=commission,
            label_sel=strategy_tag,
            period_title=eng.PERIOD_LABELS[period_choice_eq],
        ),
        width="stretch",
    )

    st.markdown(f"#### Bảng đối chiếu chi tiết các chỉ tiêu Quant — {eng.PERIOD_LABELS[period_choice_eq]}")
    ev_tbl = pd.DataFrame(
        {
            strategy_tag: eval_sel[period_choice_eq]["Chiến lược BB"],
            "BB Mặc định (20, 2.0)": eval_def[period_choice_eq]["Chiến lược BB"],
            "Buy & Hold": eval_sel[period_choice_eq]["Buy & Hold"],
        }
    )
    # Chuẩn hóa hiển thị
    display_rows = []
    for metric in eng.METRIC_ORDER:
        row = {"Chỉ tiêu": metric}
        for col in ev_tbl.columns:
            val = ev_tbl.loc[metric, col]
            if isinstance(val, pd.Timestamp):
                row[col] = val.strftime("%Y-%m-%d")
            elif isinstance(val, (int, float, np.number)):
                if pd.isna(val):
                    row[col] = "—"
                elif np.isinf(val):
                    row[col] = "∞"
                elif metric in ("Sessions", "# Trades"):
                    row[col] = f"{int(val)}"
                elif metric in ("Equity Start", "Equity Final"):
                    row[col] = f"{val:,.0f}"
                elif metric in ("Sharpe Ratio", "Sortino Ratio", "Profit Factor"):
                    row[col] = f"{val:.3f}"
                else:
                    row[col] = f"{val:.2f}"
            else:
                row[col] = str(val)
        display_rows.append(row)
    st.dataframe(pd.DataFrame(display_rows), width="stretch", hide_index=True)


# ------------------------------------------------------------
# TAB 4: TỐI ƯU HYPEROPT, FULL GRID SEARCH & ĐỘ NHẠY
# ------------------------------------------------------------
valid_cands_df = pd.DataFrame()
fee_df = pd.DataFrame()
sens_df = pd.DataFrame()
wfo_folds_df = pd.DataFrame()
multi_df = pd.DataFrame()

with tab4:
    st.subheader(f"Tối ưu Hyperopt TPE, đối chiếu Full Grid (234 tổ hợp) & Độ nhạy — {ticker}")
    st.caption(
        "Các phép chạy nặng được bật theo nhu cầu và tự động lưu cache — giúp việc đổi mã & kéo thanh trượt ở Tab 1–3 luôn tức thì (< 1 giây)."
    )

    col_opt_btn1, col_opt_btn2 = st.columns([1.2, 1.8])
    with col_opt_btn1:
        run_opt_now = st.toggle(
            "🚀 Chạy tối ưu Hyperopt TPE (100 lượt) + Độ nhạy",
            value=False,
            key="toggle_opt_tab4",
        )
    with col_opt_btn2:
        run_grid_now = st.checkbox(
            "Quét thêm Full Grid Search (234/234 tổ hợp trên Training)",
            value=False,
            disabled=not run_opt_now,
            help="Chứng minh Hyperopt TPE tiệm cận tối ưu toàn cục (lưu cache sau lần chạy đầu).",
        )

    if not run_opt_now:
        st.info(
            "👉 Bật nút **Chạy tối ưu Hyperopt TPE (100 lượt) + Độ nhạy** ở trên khi thuyết trình tới phần kiểm định Overfitting "
            "(chạy ~3–5 giây lần đầu, sau đó lưu cache tức thì)."
        )
    else:
        best_train, val_chosen, trials_df, valid_cands_df, select_note = cached_optimize_and_validate(
            ticker, use_adjusted, commission, fitness, eng.MAX_EVALS, cash, rf_annual
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tốt nhất Training (Hyperopt)", f"BB({best_train['bb_window']}, {best_train['bb_std']:g})" if best_train else "—")
        m2.metric("Chọn qua Validation (Robust)", f"BB({val_chosen['bb_window']}, {val_chosen['bb_std']:g})")
        valid_cnt = int(trials_df["valid"].sum())
        m3.metric("Lượt thử hợp lệ / Tổng", f"{valid_cnt} / {len(trials_df)}")
        if not valid_cands_df.empty:
            rank_corr = valid_cands_df["Training chỉ tiêu tối ưu"].rank().corr(
                valid_cands_df["Validation chỉ tiêu tối ưu"].rank()
            )
            m4.metric("Tương quan hạng Train↔Valid", fmt_num(rank_corr, 3), "Thấp → nhạy pha thị trường")
        else:
            m4.metric("Tương quan hạng Train↔Valid", "—")

        st.info(f"**Quy tắc chọn trên Validation:** {select_note}")

        fit_lbl = "Sharpe Ratio" if fitness == "sharpe" else "Total Return (%)"

        if run_grid_now:
            grid_best, grid_df = cached_full_grid(ticker, use_adjusted, commission, fitness, cash, rf_annual)
            highlights = []
            if grid_best:
                highlights.append((grid_best["bb_window"], grid_best["bb_std"], "Grid Best", "#2E86C1"))
            if best_train:
                highlights.append((best_train["bb_window"], best_train["bb_std"], "TPE Best", "#F1C40F"))
            st.plotly_chart(
                plot_heatmap_plotly(
                    grid_df,
                    "fitness_value",
                    f"{ticker} – Heatmap Full Grid Search 234/234 tổ hợp trên Training (× = không đạt MIN_TRADES=6)",
                    fit_lbl,
                    highlight_points=highlights,
                ),
                width="stretch",
            )
        else:
            highlights = [(best_train["bb_window"], best_train["bb_std"], "TPE Best", "#F1C40F")] if best_train else None
            st.plotly_chart(
                plot_heatmap_plotly(
                    trials_df,
                    "fitness_value",
                    f"{ticker} – Heatmap các tổ hợp Hyperopt TPE đã thử trên Training (ô trống = chưa thử/không hợp lệ)",
                    fit_lbl,
                    highlight_points=highlights,
                ),
                width="stretch",
            )

        with st.expander("📋 Xem bảng Top-10 ứng viên Training được chấm điểm trên Validation", expanded=False):
            if not valid_cands_df.empty:
                st.dataframe(valid_cands_df.round(3), width="stretch", hide_index=True)

        st.divider()
        st.markdown(f"#### Kiểm định độ bền vững: Độ nhạy Phí giao dịch & Vùng lân cận quanh `BB({sel_window}, {sel_std:g})`")
        fee_df, sens_df = cached_fee_and_param_sens(
            ticker, use_adjusted, sel_window, sel_std, commission, cash, rf_annual
        )

        c_s1, c_s2 = st.columns(2)
        with c_s1:
            fig_fee = go.Figure()
            for p_name, color in [("Training", "#2E86C1"), ("Validation", "#E67E22"), ("Testing", "#1E8449")]:
                sub = fee_df[fee_df["Kỳ"] == p_name]
                fig_fee.add_trace(
                    go.Scatter(
                        x=sub["Phí mỗi chiều [%]"],
                        y=sub["BB Return [%]"],
                        mode="lines+markers",
                        name=f"BB – {p_name}",
                        line=dict(color=color, width=2.2),
                    )
                )
            fig_fee.update_layout(
                title=f"Độ nhạy với Phí giao dịch (0% → 0.40%/chiều) – BB({sel_window}, {sel_std:g})",
                xaxis_title="Phí mỗi chiều (%)",
                yaxis_title="Total Return (%)",
                height=390,
                margin=dict(l=20, r=20, t=50, b=20),
                template="plotly_white",
                hovermode="x unified",
            )
            st.plotly_chart(fig_fee, width="stretch")

        with c_s2:
            sens_period = st.selectbox("Kỳ xem ma trận lân cận 5×5", ["Validation", "Training", "Testing"], index=0)
            sub_sens = sens_df[sens_df["Kỳ"] == sens_period]
            sens_col = "Sharpe" if fitness == "sharpe" else "Return [%]"
            pv_sens = sub_sens.pivot(index="bb_std", columns="bb_window", values=sens_col)
            fig_sens = go.Figure(
                data=go.Heatmap(
                    z=pv_sens.to_numpy(dtype=float),
                    x=[str(c) for c in pv_sens.columns],
                    y=[f"{r:g}" for r in pv_sens.index],
                    text=np.vectorize(lambda x: f"{x:.2f}")(pv_sens.to_numpy(dtype=float)),
                    texttemplate="%{text}",
                    colorscale="RdYlGn",
                    colorbar=dict(title=sens_col),
                )
            )
            fig_sens.update_layout(
                title=f"Độ nhạy tham số lân cận quanh ({sel_window}, {sel_std:g}) – Kỳ {sens_period}",
                xaxis_title="bb_window",
                yaxis_title="bb_std",
                height=350,
                margin=dict(l=20, r=20, t=45, b=20),
                template="plotly_white",
            )
            st.plotly_chart(fig_sens, width="stretch")


# ------------------------------------------------------------
# TAB 5: WALK-FORWARD & ĐỐI CHỨNG 5 MÃ HOSE
# ------------------------------------------------------------
with tab5:
    st.subheader("Kiểm định mở rộng: Walk-Forward Optimization & Đối chứng 5 mã HOSE")

    c_t5_1, c_t5_2 = st.columns(2)
    with c_t5_1:
        run_wfo_now = st.toggle(f"🔄 Chạy Walk-Forward (6 folds) cho {ticker}", value=False, key="toggle_wfo")
    with c_t5_2:
        run_multi_now = st.toggle("📊 Chạy đối chứng 5 mã HOSE (ACB, FPT, VNM, HPG, SSI)", value=False, key="toggle_multi")

    if not run_wfo_now and not run_multi_now:
        st.info(
            "👉 Bật từng nút ở trên khi thuyết trình tới phần **Walk-Forward** hoặc **Đối chứng 5 mã HOSE** "
            "(kết quả được tự động lưu cache ngay sau lần chạy đầu tiên)."
        )

    if run_wfo_now:
        st.markdown(f"#### A. Walk-Forward Optimization (Rolling 250 phiên Train → 126 phiên Test) — Mã {ticker}")
        wfo_folds_df, wfo_equity, wfo_bh_equity = cached_walk_forward(
            ticker, use_adjusted, commission, fitness, cash, rf_annual
        )
        m_wfo = eng.compute_metrics(wfo_equity, initial_capital=cash, rf_annual=rf_annual)
        m_wfo_bh = eng.compute_metrics(wfo_bh_equity, initial_capital=cash, rf_annual=rf_annual)
        n_unique_params = wfo_folds_df[["bb_window", "bb_std"]].dropna().drop_duplicates().shape[0]

        w1, w2, w3, w4 = st.columns(4)
        w1.metric("WFO Return (BB)", fmt_pct(m_wfo["Total Return [%]"]), f"B&H: {fmt_pct(m_wfo_bh['Total Return [%]'])}")
        w2.metric("WFO Max Drawdown (BB)", fmt_pct(m_wfo["Max. Drawdown [%]"]), f"B&H: {fmt_pct(m_wfo_bh['Max. Drawdown [%]'])}")
        w3.metric("WFO Sharpe (BB)", fmt_num(m_wfo["Sharpe Ratio"], 3), f"B&H: {fmt_num(m_wfo_bh['Sharpe Ratio'], 3)}")
        w4.metric("Số bộ tham số khác nhau", f"{n_unique_params} / {len(wfo_folds_df)} folds", "Thay đổi theo pha thị trường")

        fig_wfo = go.Figure()
        fig_wfo.add_trace(
            go.Scatter(x=wfo_equity.index, y=wfo_equity, name="WFO ngoài mẫu (BB)", line=dict(color="#8E44AD", width=2.4))
        )
        fig_wfo.add_trace(
            go.Scatter(x=wfo_bh_equity.index, y=wfo_bh_equity, name="Buy & Hold cùng kỳ", line=dict(color="#566573", width=2.0, dash="dash"))
        )
        fig_wfo.add_hline(y=cash, line_width=1, line_dash="dot", line_color="#ABB2B9")
        fig_wfo.update_layout(
            title=f"{ticker} – Đường vốn Walk-Forward ngoài mẫu nối {len(wfo_folds_df)} folds vs Buy & Hold",
            xaxis_title="Ngày",
            yaxis_title="Giá trị tài khoản",
            height=390,
            margin=dict(l=20, r=20, t=45, b=20),
            template="plotly_white",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.01),
        )
        st.plotly_chart(fig_wfo, width="stretch")

        with st.expander("📋 Xem chi tiết từng Fold của Walk-Forward", expanded=False):
            st.dataframe(wfo_folds_df.round(3), width="stretch", hide_index=True)

    if run_multi_now:
        st.divider()
        st.markdown("#### B. Đối chứng chéo 5 mã đại diện trên HOSE (`ACB, FPT, VNM, HPG, SSI`)")
        st.caption(
            "ACB (Ngân hàng – tăng ổn định) • FPT (Công nghệ – tăng trưởng bền) • VNM (Tiêu dùng – đi ngang/giảm nhẹ) • "
            "HPG (Thép – chu kỳ mạnh) • SSI (Chứng khoán – beta cao)."
        )

        multi_df = cached_multi_ticker(use_adjusted, commission, fitness, cash, rf_annual)

        cm1, cm2 = st.columns(2)
        with cm1:
            fig_m_ret = go.Figure()
            for col_name, lbl, clr in [
                ("Test23 BB Opt Return [%]", "BB tối ưu", "#1E8449"),
                ("Test23 BB(20/2) Return [%]", "BB mặc định (20/2)", "#8E44AD"),
                ("Test23 B&H Return [%]", "Buy & Hold", "#566573"),
            ]:
                fig_m_ret.add_trace(
                    go.Bar(
                        x=multi_df["Mã"],
                        y=multi_df[col_name],
                        name=lbl,
                        marker_color=clr,
                        text=multi_df[col_name].map(lambda x: f"{x:+.1f}%"),
                        textposition="outside",
                    )
                )
            fig_m_ret.update_layout(
                title="Testing 2023: Total Return (%) — 5 mã HOSE",
                barmode="group",
                height=400,
                margin=dict(l=20, r=20, t=45, b=20),
                template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.01),
            )
            st.plotly_chart(fig_m_ret, width="stretch")

        with cm2:
            fig_m_dd = go.Figure()
            for col_name, lbl, clr in [
                ("Test23 BB Opt MaxDD [%]", "BB tối ưu", "#1E8449"),
                ("Test23 BB(20/2) MaxDD [%]", "BB mặc định (20/2)", "#8E44AD"),
                ("Test23 B&H MaxDD [%]", "Buy & Hold", "#C0392B"),
            ]:
                fig_m_dd.add_trace(
                    go.Bar(
                        x=multi_df["Mã"],
                        y=multi_df[col_name],
                        name=lbl,
                        marker_color=clr,
                        text=multi_df[col_name].map(lambda x: f"{x:.1f}%"),
                        textposition="outside",
                    )
                )
            fig_m_dd.update_layout(
                title="Testing 2023: Max Drawdown (%) — 5 mã HOSE (gần 0% tốt hơn)",
                barmode="group",
                height=400,
                margin=dict(l=20, r=20, t=45, b=20),
                template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.01),
            )
            st.plotly_chart(fig_m_dd, width="stretch")

        avg_opt = multi_df["Test23 BB Opt Return [%]"].mean()
        avg_def = multi_df["Test23 BB(20/2) Return [%]"].mean()
        avg_bh = multi_df["Test23 B&H Return [%]"].mean()
        n_lower_dd = int((multi_df["Test23 BB Opt MaxDD [%]"] > multi_df["Test23 B&H MaxDD [%]"]).sum())
        st.success(
            f"**Tổng hợp 5 mã trên Testing 2023:** Return TB của **Buy & Hold = {avg_bh:+.2f}%** vượt xa "
            f"**BB tối ưu ({avg_opt:+.2f}%)** và **BB mặc định ({avg_def:+.2f}%)**; "
            f"tuy nhiên **BB tối ưu giảm Max Drawdown ở {n_lower_dd}/{len(multi_df)} mã** so với Buy & Hold."
        )
        st.dataframe(multi_df.round(2), width="stretch", hide_index=True)


# ------------------------------------------------------------
# TAB 6: KẾT LUẬN, GIẢ ĐỊNH & XUẤT BÁO CÁO EXCEL
# ------------------------------------------------------------
with tab6:
    st.subheader("Kết luận nghiên cứu, Giả định mô phỏng & Hướng cải tiến")

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown(
            """
            ### 1. Trả lời câu hỏi *"Bollinger Bands có thắng Buy & Hold không?"*
            1. **Về lợi nhuận tuyệt đối (`Total Return`):** Chiến lược BB thuần (*Mean Reversion*, bán ngay khi chạm dải trên)
               **KHÔNG thắng Buy & Hold** trong thị trường có xu hướng tăng — thể hiện rõ trên cả `ACB` (Train, Test 2023, WFO)
               lẫn toàn bộ `5/5` mã HOSE đối chứng năm 2023.
            2. **Về kiểm soát rủi ro (`Max Drawdown`) & thị trường giảm:** Ưu điểm lớn nhất của BB là **hạ mạnh mức sụt giảm tài khoản**
               (giảm MaxDD trên WFO và `5/5` mã năm 2023; hạn chế thua lỗ năm `2022` nhờ tỷ lệ nắm giữ tiền mặt cao).
            3. **Về tối ưu tham số bằng Hyperopt:** Không tồn tại một bộ `(n, k)` cố định tối ưu cho mọi điều kiện thị trường
               do hiện tượng **Regime Shift** (2020–2021 tăng nóng → 2022 giảm mạnh → 2023 hồi phục).
            """
        )

    with col_c2:
        st.markdown(
            """
            ### 2. Giả định, Hạn chế & Hướng cải tiến
            * **Giả định mô phỏng:** Khớp lệnh tại giá mở cửa `t+1`, không trượt giá, phí cố định hai chiều (`0.15%`),
              chưa tách riêng thuế bán `0.1%`, lãi suất phi rủi ro mặc định `RF = 0%`.
            * **Hạn chế thị trường VN:** Chưa mô phỏng lô chẵn 100 cổ phiếu, chu kỳ thanh toán `T+2.5`, biên độ trần/sàn ±7% và thanh khoản.
            * **Rủi ro mẫu nhỏ:** Số lệnh trên Testing mỏng (3–6 lệnh/năm); cần đọc đồng thời cùng WFO và đối chứng 5 mã.
            * **Hướng phát triển tiếp theo:**
              - Bán khi giá **cắt xuống lại từ trên dải trên** để khắc phục *Riding Upper Band*.
              - Bổ sung **Stop-Loss** tránh "bắt dao rơi" ở cổ phiếu chu kỳ (`HPG`, `SSI`) hoặc suy giảm (`VNM`).
              - Dùng **VNINDEX** làm bộ lọc xu hướng thị trường chung.
            """
        )

    st.divider()
    st.markdown("### 📥 Tải nhanh báo cáo Excel cho cấu hình hiện tại")
    trades_all = pd.concat(
        [
            runs_sel[p]["stats"]["_trades"].assign(Kỳ=p)
            for p in ["Training", "Validation", "Testing"]
            if not runs_sel[p]["stats"]["_trades"].empty
        ],
        ignore_index=True,
    ) if any(not runs_sel[p]["stats"]["_trades"].empty for p in ["Training", "Validation", "Testing"]) else pd.DataFrame()

    excel_bytes = eng.build_excel_bytes(
        {
            "Summary_3_Periods": (summary_df, False),
            "Trades": (trades_all, False),
            "Valid_Candidates": (valid_cands_df, False),
            "Fee_Sensitivity": (fee_df, False),
            "Param_Sensitivity": (sens_df, False),
            "WFO_Folds": (wfo_folds_df, False),
            "Multi_Ticker_5": (multi_df, False),
        }
    )
    st.download_button(
        label=f"⬇️ Tải file Excel kết quả ({ticker}_BB_{sel_window}_{sel_std:g}.xlsx)",
        data=excel_bytes,
        file_name=f"BB_backtest_{ticker}_{sel_window}_{sel_std:g}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )
