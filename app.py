"""
Ứng dụng Streamlit thuyết trình Chiến lược Đầu tư Combined:
  BOLLINGER BANDS + ADX(14) & DANH MỤC TOP 5 HOSE (MINIMUM VARIANCE)
Thay thế Slide tĩnh — trực quan hóa cả Tư duy Chiến lược (Strategy Blueprint + Live X-Ray)
lẫn Kết quả & Kiểm định Ngoài mẫu (đồng bộ 100% với Nhóm_5_Chỉ_báo_BollingerBands.ipynb).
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
# CẤU HÌNH TRANG & CSS TRÌNH CHIẾU (SÁNG, SẮC NÉT TRÊN MÁY CHIẾU)
# ============================================================
st.set_page_config(
    page_title="BB + ADX & Top-5 HOSE Portfolio Strategy Dashboard",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.3rem; padding-bottom: 2.5rem; }
    [data-testid="stMetricValue"] { font-size: 1.48rem; font-weight: 700; }
    [data-testid="stMetricLabel"] { font-size: 0.90rem; font-weight: 600; color: #34495E; }
    .hero-box {
        background: linear-gradient(135deg, #154360 0%, #1F618D 55%, #2471A3 100%);
        color: white;
        padding: 1.15rem 1.45rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .hero-box h2 { margin: 0 0 0.25rem 0; color: white; font-size: 1.45rem; }
    .hero-box p { margin: 0; color: #EBF5FB; font-size: 0.95rem; }
    .step-card {
        background: #F8FAFC;
        border: 1px solid #D6EAF8;
        border-top: 4px solid #1B4F72;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        height: 100%;
    }
    .step-card h4 { margin: 0 0 0.4rem 0; color: #154360; font-size: 1.02rem; }
    .step-card p, .step-card li { font-size: 0.90rem; color: #2C3E50; margin-bottom: 0.25rem; }
    .rule-banner {
        background: #FEF9E7;
        border-left: 4px solid #D4AC0D;
        padding: 0.8rem 1rem;
        border-radius: 6px;
        margin: 0.5rem 0 0.9rem 0;
        font-size: 0.92rem;
    }
    .strategy-pill {
        display: inline-block;
        background: #EBF5FB;
        color: #154360;
        border: 1px solid #AED6F1;
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-bottom: 0.3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# CACHE TẢI DỮ LIỆU & TÍNH TOÁN
# ============================================================
@st.cache_data(show_spinner="Đang chuẩn hóa dữ liệu toàn thị trường HOSE (99 mã + VNINDEX)...")
def cached_market(use_adjusted: bool):
    df_full, date_fmt, src = eng.load_raw_data()
    panel, mkt, vnindex = eng.build_panel_and_market(df_full, date_fmt, use_adjusted_price=use_adjusted)
    return panel, mkt, vnindex, src


@st.cache_data(show_spinner=False)
def cached_portfolio_suite(
    use_adjusted: bool,
    bb_window: int,
    bb_std: float,
    adx_threshold: int,
    w_bb: float,
    top_n: int,
    max_w: float,
    liq_drop_pct: int,
    commission: float,
    rf_annual: float,
):
    _, mkt, vnindex, _ = cached_market(use_adjusted)
    cfg_bb = {"bb_window": bb_window, "bb_std": bb_std, "adx_threshold": adx_threshold, "w_bb": w_bb}
    cfg_rm = dict(eng.RM_BEST_CFG)

    curves, logs = {}, {}
    for p_name, (s, e) in eng.PERIODS.items():
        curves[(p_name, eng.BB_LABEL)], logs[(p_name, eng.BB_LABEL)] = eng.portfolio_backtest(
            mkt, cfg_bb, s, e, equal=False, commission=commission, top_n=top_n, max_w=max_w, liq_drop_pct=liq_drop_pct
        )
        curves[(p_name, eng.EW_LABEL)], logs[(p_name, eng.EW_LABEL)] = eng.portfolio_backtest(
            mkt, cfg_bb, s, e, equal=True, commission=commission, top_n=top_n, max_w=max_w, liq_drop_pct=liq_drop_pct
        )
        curves[(p_name, eng.RM_LABEL)], logs[(p_name, eng.RM_LABEL)] = eng.portfolio_backtest(
            mkt, cfg_rm, s, e, equal=False, commission=commission, top_n=top_n, max_w=max_w, liq_drop_pct=liq_drop_pct
        )
        curves[(p_name, eng.VNI_LABEL)] = eng.buy_and_hold_equity(vnindex.loc[s:e], commission=commission)

    # Chạy thêm toàn kỳ 2020–2023 để lấy lịch sử held từng tháng cho Tab 2 (X-Quang Quyết định)
    full_eq, full_log = eng.portfolio_backtest(
        mkt,
        cfg_bb,
        eng.TRAIN_PERIOD[0],
        eng.TEST_PERIOD[1],
        equal=False,
        commission=commission,
        top_n=top_n,
        max_w=max_w,
        liq_drop_pct=liq_drop_pct,
    )

    summary_rows = []
    for p_name in ["Training", "Validation", "Testing"]:
        for lbl in [eng.BB_LABEL, eng.EW_LABEL, eng.RM_LABEL, eng.VNI_LABEL]:
            m = eng.compute_metrics(curves[(p_name, lbl)], initial_capital=eng.CASH, rf_annual=rf_annual)
            to_val = logs[(p_name, lbl)]["Vòng quay"].mean() * 100 if (p_name, lbl) in logs and not logs[(p_name, lbl)].empty else np.nan
            summary_rows.append(
                {
                    "Giai đoạn": p_name,
                    "Chiến lược": lbl,
                    "Equity Final": m["Equity Final"],
                    "Total Return [%]": m["Total Return [%]"],
                    "CAGR [%]": m["CAGR [%]"],
                    "Volatility [%]": m["Volatility (Ann.) [%]"],
                    "Sharpe": m["Sharpe Ratio"],
                    "Sortino": m["Sortino Ratio"],
                    "Max DD [%]": m["Max. Drawdown [%]"],
                    "Vòng quay TB/tháng [%]": to_val,
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    return curves, logs, summary_df, full_eq, full_log


@st.cache_data(show_spinner="Đang quét Grid Search 44 bộ tham số (32 BB+ADX + 12 RSI+MACD)...")
def cached_port_grid_search(use_adjusted: bool, commission: float, top_n: int, max_w: float, rf_annual: float):
    _, mkt, _, _ = cached_market(use_adjusted)
    best_bb, df_bb = eng.portfolio_grid_search(
        mkt, eng.PORT_GRID, eng.TRAIN_PERIOD, eng.VALID_PERIOD, commission=commission, top_n=top_n, max_w=max_w, rf_annual=rf_annual
    )
    best_rm, df_rm = eng.portfolio_grid_search(
        mkt, eng.RM_GRID, eng.TRAIN_PERIOD, eng.VALID_PERIOD, commission=commission, top_n=top_n, max_w=max_w, rf_annual=rf_annual
    )
    return best_bb, df_bb, best_rm, df_rm


@st.cache_data(show_spinner="Đang chạy Walk-Forward 18 tháng (3 giai đoạn, tối ưu lại từng fold)...")
def cached_port_wfo(use_adjusted: bool, commission: float, top_n: int, max_w: float, rf_annual: float):
    _, mkt, vnindex, _ = cached_market(use_adjusted)
    return eng.portfolio_walk_forward(mkt, vnindex, commission=commission, top_n=top_n, max_w=max_w, rf_annual=rf_annual)


@st.cache_data(show_spinner="Đang chạy kiểm thử Anti-Lookahead (nhiễu dữ liệu tương lai)...")
def cached_anti_lookahead(use_adjusted: bool, bb_window: int, bb_std: float, adx_threshold: int, w_bb: float):
    panel, mkt, _, _ = cached_market(use_adjusted)
    cfg_bb = {"bb_window": bb_window, "bb_std": bb_std, "adx_threshold": adx_threshold, "w_bb": w_bb}
    return eng.run_anti_lookahead_test(panel, mkt, cfg_bb, dict(eng.RM_BEST_CFG))


# ============================================================
# TIỆN ÍCH ĐỊNH DẠNG & BIỂU ĐỒ PLOTLY
# ============================================================
def fmt_pct(v) -> str:
    return "—" if pd.isna(v) else f"{v:+.2f}%"


def fmt_num(v, digits=2) -> str:
    if pd.isna(v):
        return "—"
    if np.isinf(v):
        return "∞"
    return f"{v:.{digits}f}"


def plot_strategy_architecture_diagram(bb_w: int, bb_k: float, adx_thr: int, w_bb: float, top_n: int, max_w: float) -> go.Figure:
    """Vẽ sơ đồ kiến trúc 2 tầng của Chiến lược đầu tư Combined (BB+ADX → Top 5 → Min Variance)."""
    fig = go.Figure()
    boxes = [
        (0.02, 0.24, 0.56, 0.92, "#EBF5FB", "#1B4F72",
         "<b>BƯỚC 1: LỌC RỔ 99 MÃ HOSE</b><br>Cuối mỗi tháng T<br>• Đủ 60 phiên lịch sử<br>• Loại 20% thanh khoản thấp nhất"),
        (0.28, 0.52, 0.56, 0.92, "#FEF9E7", "#B7950B",
         f"<b>BƯỚC 2: TÍN HIỆU BB + ADX</b><br>• Bật khỏi dải dưới: 0 &lt; %B &lt; 0.5<br>• BB({bb_w}, {bb_k:g}) &amp; ADX(14)<br>• <b>Chặn dao rơi:</b> ADX≥{adx_thr} &amp; −DI&gt;+DI"),
        (0.56, 0.78, 0.56, 0.92, "#EAFAF1", "#1E8449",
         f"<b>BƯỚC 3: XẾP HẠNG &amp; GIỮ MÃ</b><br>• Mã cũ chỉ bán khi %B≥1 / ADX xấu<br>• Score = {w_bb:g}·Rank(1−%B) + {1-w_bb:g}·Rank(DI)<br>• Chọn tối đa <b>Top {top_n}</b> (giảm Turnover)"),
        (0.82, 0.99, 0.56, 0.92, "#F5EEF8", "#7D3C98",
         f"<b>BƯỚC 4: PHÂN BỔ VỐN</b><br>• <b>Minimum Variance</b><br>• Ledoit–Wolf (60 phiên)<br>• Trần <b>≤ {int(max_w*100)}%/mã</b>, dư → Tiền"),
        (0.18, 0.82, 0.08, 0.36, "#FDEDEC", "#922B21",
         "<b>CƠ CHẾ KHỚP LỆNH &amp; QUẢN TRỊ RỦI RO THỰC TẾ (ANTI-LOOKAHEAD)</b><br>"
         "• Tín hiệu chốt cuối ngày <b>T</b> → Khớp ở <b>Giá mở cửa phiên T+1</b> (phí 0.15%/chiều, tính vốn sau phí bằng giải phương trình Brentq)<br>"
         "• Kiểm soát thanh khoản đột biến: Mã mới có <code>Volume = 0</code> → không mua (giữ tiền mặt); Mã đang giữ có <code>Volume = 0</code> → hoãn tái cân bằng"),
    ]
    for x0, x1, y0, y1, bg, border, txt in boxes:
        fig.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            fillcolor=bg,
            line=dict(color=border, width=2),
        )
        fig.add_annotation(
            x=(x0 + x1) / 2,
            y=(y0 + y1) / 2,
            text=txt,
            showarrow=False,
            font=dict(size=11.5, color="#1C2833"),
            align="center",
        )

    # Mũi tên nối ngang giữa 4 bước
    for x_start, x_end in [(0.24, 0.28), (0.52, 0.56), (0.78, 0.82)]:
        fig.add_annotation(
            x=x_end,
            y=0.74,
            ax=x_start,
            ay=0.74,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.3,
            arrowwidth=2.2,
            arrowcolor="#1B4F72",
        )
    # Mũi tên xuống khối khớp lệnh
    fig.add_annotation(
        x=0.50,
        y=0.36,
        ax=0.90,
        ay=0.56,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=3,
        arrowsize=1.2,
        arrowwidth=1.8,
        arrowcolor="#922B21",
    )

    fig.update_xaxes(range=[0, 1], visible=False)
    fig.update_yaxes(range=[0, 1], visible=False)
    fig.update_layout(
        height=310,
        margin=dict(l=5, r=5, t=10, b=5),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    return fig


def plot_bb_adx_stock_chart(
    df_stock: pd.DataFrame,
    params_adx: dict,
    run_adx: dict | None,
    ticker: str,
    start_ts,
    end_ts,
    title: str,
) -> go.Figure:
    """Biểu đồ 2 tầng đồng bộ: Tầng 1 Giá + BB + Điểm Mua/Bán & Điểm bị ADX chặn; Tầng 2 ADX(14), +DI, −DI."""
    sig_df = eng.explain_single_stock_signals(df_stock, params_adx).loc[start_ts:end_ts]
    thr = float(params_adx["adx_threshold"])

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.66, 0.34],
        subplot_titles=(title, f"Bộ lọc xu hướng ADX(14), +DI, −DI (Vùng đỏ = ADX ≥ {thr:g} & −DI > +DI → Chặn mua / Cắt lỗ)"),
    )

    # Tô vùng đỏ những ngày có StrongDown ở cả 2 tầng
    sd = sig_df["StrongDown"].fillna(False)
    in_seg = False
    seg_start = None
    for dt, flag in sd.items():
        if flag and not in_seg:
            in_seg = True
            seg_start = dt
        elif not flag and in_seg:
            fig.add_vrect(x0=seg_start, x1=dt, fillcolor="rgba(231, 76, 60, 0.12)", line_width=0, row="all", col=1)
            in_seg = False
    if in_seg and seg_start is not None:
        fig.add_vrect(x0=seg_start, x1=sig_df.index[-1], fillcolor="rgba(231, 76, 60, 0.12)", line_width=0, row="all", col=1)

    # Tầng 1: Giá + BB
    fig.add_trace(
        go.Scatter(x=sig_df.index, y=sig_df["BB_Upper"], name="Dải trên BB", line=dict(color="rgba(231,76,60,0.7)", width=1.2, dash="dot")),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=sig_df.index,
            y=sig_df["BB_Lower"],
            name="Dải dưới BB",
            line=dict(color="rgba(39,174,96,0.7)", width=1.2, dash="dot"),
            fill="tonexty",
            fillcolor="rgba(52,152,219,0.07)",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=sig_df.index, y=sig_df["BB_Middle"], name=f"SMA {params_adx['bb_window']}", line=dict(color="#F39C12", width=1.3, dash="dash")),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=sig_df.index, y=sig_df["Close"], name=f"Giá {ticker}", line=dict(color="#154360", width=2.0)),
        row=1,
        col=1,
    )

    # Điểm BB thuần muốn mua nhưng bị ADX chặn lại
    blocked = sig_df[sig_df["ADX_Blocked_Buy"]]
    if not blocked.empty:
        fig.add_trace(
            go.Scatter(
                x=blocked.index,
                y=blocked["Close"],
                mode="markers",
                name="⛔ BB muốn mua nhưng ADX chặn",
                marker=dict(symbol="x", size=12, color="#C0392B", line=dict(width=2, color="#922B21")),
            ),
            row=1,
            col=1,
        )

    if run_adx is not None:
        trades = run_adx["stats"]["_trades"]
        if len(trades):
            fig.add_trace(
                go.Scatter(
                    x=trades["EntryTime"],
                    y=trades["EntryPrice"],
                    mode="markers",
                    name="▲ Mua (BB+ADX)",
                    marker=dict(symbol="triangle-up", size=12, color="#1E8449", line=dict(width=1, color="white")),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=trades["ExitTime"],
                    y=trades["ExitPrice"],
                    mode="markers",
                    name="▼ Bán (Chốt lời / Cắt lỗ ADX)",
                    marker=dict(symbol="triangle-down", size=12, color="#C0392B", line=dict(width=1, color="white")),
                ),
                row=1,
                col=1,
            )

    # Tầng 2: ADX, +DI, -DI
    fig.add_trace(go.Scatter(x=sig_df.index, y=sig_df["ADX"], name="ADX(14)", line=dict(color="#1C2833", width=2.0)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sig_df.index, y=sig_df["+DI"], name="+DI (Lực tăng)", line=dict(color="#27AE60", width=1.4)), row=2, col=1)
    fig.add_trace(go.Scatter(x=sig_df.index, y=sig_df["-DI"], name="−DI (Lực giảm)", line=dict(color="#E74C3C", width=1.4)), row=2, col=1)
    fig.add_hline(y=thr, line_dash="dash", line_color="#922B21", annotation_text=f"Ngưỡng ADX = {thr:g}", row=2, col=1)

    fig.update_yaxes(title_text="Giá", row=1, col=1)
    fig.update_yaxes(title_text="ADX / DI", row=2, col=1)
    fig.update_layout(
        height=580,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig


def plot_portfolio_equity_drawdown(curves_period: dict[str, pd.Series], title: str) -> go.Figure:
    styles = {
        eng.BB_LABEL: ("#1E8449", 2.6, "solid"),
        eng.EW_LABEL: ("#2E86C1", 2.0, "dot"),
        eng.RM_LABEL: ("#D35400", 2.0, "dashdot"),
        eng.VNI_LABEL: ("#566573", 2.0, "dash"),
    }
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        subplot_titles=(f"Tăng trưởng vốn (Gốc = 100) – {title}", "Mức sụt giảm tài khoản (Drawdown %)"),
    )
    for lbl, eq in curves_period.items():
        clr, wd, dsh = styles.get(lbl, ("#333", 2.0, "solid"))
        norm_eq = eq / eng.CASH * 100.0
        dd = eng.compute_drawdown_series(eq, eng.CASH)
        fig.add_trace(
            go.Scatter(x=norm_eq.index, y=norm_eq, name=lbl, line=dict(color=clr, width=wd, dash=dsh)),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=dd.index, y=dd, name=f"DD {lbl}", line=dict(color=clr, width=1.6, dash=dsh), showlegend=False),
            row=2,
            col=1,
        )
    fig.add_hline(y=100, line_dash="dot", line_color="#ABB2B9", row=1, col=1)
    fig.update_yaxes(title_text="Chỉ số vốn (Gốc=100)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig.update_layout(
        height=560,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
        template="plotly_white",
    )
    return fig


# ============================================================
# SIDEBAR ĐIỀU KHIỂN THAM SỐ CHIẾN LƯỢC COMBINED
# ============================================================
panel, mkt, vnindex, data_src = cached_market(use_adjusted=True)

with st.sidebar:
    st.markdown("### 🧭 Điều khiển Chiến lược Combined")
    st.caption("Mặc định khớp 100% bộ tham số tối ưu trong Notebook Bước 13; kéo để kiểm chứng trực tiếp trước thầy.")

    use_adjusted = st.toggle("Dùng giá điều chỉnh (adj_*)", value=True)
    if not use_adjusted:
        panel, mkt, vnindex, data_src = cached_market(use_adjusted=False)

    st.markdown("**1. Tham số Danh mục Top 5 (`BB + ADX`)**")
    port_preset = st.radio(
        "Chế độ tham số Danh mục",
        ["Tối ưu Bước 13 (BB 20/1.0, ADX≥45, w=1.0)", "Tự chỉnh thủ công (Custom)"],
        index=0,
    )
    if port_preset.startswith("Tối ưu"):
        p_bb_w, p_bb_k, p_adx_thr, p_w_bb = 20, 1.0, 45, 1.0
        p_top_n, p_max_w, p_liq_drop = 5, 0.30, 20
    else:
        p_bb_w = st.select_slider("bb_window (n)", options=[14, 18, 20, 24, 26, 30], value=20)
        p_bb_k = st.select_slider("bb_std (k)", options=[1.0, 1.25, 1.5, 2.0, 2.5], value=1.0)
        p_adx_thr = st.slider("Ngưỡng ADX giảm mạnh", 15, 60, 45, step=5)
        p_w_bb = st.slider("Trọng số BB (w_bb)", 0.0, 1.0, 1.0, step=0.1, help="1.0 = thuần %B; 0.5 = 50% BB + 50% (+DI − −DI)")
        p_top_n = st.slider("Số mã tối đa (Top N)", 3, 10, 5, step=1)
        p_max_w = st.slider("Trần tỷ trọng mỗi mã (%)", 20, 50, 30, step=5) / 100.0
        p_liq_drop = st.slider("Loại % thanh khoản thấp nhất", 0, 40, 20, step=5)

    st.divider()
    st.markdown("**2. Tham số Đơn mã (`ACB` – `BB + ADX`)**")
    single_ticker = st.selectbox(
        "Mã đơn lẻ so sánh ở Tab 3",
        options=["ACB", "FPT", "VNM", "HPG", "SSI"] + [t for t in sorted(panel.keys()) if t not in ("ACB", "FPT", "VNM", "HPG", "SSI")],
        index=0,
    )
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        s_bb_w = st.number_input("BB window", min_value=10, max_value=60, value=18, step=2)
    with c_s2:
        s_bb_k = st.number_input("BB std", min_value=1.0, max_value=3.0, value=1.25, step=0.25)
    s_adx_thr = st.slider("ADX chặn giảm (đơn mã)", 15, 55, 35, step=5)

    st.divider()
    st.markdown("**3. Chi phí & Giả định**")
    commission_pct = st.slider("Phí giao dịch mỗi chiều (%)", 0.0, 0.50, 0.15, step=0.05, format="%.2f%%")
    commission = commission_pct / 100.0
    rf_annual = st.number_input("Lãi suất phi rủi ro năm (%)", 0.0, 10.0, 0.0, step=0.5) / 100.0

    st.info(
        f"**Danh mục Top {p_top_n}:** `BB({p_bb_w}, {p_bb_k:g})` | `ADX≥{p_adx_thr}` | `w_bb={p_w_bb:g}` | Trần `{int(p_max_w*100)}%`\n\n"
        f"**Đơn mã {single_ticker}:** `BB({int(s_bb_w)}, {s_bb_k:g})` + `ADX≥{s_adx_thr}`"
    )

# Chạy bộ danh mục cho cấu hình hiện tại (rất nhanh ~0.6s và có cache)
port_curves, port_logs, port_summary_df, full_port_eq, full_port_log = cached_portfolio_suite(
    use_adjusted, int(p_bb_w), float(p_bb_k), int(p_adx_thr), float(p_w_bb), int(p_top_n), float(p_max_w), int(p_liq_drop), commission, rf_annual
)

# ============================================================
# HERO HEADER
# ============================================================
st.markdown(
    f"""
    <div class="hero-box">
        <h2>🧭 Chiến lược Đầu tư Combined: Bollinger Bands + ADX(14) &amp; Danh mục Top {p_top_n} HOSE</h2>
        <p>Rổ <b>{len(panel)} mã HOSE</b> (2020–2023) &nbsp;|&nbsp; Tín hiệu: <b>Mean Reversion + Bộ lọc xu hướng ADX</b> &nbsp;|&nbsp;
        Phân bổ: <b>Minimum Variance (Ledoit–Wolf, trần {int(p_max_w*100)}%)</b> &nbsp;|&nbsp; Đối chứng: <b>RSI+MACD &amp; VNINDEX</b></p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 6 TAB THUYẾT TRÌNH (TỪ CHIẾN LƯỢC → X-QUANG → KẾT QUẢ & KIỂM ĐỊNH)
# ============================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1️⃣ Bản thiết kế Chiến lược",
        "2️⃣ X-Quang Quyết định Tháng",
        "3️⃣ Đơn mã: BB vs BB+ADX",
        "4️⃣ Hiệu quả Danh mục & Turnover",
        "5️⃣ Kiểm định: Grid, WFO & Lookahead",
        "6️⃣ Đánh giá & Tải Excel",
    ]
)

# ------------------------------------------------------------
# TAB 1: BẢN THIẾT KẾ CHIẾN LƯỢC ĐẦU TƯ (STRATEGY BLUEPRINT)
# ------------------------------------------------------------
with tab1:
    st.subheader("Tư duy & Kiến trúc Chiến lược Đầu tư 2 Tầng (Strategy Blueprint)")

    st.markdown(
        """
        <div>
            <span class="strategy-pill">🎯 Triết lý: Hồi quy trung bình có kiểm soát rủi ro</span>
            <span class="strategy-pill">🛡️ Chống "bắt dao rơi": Bộ lọc ADX(14) + DI</span>
            <span class="strategy-pill">🔄 Giảm Turnover: Giữ mã đang chạy đến tín hiệu bán</span>
            <span class="strategy-pill">⚖️ Quản trị rủi ro danh mục: Minimum Variance (Ledoit–Wolf)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.plotly_chart(
        plot_strategy_architecture_diagram(int(p_bb_w), float(p_bb_k), int(p_adx_thr), float(p_w_bb), int(p_top_n), float(p_max_w)),
        width="stretch",
    )

    st.markdown("#### Giải thích chi tiết 4 trụ cột của Chiến lược đầu tư")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="step-card">
                <h4>1. Điểm yếu BB thuần → Thêm ADX</h4>
                <p><b>Vấn đề:</b> BB thuần mua khi giá bật khỏi dải dưới nên dễ <i>"bắt dao rơi"</i> trong thị trường downtrend (2022).</p>
                <p><b>Giải pháp Combined:</b> Dùng <code>ADX(14)</code> đo sức mạnh xu hướng và <code>+DI / −DI</code> đo hướng.</p>
                <p>Khi <b>ADX ≥ {p_adx_thr}</b> và <b>−DI &gt; +DI</b> → xác nhận <b>giảm mạnh</b> → <b>cấm mua mới &amp; bán cắt lỗ ngay</b>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="step-card">
                <h4>2. Phễu lọc &amp; Chấm điểm 99 mã</h4>
                <p>Cuối mỗi tháng <code>T</code> (chỉ dùng dữ liệu đến hết ngày <code>T</code>):</p>
                <p>• Loại <b>{p_liq_drop}%</b> mã thanh khoản thấp nhất (trung vị <code>Close×Vol</code> 60 phiên).</p>
                <p>• Chỉ xét mã bật khỏi dải dưới nhưng còn dư địa tăng: <code>0 &lt; %B &lt; 0.5</code> và không giảm mạnh.</p>
                <p>• <b>Score</b> = <code>{p_w_bb:g}·Hạng(1−%B) + {1-p_w_bb:g}·Hạng(+DI−−DI)</code>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="step-card">
                <h4>3. Cơ chế Giữ mã (Giảm Turnover)</h4>
                <p>Khác với cách tái cơ cấu "bán sạch mua lại Top 5 mới" (tốn phí, Turnover 150–200%/tháng):</p>
                <p>• Mã đang giữ <b>chỉ bán</b> khi chạm dải trên (<code>%B ≥ 1</code>) hoặc rơi vào giảm mạnh ADX.</p>
                <p>• Chỉ lấp chỗ trống còn lại (đủ tối đa <b>{p_top_n} mã</b>) bằng ứng viên điểm cao nhất.</p>
                <p>→ Giúp Turnover chỉ <b>~93%/tháng</b> (vs <code>156%</code> của RSI+MACD).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="step-card">
                <h4>4. Phân bổ Minimum Variance</h4>
                <p>Thay vì chia đều bất chấp rủi ro từng cổ phiếu:</p>
                <p>• Ước lượng ma trận hiệp phương sai 60 phiên bằng <b>Ledoit–Wolf shrinkage</b> (tránh nhiễu mẫu nhỏ).</p>
                <p>• Giải tối ưu <code>min w'Σw</code> với trần <b>≤ {int(p_max_w*100)}%/mã</b>, không bán khống.</p>
                <p>• Nếu ít mã đạt chuẩn (vd: chỉ 2 mã → tối đa {int(2*p_max_w*100)}% vốn) → <b>phần dư tự động giữ tiền mặt</b> để phòng thủ!</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="rule-banner">
            <b>🔬 Điểm khác biệt học thuật của nhóm:</b> Toàn bộ quy trình chọn mã Top 5, chấm điểm, giữ mã, chia vốn <b>Minimum Variance</b> và phí giao dịch
            được thiết kế trên <b>cùng một bộ máy</b> để <b>đối chứng công bằng 1–1</b> giữa <b>BB + ADX (nhóm)</b> với <b>RSI + MACD (bài mẫu của thầy)</b> và <b>VNINDEX</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Tóm tắt nhanh 4 con số kết quả Testing 2023 ngay cuối Tab 1 làm cầu nối
    st.markdown("#### Tóm tắt nhanh hiệu quả thực chiến (Testing 2023 – Ngoài mẫu thật)")
    t23 = port_summary_df[port_summary_df["Giai đoạn"] == "Testing"].set_index("Chiến lược")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "BB+ADX Min Variance",
        fmt_pct(t23.loc[eng.BB_LABEL, "Total Return [%]"]),
        f"Sharpe {t23.loc[eng.BB_LABEL, 'Sharpe']:.2f} | Turnover {t23.loc[eng.BB_LABEL, 'Vòng quay TB/tháng [%]']:.0f}%/tháng",
    )
    k2.metric(
        "BB+ADX Chia đều",
        fmt_pct(t23.loc[eng.EW_LABEL, "Total Return [%]"]),
        f"Sharpe {t23.loc[eng.EW_LABEL, 'Sharpe']:.2f} | MaxDD {t23.loc[eng.EW_LABEL, 'Max DD [%]']:.1f}%",
    )
    k3.metric(
        "RSI+MACD (thầy)",
        fmt_pct(t23.loc[eng.RM_LABEL, "Total Return [%]"]),
        f"Sharpe {t23.loc[eng.RM_LABEL, 'Sharpe']:.2f} | Turnover {t23.loc[eng.RM_LABEL, 'Vòng quay TB/tháng [%]']:.0f}%/tháng",
    )
    k4.metric(
        "VNINDEX (Buy & Hold)",
        fmt_pct(t23.loc[eng.VNI_LABEL, "Total Return [%]"]),
        f"Sharpe {t23.loc[eng.VNI_LABEL, 'Sharpe']:.2f} | MaxDD {t23.loc[eng.VNI_LABEL, 'Max DD [%]']:.1f}%",
    )


# ------------------------------------------------------------
# TAB 2: X-QUANG QUYẾT ĐỊNH HÀNG THÁNG (LIVE STRATEGY SIMULATOR)
# ------------------------------------------------------------
with tab2:
    st.subheader("🔬 X-Quang Quyết định Đầu tư Hàng tháng (Live Strategy Simulator)")
    st.caption(
        "Chọn bất kỳ kỳ tái cơ cấu cuối tháng nào (2020–2023) để xem tận mắt chiến lược đã sàng lọc 99 mã HOSE, "
        "loại mã giảm mạnh bằng ADX, giữ mã cũ và chia tỷ trọng Minimum Variance như thế nào."
    )

    if full_port_log.empty:
        st.warning("Không có ngày tái cơ cấu nào với cấu hình hiện tại.")
    else:
        meta_cols = {"Ngày tín hiệu", "Ngày khớp", "Tiền mặt", "Vòng quay"}
        rebalance_dates = list(full_port_log["Ngày tín hiệu"])
        date_labels = [
            f"{pd.Timestamp(r['Ngày tín hiệu']).strftime('%Y-%m-%d')} → Khớp {pd.Timestamp(r['Ngày khớp']).strftime('%Y-%m-%d')} (Tiền mặt {r['Tiền mặt']*100:.0f}%, Turnover {r['Vòng quay']*100:.0f}%)"
            for _, r in full_port_log.iterrows()
        ]
        # Mặc định chọn 1 tháng tiêu biểu đầu năm 2023 hoặc tháng 10/2022
        default_idx = next((i for i, d in enumerate(rebalance_dates) if str(pd.Timestamp(d).date()).startswith("2022-12")), len(rebalance_dates) - 1)
        chosen_idx = st.selectbox(
            "Chọn ngày chốt tín hiệu cuối tháng T (44 kỳ tái cơ cấu 2020–2023):",
            options=list(range(len(rebalance_dates))),
            index=default_idx,
            format_func=lambda i: date_labels[i],
        )

        sig_day = pd.Timestamp(rebalance_dates[chosen_idx])
        # Lấy danh sách mã đã nắm giữ ở tháng liền trước đó
        if chosen_idx == 0:
            prev_held = []
        else:
            prev_row = full_port_log.iloc[chosen_idx - 1]
            prev_held = [c for c in full_port_log.columns if c not in meta_cols and pd.notna(prev_row[c]) and prev_row[c] > 0]

        cfg_curr = {"bb_window": int(p_bb_w), "bb_std": float(p_bb_k), "adx_threshold": int(p_adx_thr), "w_bb": float(p_w_bb)}
        xray = eng.inspect_rebalance_day(
            mkt,
            sig_day,
            cfg_curr,
            prev_held=prev_held,
            top_n=int(p_top_n),
            max_w=float(p_max_w),
            liq_drop_pct=int(p_liq_drop),
        )

        # 5 thẻ tóm tắt quyết định của tháng này
        x1, x2, x3, x4, x5 = st.columns(5)
        x1.metric("Giữ tiếp từ tháng trước", f"{len(xray['keep'])} mã", ", ".join(xray["keep"]) or "Không có")
        x2.metric("Mua mới (Top điểm)", f"{len(xray['new_buys'])} mã", ", ".join(xray["new_buys"]) or "Không có")
        x3.metric("Bán chốt lời / Cắt lỗ ADX", f"{len(xray['sold_tp'])} / {len(xray['sold_adx'])}", ", ".join(xray["sold_tp"] + xray["sold_adx"]) or "Không bán")
        x4.metric("Bị ADX chặn mua (né dao rơi)", f"{len(xray['blocked_by_adx'])} mã", ", ".join(xray["blocked_by_adx"][:4]) or "Không có")
        x5.metric("Tỷ lệ Tiền mặt (MinVar)", f"{xray['cash_mv']*100:.1f}%", f"Đầu tư {(1-xray['cash_mv'])*100:.1f}% vốn")

        # Biểu đồ Phễu lọc + Biểu đồ Tỷ trọng Min Variance vs Chia đều
        col_f1, col_f2 = st.columns([1.15, 1])
        with col_f1:
            f_stages = [s for s, _ in xray["funnel"]]
            f_counts = [c for _, c in xray["funnel"]]
            fig_funnel = go.Figure(
                go.Funnel(
                    y=f_stages,
                    x=f_counts,
                    textinfo="value+percent initial",
                    marker=dict(color=["#154360", "#1F618D", "#2980B9", "#D4AC0D", "#27AE60", "#1E8449"]),
                )
            )
            fig_funnel.update_layout(
                title=f"Phễu sàng lọc 99 mã HOSE ngày {sig_day.strftime('%d/%m/%Y')}",
                height=390,
                margin=dict(l=10, r=20, t=45, b=10),
                template="plotly_white",
            )
            st.plotly_chart(fig_funnel, width="stretch")

        with col_f2:
            alloc_names = list(xray["selected"]) + (["Tiền mặt"] if (xray["cash_mv"] > 1e-4 or xray["cash_ew"] > 1e-4) else [])
            mv_vals = [float(xray["w_mv"].get(t, 0.0) * 100) for t in xray["selected"]] + (
                [xray["cash_mv"] * 100] if "Tiền mặt" in alloc_names else []
            )
            ew_vals = [float(xray["w_ew"].get(t, 0.0) * 100) for t in xray["selected"]] + (
                [xray["cash_ew"] * 100] if "Tiền mặt" in alloc_names else []
            )
            fig_alloc = go.Figure()
            fig_alloc.add_trace(
                go.Bar(x=alloc_names, y=mv_vals, name="Minimum Variance (Ledoit–Wolf)", marker_color="#1E8449", text=[f"{v:.1f}%" for v in mv_vals], textposition="outside")
            )
            fig_alloc.add_trace(
                go.Bar(x=alloc_names, y=ew_vals, name="Chia đều (Equal Weight)", marker_color="#2E86C1", text=[f"{v:.1f}%" for v in ew_vals], textposition="outside")
            )
            fig_alloc.add_hline(y=p_max_w * 100, line_dash="dash", line_color="#C0392B", annotation_text=f"Trần {int(p_max_w*100)}%")
            fig_alloc.update_layout(
                title=f"So sánh phân bổ vốn ngày {sig_day.strftime('%d/%m/%Y')}",
                yaxis_title="Tỷ trọng (%)",
                barmode="group",
                height=390,
                margin=dict(l=20, r=20, t=45, b=20),
                template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.01),
            )
            st.plotly_chart(fig_alloc, width="stretch")

        st.markdown("#### Bảng chấm điểm & Trạng thái quyết định từng mã tại ngày tín hiệu")
        st.dataframe(
            xray["detail_df"].round(3),
            width="stretch",
            hide_index=True,
        )

        # Soi trực tiếp đồ thị Giá + BB + ADX của 1 mã trong Top chọn hoặc bị ADX chặn
        inspect_choices = list(dict.fromkeys(xray["selected"] + xray["blocked_by_adx"] + xray["sold_adx"] + xray["sold_tp"]))
        if inspect_choices:
            st.markdown("#### 🔍 Soi đồ thị kỹ thuật của mã cụ thể xung quanh ngày ra quyết định")
            inspect_tk = st.selectbox(
                "Chọn mã để xem vị trí giá trong dải BB và chỉ báo ADX(14) tại ngày chốt tín hiệu:",
                options=inspect_choices,
                index=0,
            )
            win_start = sig_day - pd.Timedelta(days=150)
            win_end = min(mkt["Dates"][-1], sig_day + pd.Timedelta(days=65))
            fig_tk = plot_bb_adx_stock_chart(
                panel[inspect_tk],
                {"bb_window": int(p_bb_w), "bb_std": float(p_bb_k), "adx_threshold": float(p_adx_thr)},
                None,
                inspect_tk,
                win_start,
                win_end,
                f"{inspect_tk} – Bối cảnh BB({p_bb_w}, {p_bb_k:g}) & ADX quanh ngày tín hiệu {sig_day.strftime('%d/%m/%Y')}",
            )
            fig_tk.add_vline(x=sig_day, line_width=2, line_dash="solid", line_color="#8E44AD", row="all", col=1)
            st.plotly_chart(fig_tk, width="stretch")


# ------------------------------------------------------------
# TAB 3: ĐƠN MÃ (ACB) — GIẢI PHẪU BB THUẦN VS BB + ADX
# ------------------------------------------------------------
with tab3:
    st.subheader(f"Giải phẫu tác động của bộ lọc ADX trên đơn mã — {single_ticker}")
    df_single = panel[single_ticker]
    params_adx_single = {"bb_window": int(s_bb_w), "bb_std": float(s_bb_k), "adx_threshold": float(s_adx_thr)}

    period_s = st.radio("Chọn kỳ xem biểu đồ đơn mã:", ["Testing", "Validation", "Training"], horizontal=True, key="tab3_period")
    s_ts, e_ts = eng.PERIODS[period_s]
    run_adx_view = eng.run_strategy_on_period(df_single, params_adx_single, s_ts, e_ts, commission=commission, strat="BBADX")

    st.plotly_chart(
        plot_bb_adx_stock_chart(
            df_single,
            params_adx_single,
            run_adx_view,
            single_ticker,
            s_ts,
            e_ts,
            f"{single_ticker} – Chiến lược BB({int(s_bb_w)}, {s_bb_k:g}) + ADX ≥ {s_adx_thr} ({eng.PERIOD_LABELS[period_s]})",
        ),
        width="stretch",
    )

    st.markdown(f"#### Bảng 1 – Đối chiếu đủ chỉ tiêu đơn mã `{single_ticker}` (Testing 2023 & cả 3 kỳ)")
    b1_rows = []
    for p_name, (ps, pe) in eng.PERIODS.items():
        r_def = eng.run_strategy_on_period(df_single, eng.BB_DEFAULT, ps, pe, commission=commission, strat="BB")
        r_opt = eng.run_strategy_on_period(df_single, eng.BB_ACB_OPT, ps, pe, commission=commission, strat="BB")
        r_adx = eng.run_strategy_on_period(df_single, params_adx_single, ps, pe, commission=commission, strat="BBADX")

        ev_def = eng.evaluate_run(r_def, commission=commission, rf_annual=rf_annual)["Chiến lược"]
        ev_opt = eng.evaluate_run(r_opt, commission=commission, rf_annual=rf_annual)["Chiến lược"]
        ev_adx = eng.evaluate_run(r_adx, commission=commission, rf_annual=rf_annual)["Chiến lược"]
        ev_bh = eng.evaluate_run(r_adx, commission=commission, rf_annual=rf_annual)["Buy & Hold"]

        for lbl, ser in [
            ("BB chuẩn (20, 2.0)", ev_def),
            ("BB tối ưu (24, 1.25)", ev_opt),
            (f"BB + ADX ({int(s_bb_w)}, {s_bb_k:g}, ≥{s_adx_thr})", ev_adx),
            (f"Buy & Hold ({single_ticker})", ev_bh),
        ]:
            b1_rows.append(
                {
                    "Kỳ": p_name,
                    "Chiến lược": lbl,
                    "Equity Final": round(float(ser["Equity Final"]), 0),
                    "Total Return [%]": round(float(ser["Total Return [%]"]), 2),
                    "CAGR [%]": round(float(ser["CAGR [%]"]), 2) if pd.notna(ser["CAGR [%]"]) else np.nan,
                    "Volatility [%]": round(float(ser["Volatility (Ann.) [%]"]), 2),
                    "Sharpe": round(float(ser["Sharpe Ratio"]), 3) if pd.notna(ser["Sharpe Ratio"]) else np.nan,
                    "Sortino": round(float(ser["Sortino Ratio"]), 3) if pd.notna(ser["Sortino Ratio"]) else np.nan,
                    "Max DD [%]": round(float(ser["Max. Drawdown [%]"]), 2),
                    "# Trades": int(ser["# Trades"]),
                    "Win Rate [%]": round(float(ser["Win Rate [%]"]), 1) if pd.notna(ser["Win Rate [%]"]) else np.nan,
                    "Exposure [%]": round(float(ser["Exposure Time [%]"]), 2),
                }
            )
    b1_df = pd.DataFrame(b1_rows)
    st.dataframe(b1_df, width="stretch", hide_index=True)

    st.info(
        "**Nhận xét trên `ACB` (Testing 2023):** Thêm ADX nâng Total Return từ **`15.94%` → `19.04%`** (nhờ vào lại được thêm 1 lệnh, nâng Exposure từ `28.51%` lên `40.96%`), "
        "nhưng Volatility tăng (`8.71% → 12.98%`) nên Sharpe giảm nhẹ (`1.76 → 1.42`). Ở năm giảm **Validation 2022**, ADX hạ Max Drawdown mạnh từ **`-28.99%` xuống `-16.93%`**!"
    )


# ------------------------------------------------------------
# TAB 4: HIỆU QUẢ DANH MỤC TOP 5, TỶ TRỌNG & TURNOVER
# ------------------------------------------------------------
with tab4:
    st.subheader(f"Hiệu quả Danh mục Top {p_top_n} HOSE & Phân tích Vòng quay vốn (Turnover)")

    period_p = st.radio("Chọn kỳ đánh giá danh mục:", ["Testing", "Validation", "Training"], horizontal=True, key="tab4_period")
    curves_p = {lbl: port_curves[(period_p, lbl)] for lbl in [eng.BB_LABEL, eng.EW_LABEL, eng.RM_LABEL, eng.VNI_LABEL]}

    st.plotly_chart(plot_portfolio_equity_drawdown(curves_p, eng.PERIOD_LABELS[period_p]), width="stretch")

    st.markdown(f"#### Bảng 2 – So sánh 4 danh mục trên kỳ `{period_p}` (và toàn bộ 3 kỳ)")
    st.dataframe(
        port_summary_df[port_summary_df["Giai đoạn"] == period_p].drop(columns=["Giai đoạn"]).round(2),
        width="stretch",
        hide_index=True,
    )

    with st.expander("📋 Xem đầy đủ cả 3 giai đoạn (Training, Validation, Testing)", expanded=False):
        st.dataframe(port_summary_df.round(2), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Phân tích Cơ cấu Tiền mặt & Vòng quay vốn (Turnover) theo từng tháng")

    c_p1, c_p2 = st.columns(2)
    with c_p1:
        # Biểu đồ tỷ lệ đầu tư cổ phiếu vs Tiền mặt theo thời gian (toàn kỳ 2020–2023)
        cash_pct = full_port_log["Tiền mặt"] * 100
        inv_pct = (1 - full_port_log["Tiền mặt"]) * 100
        fig_cash = go.Figure()
        fig_cash.add_trace(
            go.Scatter(
                x=full_port_log["Ngày khớp"],
                y=inv_pct,
                mode="lines",
                stackgroup="one",
                name="Đầu tư cổ phiếu (%)",
                line=dict(color="#1E8449"),
            )
        )
        fig_cash.add_trace(
            go.Scatter(
                x=full_port_log["Ngày khớp"],
                y=cash_pct,
                mode="lines",
                stackgroup="one",
                name="Giữ Tiền mặt phòng thủ (%)",
                line=dict(color="#D5D8DC"),
            )
        )
        fig_cash.update_layout(
            title="Cơ cấu Cổ phiếu vs Tiền mặt qua 44 kỳ tái cân bằng (2020–2023)",
            xaxis_title="Ngày tái cơ cấu",
            yaxis_title="Tỷ trọng (%)",
            yaxis_range=[0, 100],
            height=380,
            margin=dict(l=20, r=20, t=45, b=20),
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.01),
        )
        st.plotly_chart(fig_cash, width="stretch")

    with c_p2:
        # So sánh Turnover hàng tháng giữa BB+ADX và RSI+MACD trên kỳ đang chọn
        lg_bb_p = port_logs[(period_p, eng.BB_LABEL)]
        lg_rm_p = port_logs[(period_p, eng.RM_LABEL)]
        fig_to = go.Figure()
        fig_to.add_trace(
            go.Bar(
                x=lg_bb_p["Ngày khớp"].dt.strftime("%Y-%m"),
                y=lg_bb_p["Vòng quay"] * 100,
                name=f"BB+ADX (TB {lg_bb_p['Vòng quay'].mean()*100:.0f}%/tháng)",
                marker_color="#1E8449",
            )
        )
        fig_to.add_trace(
            go.Bar(
                x=lg_rm_p["Ngày khớp"].dt.strftime("%Y-%m"),
                y=lg_rm_p["Vòng quay"] * 100,
                name=f"RSI+MACD thầy (TB {lg_rm_p['Vòng quay'].mean()*100:.0f}%/tháng)",
                marker_color="#D35400",
            )
        )
        fig_to.update_layout(
            title=f"So sánh Vòng quay vốn (Turnover %/tháng) – Kỳ {period_p}",
            xaxis_title="Tháng tái cơ cấu",
            yaxis_title="Turnover (% vốn, 200% = đảo toàn bộ)",
            barmode="group",
            height=380,
            margin=dict(l=20, r=20, t=45, b=20),
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.01),
        )
        st.plotly_chart(fig_to, width="stretch")


# ------------------------------------------------------------
# TAB 5: KIỂM ĐỊNH CHẶT CHẼ (GRID SEARCH, WFO 18 THÁNG, LOOKAHEAD)
# ------------------------------------------------------------
df_grid_bb = pd.DataFrame()
df_grid_rm = pd.DataFrame()
wfo_res = None

with tab5:
    st.subheader("Kiểm định Tính Khoa học: Grid Search, Walk-Forward 18 tháng & Anti-Lookahead")
    st.caption(
        "Các phép kiểm định nặng được bật theo nhu cầu và tự động lưu cache — đảm bảo app luôn mở nhanh dưới vài giây."
    )

    c_k1, c_k2, c_k3 = st.columns(3)
    with c_k1:
        run_grid_44 = st.toggle("🧮 Quét Grid Search (32 BB+ADX + 12 RSI+MACD)", value=False, key="tg_grid44")
    with c_k2:
        run_wfo_18m = st.toggle("🔄 Chạy Walk-Forward 18 tháng (3 folds)", value=False, key="tg_wfo18")
    with c_k3:
        run_lookahead = st.toggle("🛡️ Chạy Kiểm thử Chống nhìn tương lai", value=False, key="tg_lookahead")

    if not (run_grid_44 or run_wfo_18m or run_lookahead):
        st.info(
            "👉 **Tóm tắt nhanh kết quả kiểm định đã xác minh trong Notebook Bước 13** (bật các công tắc trên để chạy trực tiếp ngay tại chỗ):\n\n"
            "- **Grid Search (min Sharpe Train & Valid):** `BB+ADX` chọn **`BB(20, 1.0), ADX ≥ 45, w_bb = 1.0`** *(không dính biên khoảng thử)*; `RSI+MACD` chọn **`RSI(14), MACD(12,26,9), w_rsi = 0.5`**.\n"
            "- **Walk-Forward 18 tháng (`07/2022–12/2023`):** `BB+ADX MinVar` đạt **`+1.03%`** vs `VNINDEX` **`-10.32%`** *(thắng VNINDEX 2/3 kỳ; `RSI+MACD` đạt `+6.61%`)*.\n"
            "- **Anti-Lookahead Test:** Nhiễu ngẫu nhiên toàn bộ giá & khối lượng sau `2021-12-30` → Top 5, tỷ trọng và đường vốn trước ngày cắt **bất biến 100%**."
        )

    if run_grid_44:
        st.markdown("#### A. Kết quả chọn tham số Danh mục theo `min(Sharpe Training, Sharpe Validation)`")
        best_bb, df_grid_bb, best_rm, df_grid_rm = cached_port_grid_search(
            use_adjusted, commission, int(p_top_n), float(p_max_w), rf_annual
        )
        cg1, cg2 = st.columns(2)
        with cg1:
            st.success(f"**BB + ADX chọn:** `{best_bb}`")
            st.dataframe(df_grid_bb.head(10).round(3), width="stretch", hide_index=True)
        with cg2:
            st.success(f"**RSI + MACD (thầy) chọn:** `{best_rm}`")
            st.dataframe(df_grid_rm.head(10).round(3), width="stretch", hide_index=True)

    if run_wfo_18m:
        st.divider()
        st.markdown("#### B. Walk-Forward 18 tháng ngoài mẫu (`07/2022 – 12/2023`, 3 giai đoạn nối tiếp)")
        wfo_res = cached_port_wfo(use_adjusted, commission, int(p_top_n), float(p_max_w), rf_annual)
        fig_wfo = go.Figure()
        for lbl, clr, dsh in [
            (eng.BB_LABEL, "#1E8449", "solid"),
            (eng.RM_LABEL, "#D35400", "dashdot"),
            (eng.VNI_LABEL, "#566573", "dash"),
        ]:
            eq = wfo_res["chained"][lbl] / eng.CASH * 100.0
            fig_wfo.add_trace(go.Scatter(x=eq.index, y=eq, name=lbl, line=dict(color=clr, width=2.4, dash=dsh)))
        fig_wfo.add_hline(y=100, line_dash="dot", line_color="#ABB2B9")
        fig_wfo.update_layout(
            title="Walk-Forward 18 tháng ngoài mẫu (Gốc = 100)",
            xaxis_title="Ngày",
            yaxis_title="Chỉ số vốn (Gốc=100)",
            height=410,
            margin=dict(l=20, r=20, t=45, b=20),
            hovermode="x unified",
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.01),
        )
        st.plotly_chart(fig_wfo, width="stretch")

        cw1, cw2 = st.columns(2)
        with cw1:
            st.markdown("**Lãi/Lỗ (%) từng giai đoạn Testing 6 tháng**")
            st.dataframe(wfo_res["ret_df"].round(2), width="stretch")
        with cw2:
            st.markdown("**Tổng hợp nối liền 18 tháng ngoài mẫu**")
            st.dataframe(wfo_res["summary_df"].round(2), width="stretch")
        with st.expander("📋 Bộ tham số được chọn lại ở từng fold", expanded=False):
            st.dataframe(wfo_res["cfg_df"], width="stretch", hide_index=True)

    if run_lookahead:
        st.divider()
        st.markdown("#### C. Kiểm thử Chống nhìn tương lai (Anti-Lookahead Noise Test)")
        la = cached_anti_lookahead(use_adjusted, int(p_bb_w), float(p_bb_k), int(p_adx_thr), float(p_w_bb))
        if la["passed"]:
            st.success(
                f"✅ **KIỂM THỬ ĐẠT 100%!** Làm nhiễu ngẫu nhiên toàn bộ giá & khối lượng sau ngày cắt **`{la['cut_date']}`** "
                f"KHÔNG làm thay đổi bất kỳ mã Top 5, tỷ trọng (`{la['n_signal_days']}` ngày tín hiệu × 2 chiến lược) hay đường vốn nào trước ngày cắt."
            )
        else:
            st.error("❌ Phát hiện rò rỉ dữ liệu tương lai!")


# ------------------------------------------------------------
# TAB 6: ĐÁNH GIÁ HAI CHIỀU, HẠN CHẾ & XUẤT EXCEL
# ------------------------------------------------------------
with tab6:
    st.subheader("Đánh giá Hai chiều, Giả định Thực tế & Xuất Báo cáo Excel")

    c_e1, c_e2 = st.columns(2)
    with c_e1:
        st.markdown(
            """
            ### ✅ Điểm mạnh đã chứng minh bằng số liệu
            1. **Đơn mã `ACB` (Testing 2023):** `BB tối ưu (24, 1.25)` đạt **Sharpe `1.76`**, **Sortino `3.49`**, MaxDD chỉ **`-5.88%`**
               (so với Buy & Hold `-13.52%`); `BB + ADX (18, 1.25, ≥35)` nâng lợi nhuận lên **`+19.04%`** và giảm MaxDD năm 2022 từ `-28.99%` xuống `-16.93%`.
            2. **Danh mục Top 5 (Testing 2023):** `BB+ADX Min Variance` đạt **`+21.66%`** (Sharpe `0.87`), vượt xa **`RSI+MACD` của thầy (`+12.10%`, Sharpe `0.55`)** và **`VNINDEX` (`+7.92%`, Sharpe `0.55`)**.
            3. **Phòng thủ vượt trội khi thị trường sập (2022):** Danh mục chỉ lỗ **`-7.57%`** so với `VNINDEX` **`-34.18%`** (nhờ Minimum Variance + lọc ADX + cơ chế giữ tiền mặt).
            4. **Kiểm soát Turnover hiệu quả:** Giữ mã đang chạy đến khi có tín hiệu bán giúp Turnover chỉ **`93%/tháng`** (so với **`156%/tháng`** của `RSI+MACD`), giảm đáng kể phí giao dịch.
            5. **Walk-Forward 18 tháng (`07/2022–12/2023`):** Đạt **`+1.03%`** vs `VNINDEX` **`-10.32%`** *(thắng 2/3 kỳ)* và vượt qua kiểm thử Anti-Lookahead 100%.
            """
        )

    with c_e2:
        st.markdown(
            """
            ### ⚠️ Điểm yếu, Hạn chế & Hướng cải tiến
            1. **Đánh đổi rủi ro ở Danh mục:** `Max Drawdown` của danh mục Top 5 năm 2023 (`-27.94%`) sâu hơn `VNINDEX` (`-17.45%`) do tập trung vào tối đa 5 mã.
            2. **Min Variance vs Chia đều:** Trong năm tăng 2023, `Min Variance` lãi kém hơn `Chia đều` (`+21.66%` vs `+29.73%`), đổi lại bảo vệ vốn tốt hơn hẳn năm sập 2022 (`-7.57%` vs `-25.74%`).
            3. **Walk-Forward dài hạn:** `RSI+MACD` nhỉnh hơn ở WFO 18 tháng (`+6.61%` vs `+1.03%`), cho thấy lợi thế ngoài mẫu còn nhạy với chế độ thị trường.
            4. **Hạn chế mô phỏng thị trường Việt Nam:**
               - Chưa mô phỏng **lô chẵn 100 cổ phiếu**, chu kỳ thanh toán **`T+2.5`**, biên độ trần/sàn `±7%` và **thuế bán `0.1%`**.
               - **Thiên lệch sống sót (`survivorship bias`):** rổ 99 mã lấy từ file hiện tại có thể thiếu mã đã hủy niêm yết.
               - Cần kiểm định tiếp trên dữ liệu mới **2024–2025** trước khi áp dụng vốn thật.
            """
        )

    st.divider()
    st.markdown("### 📥 Tải file Excel tổng hợp kết quả (đồng bộ cấu hình đang chọn)")
    sheets_to_export = {
        "TongHop_DonMa": (b1_df, False),
        "TongHop_DanhMuc_Top5": (port_summary_df, False),
        "Weights_Testing": (port_logs[("Testing", eng.BB_LABEL)], False),
        "Weights_Validation": (port_logs[("Validation", eng.BB_LABEL)], False),
        "Weights_Full_2020_2023": (full_port_log, False),
    }
    if not df_grid_bb.empty:
        sheets_to_export["Grid_BBADX_32"] = (df_grid_bb, False)
        sheets_to_export["Grid_RSIMACD_12"] = (df_grid_rm, False)
    if wfo_res is not None:
        sheets_to_export["WFO_18M_Return"] = (wfo_res["ret_df"], True)
        sheets_to_export["WFO_18M_Summary"] = (wfo_res["summary_df"], True)

    excel_bytes = eng.build_excel_bytes(sheets_to_export)
    st.download_button(
        label=f"⬇️ Tải báo cáo Excel (BB_ADX_Top{p_top_n}_HOSE.xlsx)",
        data=excel_bytes,
        file_name=f"BB_ADX_Top{p_top_n}_HOSE.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )
