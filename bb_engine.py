"""
Lõi định lượng (Quant Engine) cho chiến lược Combined:
  - Đơn mã: Bollinger Bands (BB) & Bollinger Bands + ADX(14) (BBADX)
  - Danh mục Top 5 HOSE (99 mã): Chấm điểm BB+ADX (và đối chứng RSI+MACD),
    giữ mã đến tín hiệu bán (giảm Turnover), phân bổ Minimum Variance (Ledoit-Wolf).
Đồng bộ 100% logic & số liệu từ Nhóm_5_Chỉ_báo_BollingerBands.ipynb (Bước 1–13).
"""

from __future__ import annotations

import io
import itertools
import warnings
from functools import partial
from pathlib import Path

import backtesting._util as _bt_util
import backtesting.backtesting as _bt_mod
import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from scipy.optimize import brentq, minimize
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore", category=UserWarning, module="backtesting")
_no_tqdm = lambda seq, *args, **kwargs: seq
_bt_util._tqdm = _no_tqdm
_bt_mod._tqdm = _no_tqdm

# ============================================================
# 1. CẤU HÌNH MẶC ĐỊNH (ĐỒNG BỘ NOTEBOOK BƯỚC 1–13)
# ============================================================
GITHUB_DATA_URL = (
    "https://raw.githubusercontent.com/t162003-lab/"
    "BTN5-BollingerBands-HOSE/main/data/HOSE_2020_2023.csv.gz"
)
DATE_FORMAT_CANDIDATES = ("%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d")

DEFAULT_TICKER = "ACB"
INDEX_TICKERS = ("VNINDEX",)
BENCHMARK_TICKERS = ["ACB", "FPT", "VNM", "HPG", "SSI"]

BB_DEFAULT = {"bb_window": 20, "bb_std": 2.0}
BB_ACB_OPT = {"bb_window": 24, "bb_std": 1.25}
BBADX_ACB_OPT = {"bb_window": 18, "bb_std": 1.25, "adx_threshold": 35.0}

# Bộ tham số tối ưu danh mục Top 5 (chọn qua min(Sharpe Train, Sharpe Valid) ở Bước 13.3)
PORT_BEST_CFG = {"bb_window": 20, "bb_std": 1.0, "adx_threshold": 45, "w_bb": 1.0}
RM_BEST_CFG = {"rsi_period": 14, "macd": (12, 26, 9), "w_rsi": 0.5}

CASH = 1_000_000
POSITION_SIZE = 0.9999
COMMISSION = 0.0015
TRADE_ON_CLOSE = False
FINALIZE_TRADES = True
TRADING_DAYS = 252
RF_ANNUAL = 0.0

SEARCH_SPACE_CFG = {
    "bb_window": (10, 60, 2),
    "bb_std": (1.0, 3.0, 0.25),
}
ADX_WINDOW = 14
BBADX_SEARCH_CFG = {**SEARCH_SPACE_CFG, "adx_threshold": (15, 50, 5)}

MAX_EVALS = 100
FITNESS = "sharpe"
SEED = 42
MIN_TRADES = 6
PENALTY_LOSS = 1e6

TRAIN_PERIOD = ("2020-04-03", "2021-12-31")
VALID_PERIOD = ("2022-01-01", "2022-12-31")
TEST_PERIOD = ("2023-01-01", "2023-12-31")
PERIODS = {
    "Training": TRAIN_PERIOD,
    "Validation": VALID_PERIOD,
    "Testing": TEST_PERIOD,
}
PERIOD_LABELS = {
    "Training": "Training (03/04/2020 – 31/12/2021)",
    "Validation": "Validation (2022 – Thị trường giảm)",
    "Testing": "Testing (2023 – Ngoài mẫu thật)",
}

TOP_K_VALID = 10
MIN_TRADES_VALID = 2

# Cấu hình Bước 13: Danh mục Top 5 HOSE
PORT_TOP_N = 5
PORT_MAX_WEIGHT = 0.30
PORT_LOOKBACK = 60
PORT_LIQ_DROP_PCT = 20
PORT_GRID = {
    "bb_window": [20, 26],
    "bb_std": [1.0, 2.0],
    "adx_threshold": [25, 35, 45, 55],
    "w_bb": [0.5, 1.0],
}
RM_GRID = {
    "rsi_period": [10, 14],
    "macd": [(12, 26, 9), (8, 21, 5)],
    "w_rsi": [0.3, 0.5, 0.7],
}
WFO_PORT_FOLDS = [
    ("2022-01-01", "2022-07-01", "2022-12-31"),
    ("2022-07-01", "2023-01-01", "2023-06-30"),
    ("2023-01-01", "2023-07-01", "2023-12-31"),
]

BB_LABEL = "BB+ADX – Min Variance"
EW_LABEL = "BB+ADX – Chia đều"
RM_LABEL = "RSI+MACD (thầy) – Min Variance"
VNI_LABEL = "VNINDEX (Buy & Hold)"

METRIC_ORDER = [
    "Start",
    "End",
    "Sessions",
    "Equity Start",
    "Equity Final",
    "Total Return [%]",
    "CAGR [%]",
    "Annualized Return [%]",
    "Volatility (Ann.) [%]",
    "Sharpe Ratio",
    "Sortino Ratio",
    "Max. Drawdown [%]",
    "# Trades",
    "Win Rate [%]",
    "Profit Factor",
    "Avg. Trade [%]",
    "Exposure Time [%]",
]
PORT_METRIC_ROWS = [
    "Total Return [%]",
    "CAGR [%]",
    "Volatility (Ann.) [%]",
    "Sharpe Ratio",
    "Sortino Ratio",
    "Max. Drawdown [%]",
]


# ============================================================
# 2. ĐỌC & CHUẨN HÓA DỮ LIỆU
# ============================================================
def locate_data_source() -> str:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "data" / "HOSE_2020_2023.csv.gz",
        here / "HOSE_2020_2023.csv.gz",
        here / "HOSE_2020_2023.csv",
        here.parent / "HOSE_2020_2023.csv",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return GITHUB_DATA_URL


def detect_date_format(date_series, candidates=DATE_FORMAT_CANDIDATES) -> str:
    s = pd.Series(date_series).dropna().astype(str).str.strip()
    s = s[s != ""]
    if s.empty:
        raise ValueError("Cột ngày rỗng, không thể xác định định dạng.")
    fully_parsed = []
    for fmt in candidates:
        rate = pd.to_datetime(s, format=fmt, errors="coerce").notna().mean()
        if rate == 1.0:
            fully_parsed.append(fmt)
    if len(fully_parsed) == 1:
        return fully_parsed[0]
    if not fully_parsed:
        raise ValueError("Không định dạng nào parse được 100% giá trị ngày.")
    raise ValueError(f"Định dạng ngày mơ hồ {fully_parsed}.")


def load_raw_data(source: str | None = None) -> tuple[pd.DataFrame, str, str]:
    src = source or locate_data_source()
    df_full = pd.read_csv(src, low_memory=False)
    df_full.columns = [str(c).strip().lower() for c in df_full.columns]
    date_fmt = detect_date_format(df_full["date"])
    return df_full, date_fmt, src


def list_stock_tickers(df_full: pd.DataFrame) -> list[str]:
    """Lấy đúng toàn bộ cổ phiếu HOSE (tách riêng VNINDEX như Bước 3 Notebook)."""
    t = df_full["ticker"].astype(str).str.strip().str.upper()
    return sorted([tk for tk in t.unique() if tk not in INDEX_TICKERS])


def prepare_stock_data(
    df_full: pd.DataFrame,
    ticker: str,
    use_adjusted_price: bool = True,
    date_format: str | None = None,
    invalid_ohlc: str = "drop",
) -> pd.DataFrame:
    df = df_full.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if use_adjusted_price:
        price_map = {
            "adj_open": "Open",
            "adj_high": "High",
            "adj_low": "Low",
            "adj_close": "Close",
        }
    else:
        price_map = {"open": "Open", "high": "High", "low": "Low", "close": "Close"}

    ticker = ticker.strip().upper()
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df = df.loc[df["ticker"] == ticker].copy()
    if df.empty:
        raise ValueError(f"Không tìm thấy mã {ticker}.")

    date_str = df["date"].astype(str).str.strip()
    if date_format is None:
        date_format = detect_date_format(date_str)
    df["date"] = pd.to_datetime(date_str, format=date_format, errors="coerce").dt.normalize()
    df = df.dropna(subset=["date"])

    df = df.rename(columns=price_map)
    df = df[["date", "Open", "High", "Low", "Close", "volume"]].rename(
        columns={"volume": "Volume"}
    )
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0)

    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)
    df = df.drop_duplicates(subset="date", keep="last")

    tol = 1e-6 * df["Close"].abs() + 1e-9
    max_oc = df[["Open", "Close"]].max(axis=1)
    min_oc = df[["Open", "Close"]].min(axis=1)
    bad = (
        (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        | (df["High"] < max_oc - tol)
        | (df["Low"] > min_oc + tol)
        | (df["High"] < df["Low"] - tol)
        | (df["Volume"] < 0)
    )
    if bad.any() and invalid_ohlc == "drop":
        df = df.loc[~bad].copy()
    if invalid_ohlc != "keep":
        df["High"] = df[["Open", "High", "Low", "Close"]].max(axis=1)
        df["Low"] = df[["Open", "High", "Low", "Close"]].min(axis=1)

    df = df.set_index("date")
    df.index.name = "Date"
    df = df.astype(float)
    if len(df) < 3:
        raise ValueError(f"Mã {ticker} chỉ còn {len(df)} phiên sau khi làm sạch.")
    df.attrs["ticker"] = ticker
    return df


# ============================================================
# 3. CHỈ BÁO BOLLINGER BANDS, ADX(14) & TÍN HIỆU ĐƠN MÃ
# ============================================================
def validate_bb_params(bb_window, bb_std, n_obs=None) -> tuple[int, float]:
    w_float, k = float(bb_window), float(bb_std)
    if not (np.isfinite(w_float) and np.isfinite(k)):
        raise ValueError("Tham số không được là NaN/vô cực.")
    if abs(w_float - round(w_float)) > 1e-9:
        raise ValueError(f"bb_window phải là số nguyên (nhận {bb_window}).")
    w = int(round(w_float))
    if w < 2:
        raise ValueError(f"bb_window phải >= 2 (nhận {w}).")
    if k <= 0:
        raise ValueError(f"bb_std phải > 0 (nhận {k}).")
    if n_obs is not None and w > n_obs:
        raise ValueError(f"bb_window = {w} lớn hơn số phiên dữ liệu ({n_obs}).")
    return w, k


def normalize_params(paras) -> dict:
    if isinstance(paras, dict):
        w_raw, k_raw, t_raw = paras["bb_window"], paras["bb_std"], paras.get("adx_threshold")
    elif isinstance(paras, (list, tuple, np.ndarray, pd.Series)) and len(paras) >= 2:
        w_raw, k_raw, t_raw = paras[0], paras[1], (paras[2] if len(paras) >= 3 else None)
    else:
        raise ValueError(f"Không đọc được tham số: {paras!r}")
    w, k = validate_bb_params(w_raw, k_raw)
    p = {"bb_window": w, "bb_std": k}
    if t_raw is not None:
        t = float(t_raw)
        if not (np.isfinite(t) and 0 < t < 100):
            raise ValueError(f"adx_threshold phải thuộc (0, 100) (nhận {t_raw!r}).")
        p["adx_threshold"] = t
    return p


def compute_bollinger_bands(close: pd.Series, bb_window=20, bb_std=2.0) -> pd.DataFrame:
    w, k = validate_bb_params(bb_window, bb_std, n_obs=len(close))
    close = close.astype(float)
    middle = close.rolling(window=w, min_periods=w).mean()
    sigma = close.rolling(window=w, min_periods=w).std(ddof=0)
    upper = middle + k * sigma
    lower = middle - k * sigma
    pct_b = (close - lower) / (upper - lower).replace(0, np.nan)
    return pd.DataFrame(
        {
            "BB_Middle": middle,
            "BB_Upper": upper,
            "BB_Lower": lower,
            "BB_Std": sigma,
            "PctB": pct_b,
        },
        index=close.index,
    )


def compute_adx(df: pd.DataFrame, n: int = ADX_WINDOW) -> pd.DataFrame:
    """+DI, −DI và ADX theo Wilder (alpha = 1/n); chỉ dùng dữ liệu đến phiên hiện tại."""
    high, low, close = (df[c].astype(float) for c in ("High", "Low", "Close"))
    up, down = high.diff(), -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    wilder = lambda s: s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    atr = wilder(tr).replace(0, np.nan)
    plus_di = 100 * wilder(plus_dm) / atr
    minus_di = 100 * wilder(minus_dm) / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return pd.DataFrame({"+DI": plus_di, "-DI": minus_di, "ADX": wilder(dx)}, index=df.index)


def find_position(df: pd.DataFrame, paras, strat: str = "BB") -> pd.Series:
    if strat not in ("BB", "BBADX"):
        raise ValueError("strat phải là 'BB' hoặc 'BBADX'.")
    p = normalize_params(paras)
    validate_bb_params(p["bb_window"], p["bb_std"], n_obs=len(df))
    position = pd.Series(0.0, index=df.index, name="position")
    bands = compute_bollinger_bands(df["Close"], p["bb_window"], p["bb_std"])
    close = df["Close"].astype(float)
    lower, upper = bands["BB_Lower"], bands["BB_Upper"]

    buy_signal = (close.shift(1) <= lower.shift(1)) & (close > lower)
    sell_signal = (close.shift(1) < upper.shift(1)) & (close >= upper)
    if strat == "BBADX":
        if "adx_threshold" not in p:
            raise ValueError("strat='BBADX' cần tham số adx_threshold.")
        adx = compute_adx(df)
        strong_down = (adx["ADX"] >= p["adx_threshold"]) & (adx["-DI"] > adx["+DI"])
        buy_signal, sell_signal = buy_signal & ~strong_down, sell_signal | strong_down
    conflict = buy_signal & sell_signal

    position.loc[buy_signal & ~conflict] = 1
    position.loc[sell_signal & ~conflict] = -1
    return position


def explain_single_stock_signals(df: pd.DataFrame, paras: dict) -> pd.DataFrame:
    """Phân tách rõ tín hiệu BB thuần vs bộ lọc ADX (để trực quan hóa các lệnh bị chặn/cắt lỗ)."""
    p = normalize_params(paras)
    bands = compute_bollinger_bands(df["Close"], p["bb_window"], p["bb_std"])
    adx = compute_adx(df)
    close = df["Close"].astype(float)
    lower, upper = bands["BB_Lower"], bands["BB_Upper"]
    raw_buy = (close.shift(1) <= lower.shift(1)) & (close > lower)
    raw_sell = (close.shift(1) < upper.shift(1)) & (close >= upper)
    thr = float(p.get("adx_threshold", 35.0))
    strong_down = (adx["ADX"] >= thr) & (adx["-DI"] > adx["+DI"])
    return pd.DataFrame(
        {
            "Close": close,
            "BB_Upper": upper,
            "BB_Middle": bands["BB_Middle"],
            "BB_Lower": lower,
            "PctB": bands["PctB"],
            "ADX": adx["ADX"],
            "+DI": adx["+DI"],
            "-DI": adx["-DI"],
            "StrongDown": strong_down,
            "BB_Buy": raw_buy,
            "ADX_Blocked_Buy": raw_buy & strong_down,
            "BB_Sell": raw_sell,
            "ADX_Stop_Signal": strong_down & ~raw_sell,
        },
        index=df.index,
    )


# ============================================================
# 4. BACKTEST ĐƠN MÃ & ĐÁNH GIÁ CHỈ TIÊU
# ============================================================
class GeneralStrategy(Strategy):
    size = POSITION_SIZE

    def init(self):
        self.signal = self.I(lambda x: x, self.data.position, name="Signal", overlay=False)

    def next(self):
        signal = self.data.position[-1]
        if signal == 1 and not self.position:
            self.buy(size=self.size)
        elif signal == -1 and self.position:
            self.position.close()


def backtest(
    df: pd.DataFrame,
    cash: float = CASH,
    commission: float = COMMISSION,
    size: float = POSITION_SIZE,
    trade_on_close: bool = TRADE_ON_CLOSE,
    finalize_trades: bool = FINALIZE_TRADES,
):
    signals = df["position"].fillna(0)
    cols = ["Open", "High", "Low", "Close"] + (["Volume"] if "Volume" in df.columns else [])
    data = df[cols].copy()
    data["position"] = signals.astype(float)

    n_tail = 1 if trade_on_close else 2
    tail = data["position"].iloc[-n_tail:].to_numpy()
    data.iloc[-n_tail:, data.columns.get_loc("position")] = np.where(tail == 1, 0.0, tail)

    bt = Backtest(
        data,
        GeneralStrategy,
        cash=cash,
        commission=commission,
        trade_on_close=trade_on_close,
        exclusive_orders=False,
        finalize_trades=finalize_trades,
    )
    stats = bt.run(size=size)
    trades = stats["_trades"]
    if len(trades):
        exit_bar = trades["ExitBar"].to_numpy().astype(int)
        sig_bar = np.clip(exit_bar - (0 if trade_on_close else 1), 0, len(data) - 1)
        sig_at_exit = data["position"].to_numpy()[sig_bar]
        trades["ClosedAtEnd"] = (exit_bar == len(data) - 1) & (sig_at_exit != -1)
    return bt, stats


def run_strategy_on_period(
    df: pd.DataFrame,
    paras,
    start=None,
    end=None,
    cash: float = CASH,
    commission: float = COMMISSION,
    size: float = POSITION_SIZE,
    strat: str = "BB",
) -> dict:
    p = normalize_params(paras)
    start_ts = pd.Timestamp(start) if start is not None else df.index[0]
    end_ts = pd.Timestamp(end) if end is not None else df.index[-1]
    hist = df.loc[:end_ts]
    hist = hist.assign(position=find_position(hist, p, strat=strat))
    eval_df = hist.loc[start_ts:]
    bt, stats = backtest(eval_df, cash=cash, commission=commission, size=size)
    return {
        "bt": bt,
        "stats": stats,
        "data": eval_df,
        "params": p,
        "strat": strat,
        "start": eval_df.index[0],
        "end": eval_df.index[-1],
    }


def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame | None = None,
    initial_capital: float | None = None,
    trading_days: int = TRADING_DAYS,
    rf_annual: float = RF_ANNUAL,
) -> dict:
    equity = pd.Series(equity, dtype=float).dropna()
    base = float(initial_capital) if initial_capital is not None else float(equity.iloc[0])
    rets = equity.pct_change()
    rets.iloc[0] = equity.iloc[0] / base - 1
    n = len(rets)
    growth = equity.iloc[-1] / base
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    rf_daily = (1 + rf_annual) ** (1 / trading_days) - 1
    excess = rets - rf_daily
    std = rets.std(ddof=1)
    downside = float(np.sqrt(np.mean(np.minimum(excess.to_numpy(), 0.0) ** 2)))
    drawdown = equity / np.maximum(equity.cummax(), base) - 1

    out = {
        "Start": equity.index[0],
        "End": equity.index[-1],
        "Sessions": n,
        "Equity Start": base,
        "Equity Final": float(equity.iloc[-1]),
        "Total Return [%]": (growth - 1) * 100,
        "CAGR [%]": (growth ** (1 / years) - 1) * 100 if years > 0 and growth > 0 else np.nan,
        "Annualized Return [%]": (growth ** (trading_days / n) - 1) * 100 if growth > 0 else np.nan,
        "Volatility (Ann.) [%]": std * np.sqrt(trading_days) * 100,
        "Sharpe Ratio": excess.mean() / std * np.sqrt(trading_days) if std > 0 else np.nan,
        "Sortino Ratio": excess.mean() / downside * np.sqrt(trading_days) if downside > 0 else np.nan,
        "Max. Drawdown [%]": float(drawdown.min()) * 100,
        "# Trades": np.nan,
        "Win Rate [%]": np.nan,
        "Profit Factor": np.nan,
        "Avg. Trade [%]": np.nan,
    }
    if trades is not None:
        out["# Trades"] = int(len(trades))
        if len(trades):
            pnl = trades["PnL"].astype(float)
            gross_profit, gross_loss = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
            out["Win Rate [%]"] = float((pnl > 0).mean() * 100)
            out["Profit Factor"] = (
                gross_profit / gross_loss
                if gross_loss > 0
                else (np.inf if gross_profit > 0 else np.nan)
            )
            out["Avg. Trade [%]"] = float(trades["ReturnPct"].mean() * 100)
    return out


def buy_and_hold_equity(close: pd.Series, cash: float = CASH, commission: float = COMMISSION) -> pd.Series:
    equity = cash * (1 - commission) * close.astype(float) / float(close.iloc[0])
    equity = equity.copy()
    equity.iloc[-1] = equity.iloc[-1] * (1 - commission)
    return equity.rename("Buy & Hold")


def evaluate_run(
    run: dict,
    cash: float = CASH,
    commission: float = COMMISSION,
    rf_annual: float = RF_ANNUAL,
) -> pd.DataFrame:
    stats = run["stats"]
    m_strat = compute_metrics(
        stats["_equity_curve"]["Equity"],
        stats["_trades"],
        initial_capital=cash,
        rf_annual=rf_annual,
    )
    m_strat["Exposure Time [%]"] = float(stats["Exposure Time [%]"])
    m_bh = compute_metrics(
        buy_and_hold_equity(run["data"]["Close"], cash, commission),
        None,
        initial_capital=cash,
        rf_annual=rf_annual,
    )
    m_bh["# Trades"] = 1
    m_bh["Exposure Time [%]"] = 100.0
    return pd.DataFrame({"Chiến lược": m_strat, "Buy & Hold": m_bh}).reindex(METRIC_ORDER)


def compute_drawdown_series(equity: pd.Series, initial_capital: float = CASH) -> pd.Series:
    peak = np.maximum(equity.cummax(), float(initial_capital))
    return (equity / peak - 1.0) * 100.0


# ============================================================
# 5. BƯỚC 13: BỘ MÁY DANH MỤC TOP 5 HOSE (BB+ADX & RSI+MACD)
# ============================================================
def build_panel_and_market(
    df_full: pd.DataFrame,
    date_format: str,
    use_adjusted_price: bool = True,
    lookback: int = PORT_LOOKBACK,
) -> tuple[dict[str, pd.DataFrame], dict, pd.Series]:
    """Chuẩn hóa toàn bộ 99 cổ phiếu HOSE + VNINDEX (group 1 lượt để tải ~2s) và tính bảng chỉ báo chung."""
    df = df_full.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()

    price_map = (
        {"adj_open": "Open", "adj_high": "High", "adj_low": "Low", "adj_close": "Close"}
        if use_adjusted_price
        else {"open": "Open", "high": "High", "low": "Low", "close": "Close"}
    )
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format=date_format, errors="coerce").dt.normalize()
    df = df.dropna(subset=["date"])
    df = df.rename(columns=price_map)
    df = df[["ticker", "date", "Open", "High", "Low", "Close", "volume"]].rename(columns={"volume": "Volume"})
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0)

    tol = 1e-6 * df["Close"].abs() + 1e-9
    max_oc = df[["Open", "Close"]].max(axis=1)
    min_oc = df[["Open", "Close"]].min(axis=1)
    bad = (
        (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        | (df["High"] < max_oc - tol)
        | (df["Low"] > min_oc + tol)
        | (df["High"] < df["Low"] - tol)
        | (df["Volume"] < 0)
    )
    df = df.loc[~bad].copy()
    df["High"] = df[["Open", "High", "Low", "Close"]].max(axis=1)
    df["Low"] = df[["Open", "High", "Low", "Close"]].min(axis=1)

    panel: dict[str, pd.DataFrame] = {}
    vnindex = pd.Series(dtype=float)
    for tk, grp in df.groupby("ticker", sort=True):
        g = grp.sort_values("date", kind="mergesort").drop_duplicates(subset="date", keep="last")
        g = g.set_index("date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        g.index.name = "Date"
        if len(g) < 3:
            continue
        if tk in INDEX_TICKERS:
            if tk == "VNINDEX":
                vnindex = g["Close"]
        else:
            g.attrs["ticker"] = tk
            panel[tk] = g

    mkt = build_market_from_panel(panel, lookback=lookback)
    return panel, mkt, vnindex


def build_market_from_panel(panel: dict[str, pd.DataFrame], lookback: int = PORT_LOOKBACK) -> dict:
    px = {
        c: pd.DataFrame({tk: d[c] for tk, d in panel.items()}).sort_index()
        for c in ("Open", "Close", "Volume")
    }
    adx = {tk: compute_adx(d) for tk, d in panel.items()}
    dates = px["Close"].index
    month_end = dates.to_series().groupby(dates.to_period("M")).last()
    schedule = {
        dates[dates.get_loc(t) + 1]: t
        for t in month_end
        if dates.get_loc(t) + 1 < len(dates)
    }
    return {
        **px,
        "Mark": px["Close"].ffill(),
        "Ret": px["Close"].pct_change(fill_method=None),
        "ADX": pd.DataFrame({tk: a["ADX"] for tk, a in adx.items()}),
        "DI": pd.DataFrame({tk: a["+DI"] - a["-DI"] for tk, a in adx.items()}),
        "PlusDI": pd.DataFrame({tk: a["+DI"] for tk, a in adx.items()}),
        "MinusDI": pd.DataFrame({tk: a["-DI"] for tk, a in adx.items()}),
        "Liq": (px["Close"] * px["Volume"]).rolling(lookback, min_periods=lookback).median(),
        "Dates": dates,
        "MonthEnd": month_end,
        "Schedule": schedule,
        "_cache": {},
    }


def _get_rsi_macd(mkt: dict, rsi_period: int, macd: tuple[int, int, int]):
    key = ("RSI_MACD", rsi_period, macd)
    cache = mkt["_cache"]
    if key not in cache:
        c, (fast, slow, sig) = mkt["Close"], macd
        d = c.diff()
        up, dn = (
            s.ewm(alpha=1 / rsi_period, adjust=False, min_periods=rsi_period).mean()
            for s in (d.clip(lower=0), -d.clip(upper=0))
        )
        rsi = (100 - 100 / (1 + up / dn)).mask((up == 0) & (dn == 0), 50)
        line = (
            c.ewm(span=fast, adjust=False, min_periods=fast).mean()
            - c.ewm(span=slow, adjust=False, min_periods=slow).mean()
        )
        cache[key] = (rsi, (line - line.ewm(span=sig, adjust=False, min_periods=sig).mean()) / c)
    return cache[key]


def select_top(
    mkt: dict,
    day: pd.Timestamp,
    cfg: dict,
    held=(),
    top_n: int = PORT_TOP_N,
    lookback: int = PORT_LOOKBACK,
    liq_drop_pct: float = PORT_LIQ_DROP_PCT,
) -> pd.Index:
    hist = mkt["Ret"].loc[:day].tail(lookback)
    liq = mkt["Liq"].loc[day]
    if len(hist) < lookback:
        return pd.Index([])
    base = hist.notna().all()
    ok = base & (liq >= liq.quantile(liq_drop_pct / 100.0))

    if "rsi_period" in cfg:
        rsi, macd_n = (x.loc[day] for x in _get_rsi_macd(mkt, cfg["rsi_period"], cfg["macd"]))
        stay = (rsi <= 80) & (macd_n > 0)
        ok &= rsi.between(50, 80) & (macd_n > 0)
        a, b, w = rsi, macd_n, cfg["w_rsi"]
    else:
        close = mkt["Close"].loc[:day].tail(int(cfg["bb_window"]))
        mid, sd = close.mean(), close.std(ddof=0)
        pct_b = (close.iloc[-1] - (mid - cfg["bb_std"] * sd)) / (2 * cfg["bb_std"] * sd)
        strong_down = (mkt["ADX"].loc[day] >= cfg["adx_threshold"]) & (mkt["DI"].loc[day] < 0)
        stay = (pct_b < 1) & ~strong_down
        ok &= (pct_b > 0) & (pct_b < 0.5) & close.notna().all() & ~strong_down
        a, b, w = 1 - pct_b, mkt["DI"].loc[day], cfg["w_bb"]

    score = (w * a[ok].rank(pct=True) + (1 - w) * b[ok].rank(pct=True)).sort_values(
        ascending=False, kind="mergesort"
    )
    keep = [tk for tk in held if (stay & base).get(tk, False)]
    return pd.Index(keep + [tk for tk in score.index if tk not in keep][: max(0, top_n - len(keep))])


def portfolio_weights(
    mkt: dict,
    day: pd.Timestamp,
    names,
    equal: bool = False,
    max_w: float = PORT_MAX_WEIGHT,
    lookback: int = PORT_LOOKBACK,
) -> pd.Series:
    n = len(names)
    invested = min(1.0, n * max_w)
    w0 = np.full(n, invested / n) if n else np.array([])
    if equal or n <= 1 or np.isclose(invested, n * max_w):
        return pd.Series(w0, index=names, dtype=float)
    cov = LedoitWolf().fit(mkt["Ret"].loc[:day, names].tail(lookback).to_numpy()).covariance_
    cov = cov / (np.trace(cov) / n)
    sol = minimize(
        lambda w: w @ cov @ w,
        w0,
        jac=lambda w: 2 * cov @ w,
        method="SLSQP",
        bounds=[(0, max_w)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - invested}],
    )
    if not sol.success:
        return pd.Series(w0, index=names, dtype=float)
    return pd.Series(np.clip(sol.x, 0, max_w), index=names)


def portfolio_backtest(
    mkt: dict,
    cfg: dict,
    start,
    end,
    equal: bool = False,
    cash_init: float = CASH,
    commission: float = COMMISSION,
    top_n: int = PORT_TOP_N,
    max_w: float = PORT_MAX_WEIGHT,
    lookback: int = PORT_LOOKBACK,
    liq_drop_pct: float = PORT_LIQ_DROP_PCT,
) -> tuple[pd.Series, pd.DataFrame]:
    cash, hold, equity, logs = float(cash_init), pd.Series(dtype=float), {}, []
    dates = mkt["Dates"]
    schedule = mkt["Schedule"]
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))

    for day in dates[mask]:
        op, vol = mkt["Open"].loc[day], mkt["Volume"].loc[day]
        blocked = (len(hold) > 0) and (
            (vol[hold.index] <= 0).any() or op[hold.index].isna().any()
        )
        if day in schedule and not blocked:
            sig = schedule[day]
            prev_held = list(hold.index)
            chosen = select_top(
                mkt, sig, cfg, held=prev_held, top_n=top_n, lookback=lookback, liq_drop_pct=liq_drop_pct
            )
            w = portfolio_weights(mkt, sig, chosen, equal=equal, max_w=max_w, lookback=lookback)
            w[(vol.reindex(w.index) <= 0) | op.reindex(w.index).isna()] = 0.0
            names = hold.index.union(w.index)
            old = (hold.reindex(names, fill_value=0) * op[names]).fillna(0)
            w = w.reindex(names, fill_value=0)
            before = cash + old.sum()
            if commission > 0 and before > 0:
                net = brentq(lambda x: x + commission * (x * w - old).abs().sum() - before, 0, before)
            else:
                net = before
            cash, target = net * (1 - w.sum()), net * w
            hold = target[target > 1e-9] / op[target[target > 1e-9].index]
            logs.append(
                {
                    "Ngày tín hiệu": sig,
                    "Ngày khớp": day,
                    **w[w > 0].to_dict(),
                    "Tiền mặt": float(1 - w.sum()),
                    "Vòng quay": float((target - old).abs().sum() / before) if before > 0 else 0.0,
                }
            )
        equity[day] = cash + (hold * mkt["Mark"].loc[day, hold.index]).sum()
    return pd.Series(equity, name="Equity"), pd.DataFrame(logs)


def inspect_rebalance_day(
    mkt: dict,
    sig_day: pd.Timestamp,
    cfg: dict,
    prev_held: list[str],
    top_n: int = PORT_TOP_N,
    max_w: float = PORT_MAX_WEIGHT,
    lookback: int = PORT_LOOKBACK,
    liq_drop_pct: float = PORT_LIQ_DROP_PCT,
) -> dict:
    """
    Hàm 'X-Quang Chiến Lược' tại 1 ngày tái cơ cấu cuối tháng `sig_day`:
    Trả về phễu lọc 99 mã, bảng chấm điểm chi tiết mọi mã, danh sách giữ/mua/bán/bị ADX chặn,
    và tỷ trọng Min Variance vs Chia đều.
    """
    all_tickers = list(mkt["Close"].columns)
    hist = mkt["Ret"].loc[:sig_day].tail(lookback)
    liq = mkt["Liq"].loc[sig_day]
    base = hist.notna().all()
    liq_thr = float(liq.quantile(liq_drop_pct / 100.0))
    pass_liq = base & (liq >= liq_thr)

    close = mkt["Close"].loc[:sig_day].tail(int(cfg["bb_window"]))
    mid, sd = close.mean(), close.std(ddof=0)
    pct_b = (close.iloc[-1] - (mid - cfg["bb_std"] * sd)) / (2 * cfg["bb_std"] * sd)
    adx_val = mkt["ADX"].loc[sig_day]
    di_diff = mkt["DI"].loc[sig_day]
    strong_down = (adx_val >= cfg["adx_threshold"]) & (di_diff < 0)

    pass_pctb = pass_liq & (pct_b > 0) & (pct_b < 0.5) & close.notna().all()
    blocked_by_adx = pass_pctb & strong_down
    pass_all = pass_pctb & ~strong_down

    stay = (pct_b < 1) & ~strong_down
    keep = [tk for tk in prev_held if (stay & base).get(tk, False)]
    sold_tp = [tk for tk in prev_held if tk not in keep and not bool(strong_down.get(tk, False))]
    sold_adx = [tk for tk in prev_held if tk not in keep and bool(strong_down.get(tk, False))]

    w_bb = float(cfg["w_bb"])
    score_s = (
        w_bb * (1 - pct_b[pass_all]).rank(pct=True)
        + (1 - w_bb) * di_diff[pass_all].rank(pct=True)
    ).sort_values(ascending=False, kind="mergesort")

    new_buys = [tk for tk in score_s.index if tk not in keep][: max(0, top_n - len(keep))]
    selected = pd.Index(keep + new_buys)

    w_mv = portfolio_weights(mkt, sig_day, selected, equal=False, max_w=max_w, lookback=lookback)
    w_ew = portfolio_weights(mkt, sig_day, selected, equal=True, max_w=max_w, lookback=lookback)

    # Bảng chi tiết các mã (ứng viên hợp lệ + mã đang giữ + mã bị ADX chặn)
    interesting = list(dict.fromkeys(list(selected) + sold_tp + sold_adx + list(score_s.index[:15]) + list(blocked_by_adx[blocked_by_adx].index)))
    rows = []
    for tk in interesting:
        if tk in keep:
            status = "🟢 Giữ tiếp (chưa chạm dải trên)"
        elif tk in new_buys:
            status = "🔵 Mua mới (Top 5 điểm cao)"
        elif tk in sold_adx:
            status = "🔴 Bán cắt lỗ (ADX giảm mạnh)"
        elif tk in sold_tp:
            status = "🟡 Bán chốt lời (chạm dải trên)"
        elif bool(blocked_by_adx.get(tk, False)):
            status = "⛔ Bị ADX chặn mua (né dao rơi)"
        elif bool(pass_all.get(tk, False)):
            status = "⚪ Đạt lọc (ngoài Top 5)"
        else:
            status = "⚪ Không đạt lọc"
        rows.append(
            {
                "Mã": tk,
                "Quyết định": status,
                "Giá đóng cửa": float(close.iloc[-1].get(tk, np.nan)),
                "%B": float(pct_b.get(tk, np.nan)),
                "ADX(14)": float(adx_val.get(tk, np.nan)),
                "+DI − −DI": float(di_diff.get(tk, np.nan)),
                "Score": float(score_s.get(tk, np.nan)),
                "Tỷ trọng MinVar [%]": float(w_mv.get(tk, 0.0) * 100),
                "Tỷ trọng Chia đều [%]": float(w_ew.get(tk, 0.0) * 100),
            }
        )
    detail_df = pd.DataFrame(rows)

    funnel = [
        ("1. Toàn rổ HOSE", len(all_tickers)),
        ("2. Đủ 60 phiên lịch sử", int(base.sum())),
        (f"3. Qua lọc thanh khoản (Top {100 - int(liq_drop_pct)}%)", int(pass_liq.sum())),
        ("4. Vùng bật dải dưới (0 < %B < 0.5)", int(pass_pctb.sum())),
        (f"5. Qua lọc ADX < {cfg['adx_threshold']} / không giảm mạnh", int(pass_all.sum())),
        (f"6. Danh mục cuối (Giữ {len(keep)} + Mua mới {len(new_buys)})", len(selected)),
    ]

    return {
        "sig_day": sig_day,
        "funnel": funnel,
        "keep": keep,
        "new_buys": new_buys,
        "sold_tp": sold_tp,
        "sold_adx": sold_adx,
        "blocked_by_adx": list(blocked_by_adx[blocked_by_adx].index),
        "selected": list(selected),
        "w_mv": w_mv,
        "w_ew": w_ew,
        "cash_mv": float(1.0 - w_mv.sum()),
        "cash_ew": float(1.0 - w_ew.sum()),
        "detail_df": detail_df,
    }


def portfolio_grid_search(
    mkt: dict,
    grid: dict,
    train_period=TRAIN_PERIOD,
    valid_period=VALID_PERIOD,
    cash: float = CASH,
    commission: float = COMMISSION,
    top_n: int = PORT_TOP_N,
    max_w: float = PORT_MAX_WEIGHT,
    rf_annual: float = RF_ANNUAL,
) -> tuple[dict, pd.DataFrame]:
    cfgs = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    rows = []
    for c in cfgs:
        eq_tr, _ = portfolio_backtest(
            mkt, c, *train_period, equal=False, cash_init=cash, commission=commission, top_n=top_n, max_w=max_w
        )
        eq_va, _ = portfolio_backtest(
            mkt, c, *valid_period, equal=False, cash_init=cash, commission=commission, top_n=top_n, max_w=max_w
        )
        s_tr = compute_metrics(eq_tr, initial_capital=cash, rf_annual=rf_annual)["Sharpe Ratio"]
        s_va = compute_metrics(eq_va, initial_capital=cash, rf_annual=rf_annual)["Sharpe Ratio"]
        rows.append({**c, "Sharpe Training": s_tr, "Sharpe Validation": s_va})
    df = pd.DataFrame(rows)
    df["Điểm chọn"] = df[["Sharpe Training", "Sharpe Validation"]].min(axis=1, skipna=False)
    best_idx = int(df["Điểm chọn"].fillna(-np.inf).to_numpy().argmax())
    best = cfgs[best_idx]
    return best, df.sort_values("Điểm chọn", ascending=False, na_position="last").reset_index(drop=True)


def chain_equity(parts: dict[str, pd.Series], cash: float = CASH) -> pd.Series:
    out, base = [], float(cash)
    for eq in parts.values():
        out.append(eq / float(cash) * base)
        base = float(out[-1].iloc[-1])
    return pd.concat(out)


def portfolio_walk_forward(
    mkt: dict,
    vnindex: pd.Series,
    cash: float = CASH,
    commission: float = COMMISSION,
    top_n: int = PORT_TOP_N,
    max_w: float = PORT_MAX_WEIGHT,
    rf_annual: float = RF_ANNUAL,
) -> dict:
    wfo_cfg = []
    wfo_parts = {BB_LABEL: {}, RM_LABEL: {}, VNI_LABEL: {}}
    for v_start, t_start, t_end in WFO_PORT_FOLDS:
        v_s, t_s = pd.Timestamp(v_start), pd.Timestamp(t_start)
        fold = f"{t_s:%m/%Y}–{pd.Timestamp(t_end):%m/%Y}"
        train = (TRAIN_PERIOD[0], v_s - pd.Timedelta(days=1))
        valid = (v_s, t_s - pd.Timedelta(days=1))
        best_bb, _ = portfolio_grid_search(
            mkt, PORT_GRID, train, valid, cash=cash, commission=commission, top_n=top_n, max_w=max_w, rf_annual=rf_annual
        )
        best_rm, _ = portfolio_grid_search(
            mkt, RM_GRID, train, valid, cash=cash, commission=commission, top_n=top_n, max_w=max_w, rf_annual=rf_annual
        )
        wfo_cfg.append({"Giai đoạn Testing": fold, BB_LABEL: str(best_bb), RM_LABEL: str(best_rm)})
        wfo_parts[BB_LABEL][fold] = portfolio_backtest(
            mkt, best_bb, t_s, t_end, equal=False, cash_init=cash, commission=commission, top_n=top_n, max_w=max_w
        )[0]
        wfo_parts[RM_LABEL][fold] = portfolio_backtest(
            mkt, best_rm, t_s, t_end, equal=False, cash_init=cash, commission=commission, top_n=top_n, max_w=max_w
        )[0]
        wfo_parts[VNI_LABEL][fold] = buy_and_hold_equity(vnindex.loc[t_s:t_end], cash=cash, commission=commission)

    wfo_cfg_df = pd.DataFrame(wfo_cfg)
    wfo_ret_df = pd.DataFrame(
        {
            name: {
                f: compute_metrics(eq, initial_capital=cash, rf_annual=rf_annual)["Total Return [%]"]
                for f, eq in parts.items()
            }
            for name, parts in wfo_parts.items()
        }
    )
    chained = {name: chain_equity(parts, cash=cash) for name, parts in wfo_parts.items()}
    wfo_summary_df = pd.DataFrame(
        {name: compute_metrics(eq, initial_capital=cash, rf_annual=rf_annual) for name, eq in chained.items()}
    ).T[PORT_METRIC_ROWS].astype(float)
    return {
        "cfg_df": wfo_cfg_df,
        "ret_df": wfo_ret_df,
        "summary_df": wfo_summary_df,
        "chained": chained,
    }


def run_anti_lookahead_test(panel: dict[str, pd.DataFrame], mkt: dict, cfg_bb: dict, cfg_rm: dict) -> dict:
    """Kiểm thử chống nhìn tương lai (Bước 13.5): làm nhiễu toàn bộ dữ liệu sau điểm cắt giữa chuỗi."""
    dates = mkt["Dates"]
    cut = dates[len(dates) // 2]
    rng = np.random.default_rng(SEED)
    noisy = {}
    for tk, d in panel.items():
        d_copy = d.copy()
        after = d_copy.index > cut
        noise = np.exp(rng.normal(0, 0.05, len(d_copy)))
        for c in ("Open", "High", "Low", "Close"):
            d_copy[c] = np.where(after, d_copy[c] * noise, d_copy[c])
        d_copy["Volume"] = np.where(after, d_copy["Volume"] * rng.uniform(0, 2, len(d_copy)), d_copy["Volume"])
        noisy[tk] = d_copy

    signal_days = [t for t in mkt["MonthEnd"] if t <= cut][-6:]

    def snap(market_obj):
        weights = [
            portfolio_weights(market_obj, t, select_top(market_obj, t, cfg)).round(10).to_dict()
            for cfg in (cfg_bb, cfg_rm)
            for t in signal_days
        ]
        eq = portfolio_backtest(market_obj, cfg_bb, TRAIN_PERIOD[0], cut)[0].round(6).tolist()
        return weights, eq

    real_snap = snap(mkt)
    noisy_mkt = build_market_from_panel(noisy)
    noisy_snap = snap(noisy_mkt)
    passed = real_snap == noisy_snap
    return {
        "passed": passed,
        "cut_date": str(cut.date()),
        "n_signal_days": len(signal_days),
    }


# ============================================================
# 6. XUẤT EXCEL RA BỘ NHỚ
# ============================================================
def _excel_ready(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [" | ".join(map(str, c)) for c in out.columns]
    for c in out.columns:
        s = out[c]
        if pd.api.types.is_timedelta64_dtype(s):
            out[c] = s.dt.total_seconds() / 86400
        elif isinstance(s.dtype, pd.DatetimeTZDtype):
            out[c] = s.dt.tz_localize(None)
        elif s.dtype == object:
            out[c] = s.map(
                lambda v: v.total_seconds() / 86400
                if isinstance(v, pd.Timedelta)
                else (str(v) if isinstance(v, (list, dict, tuple, set)) else v)
            )
    return out


def build_excel_bytes(sheets: dict[str, tuple[pd.DataFrame, bool]]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, (frame, use_index) in sheets.items():
            if frame is not None and not frame.empty:
                _excel_ready(frame).to_excel(writer, sheet_name=name[:31], index=use_index)
    buf.seek(0)
    return buf.getvalue()
