"""
Lõi định lượng (Quant Engine) cho chiến lược Bollinger Bands (HOSE 2020–2023).
Trích xuất và đồng bộ 100% logic từ BTN5_BollingerBands.ipynb.
"""

from __future__ import annotations

import io
import os
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import backtesting._util as _bt_util
import backtesting.backtesting as _bt_mod
from backtesting import Backtest, Strategy
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe

warnings.filterwarnings("ignore", category=UserWarning, module="backtesting")
# Tắt progress bar của Backtesting.py để chạy nhanh và sạch log trên Streamlit
_no_tqdm = lambda seq, *args, **kwargs: seq
_bt_util._tqdm = _no_tqdm
_bt_mod._tqdm = _no_tqdm

# ============================================================
# 1. CẤU HÌNH MẶC ĐỊNH (ĐỒNG BỘ NOTEBOOK)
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
BB_ACB_OPT = {"bb_window": 24, "bb_std": 1.25}  # Tham số chọn qua Validation cho ACB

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
MAX_EVALS = 100
MAX_EVALS_MULTI = 100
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
    "Testing": "Testing (2023 – Ngoài mẫu)",
}

TOP_K_VALID = 10
MIN_TRADES_VALID = 2

WFO_TRAIN_BARS = 250
WFO_TEST_BARS = 126
WFO_MIN_TEST_BARS = 30
WFO_MAX_EVALS = 40
WFO_MIN_TRADES = 3

FEE_LIST = [0.0, 0.001, 0.0015, 0.0025, 0.004]
SENS_STEPS = 2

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


# ============================================================
# 2. ĐỌC & CHUẨN HÓA DỮ LIỆU
# ============================================================
def locate_data_source() -> str:
    """Ưu tiên file nén trong repo → file CSV ở thư mục cha → URL GitHub."""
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
    """Đọc dữ liệu gốc HOSE; trả về (df_full, date_format_used, source_path)."""
    src = source or locate_data_source()
    df_full = pd.read_csv(src, low_memory=False)
    df_full.columns = [str(c).strip().lower() for c in df_full.columns]
    date_fmt = detect_date_format(df_full["date"])
    return df_full, date_fmt, src


def list_available_tickers(df_full: pd.DataFrame, min_rows: int = 400) -> list[str]:
    """Liệt kê danh sách mã cổ phiếu (đủ dài để chạy đủ 3 kỳ Train/Valid/Test)."""
    t = df_full["ticker"].astype(str).str.strip().str.upper()
    counts = t.value_counts()
    tickers = sorted(
        [tk for tk, cnt in counts.items() if cnt >= min_rows and tk not in INDEX_TICKERS]
    )
    return tickers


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
# 3. CHỈ BÁO BOLLINGER BANDS & TÍN HIỆU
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


def compute_bollinger_bands(close: pd.Series, bb_window=20, bb_std=2.0) -> pd.DataFrame:
    w, k = validate_bb_params(bb_window, bb_std, n_obs=len(close))
    close = close.astype(float)
    middle = close.rolling(window=w, min_periods=w).mean()
    sigma = close.rolling(window=w, min_periods=w).std(ddof=0)
    return pd.DataFrame(
        {
            "BB_Middle": middle,
            "BB_Upper": middle + k * sigma,
            "BB_Lower": middle - k * sigma,
            "BB_Std": sigma,
        },
        index=close.index,
    )


def normalize_params(paras) -> dict:
    if isinstance(paras, dict):
        w_raw, k_raw = paras["bb_window"], paras["bb_std"]
    elif isinstance(paras, (list, tuple, np.ndarray, pd.Series)) and len(paras) >= 2:
        w_raw, k_raw = paras[0], paras[1]
    else:
        raise ValueError(f"Không đọc được tham số: {paras!r}")
    w, k = validate_bb_params(w_raw, k_raw)
    return {"bb_window": w, "bb_std": k}


def find_position(df: pd.DataFrame, paras, strat="BB") -> pd.Series:
    p = normalize_params(paras)
    validate_bb_params(p["bb_window"], p["bb_std"], n_obs=len(df))
    position = pd.Series(0.0, index=df.index, name="position")
    bands = compute_bollinger_bands(df["Close"], p["bb_window"], p["bb_std"])
    close = df["Close"].astype(float)
    lower, upper = bands["BB_Lower"], bands["BB_Upper"]

    buy_signal = (close.shift(1) <= lower.shift(1)) & (close > lower)
    sell_signal = (close.shift(1) < upper.shift(1)) & (close >= upper)
    conflict = buy_signal & sell_signal

    position.loc[buy_signal & ~conflict] = 1
    position.loc[sell_signal & ~conflict] = -1
    return position


# ============================================================
# 4. BACKTESTING & ĐÁNH GIÁ CHỈ TIÊU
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
    n_suppressed = int((tail == 1).sum())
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
    stats.attrs = {"suppressed_last_buys": n_suppressed}
    return bt, stats


def run_strategy_on_period(
    df: pd.DataFrame,
    paras,
    start=None,
    end=None,
    cash: float = CASH,
    commission: float = COMMISSION,
    size: float = POSITION_SIZE,
    trade_on_close: bool = TRADE_ON_CLOSE,
    finalize_trades: bool = FINALIZE_TRADES,
    strat: str = "BB",
) -> dict:
    p = normalize_params(paras)
    start_ts = pd.Timestamp(start) if start is not None else df.index[0]
    end_ts = pd.Timestamp(end) if end is not None else df.index[-1]
    hist = df.loc[:end_ts]
    if hist.empty:
        raise ValueError(f"Không có dữ liệu đến {end_ts.date()}.")
    hist = hist.assign(position=find_position(hist, p, strat=strat))
    eval_df = hist.loc[start_ts:]
    if len(eval_df) < 3:
        raise ValueError(f"Kỳ {start_ts.date()} – {end_ts.date()} có ít hơn 3 phiên.")
    bt, stats = backtest(
        eval_df,
        cash=cash,
        commission=commission,
        size=size,
        trade_on_close=trade_on_close,
        finalize_trades=finalize_trades,
    )
    return {
        "bt": bt,
        "stats": stats,
        "data": eval_df,
        "params": p,
        "n_warmup_bars": len(hist) - len(eval_df),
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
    return pd.DataFrame({"Chiến lược BB": m_strat, "Buy & Hold": m_bh}).reindex(METRIC_ORDER)


def compute_drawdown_series(equity: pd.Series, initial_capital: float = CASH) -> pd.Series:
    peak = np.maximum(equity.cummax(), float(initial_capital))
    return (equity / peak - 1.0) * 100.0


# ============================================================
# 5. TỐI ƯU HÓA HYPEROPT, GRID SEARCH, VALIDATION & WFO
# ============================================================
def build_search_space(cfg=SEARCH_SPACE_CFG):
    w_lo, w_hi, w_step = cfg["bb_window"]
    s_lo, s_hi, s_step = cfg["bb_std"]
    return {
        "bb_window": hp.quniform("bb_window", w_lo, w_hi, w_step),
        "bb_std": hp.quniform("bb_std", s_lo, s_hi, s_step),
    }


def score(
    paras,
    df,
    start,
    end,
    cash=CASH,
    commission=COMMISSION,
    strat="BB",
    fitness=FITNESS,
    min_trades=MIN_TRADES,
    penalty=PENALTY_LOSS,
    rf_annual=RF_ANNUAL,
):
    result = {
        "status": STATUS_OK,
        "loss": float(penalty),
        "valid": False,
        "note": "",
        "bb_window": np.nan,
        "bb_std": np.nan,
        "fitness_value": np.nan,
    }
    try:
        p = normalize_params(paras)
    except (ValueError, KeyError, TypeError) as e:
        result["note"] = f"Tham số không hợp lệ: {e}"
        return result
    result.update(p)
    try:
        run = run_strategy_on_period(df, p, start, end, cash=cash, commission=commission, strat=strat)
        m = compute_metrics(
            run["stats"]["_equity_curve"]["Equity"],
            run["stats"]["_trades"],
            initial_capital=cash,
            rf_annual=rf_annual,
        )
    except Exception as e:
        result["note"] = f"Lỗi backtest: {type(e).__name__}: {e}"
        return result

    result.update(
        {
            "total_return_pct": m["Total Return [%]"],
            "cagr_pct": m["CAGR [%]"],
            "sharpe": m["Sharpe Ratio"],
            "sortino": m["Sortino Ratio"],
            "max_dd_pct": m["Max. Drawdown [%]"],
            "n_trades": m["# Trades"],
            "win_rate_pct": m["Win Rate [%]"],
            "profit_factor": m["Profit Factor"],
        }
    )
    if m["# Trades"] < min_trades:
        result["note"] = f"Số giao dịch {m['# Trades']} < {min_trades}"
        return result
    value = m["Total Return [%]"] if fitness == "return" else m["Sharpe Ratio"]
    if value is None or not np.isfinite(value):
        result["note"] = "Chỉ tiêu tối ưu là NaN/vô cực"
        return result
    result.update(loss=-float(value), valid=True, fitness_value=float(value), note="OK")
    return result


def trials_to_dataframe(trials: Trials) -> pd.DataFrame:
    rows = []
    for t in trials.trials:
        vals = {k: (v[0] if len(v) else np.nan) for k, v in t["misc"]["vals"].items()}
        row = {"tid": t["tid"], "raw_bb_window": vals.get("bb_window"), "raw_bb_std": vals.get("bb_std")}
        row.update(t["result"])
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("tid").reset_index(drop=True)
    out["bb_std"] = out["bb_std"].astype(float).round(6)
    out["valid"] = out["valid"].astype(bool)
    return out


def optimize_params(
    df: pd.DataFrame,
    start,
    end,
    max_evals: int = MAX_EVALS,
    seed: int = SEED,
    fitness: str = FITNESS,
    min_trades: int = MIN_TRADES,
    cash: float = CASH,
    commission: float = COMMISSION,
    rf_annual: float = RF_ANNUAL,
):
    trials = Trials()
    objective = partial(
        score,
        df=df,
        start=start,
        end=end,
        cash=cash,
        commission=commission,
        strat="BB",
        fitness=fitness,
        min_trades=min_trades,
        penalty=PENALTY_LOSS,
        rf_annual=rf_annual,
    )
    fmin(
        fn=objective,
        space=build_search_space(SEARCH_SPACE_CFG),
        algo=tpe.suggest,
        max_evals=max_evals,
        trials=trials,
        rstate=np.random.default_rng(seed),
        show_progressbar=False,
    )
    tdf = trials_to_dataframe(trials)
    valid = tdf[tdf["valid"]]
    if valid.empty:
        return None, tdf
    best_row = valid.sort_values(["loss", "tid"]).iloc[0]
    return {"bb_window": int(best_row["bb_window"]), "bb_std": float(best_row["bb_std"])}, tdf


def run_full_grid_search(
    df: pd.DataFrame,
    start=TRAIN_PERIOD[0],
    end=TRAIN_PERIOD[1],
    fitness: str = FITNESS,
    min_trades: int = MIN_TRADES,
    cash: float = CASH,
    commission: float = COMMISSION,
    rf_annual: float = RF_ANNUAL,
) -> tuple[dict | None, pd.DataFrame]:
    w_lo, w_hi, w_st = SEARCH_SPACE_CFG["bb_window"]
    s_lo, s_hi, s_st = SEARCH_SPACE_CFG["bb_std"]
    grid_windows = list(range(w_lo, w_hi + 1, w_st))
    grid_stds = list(np.round(np.arange(s_lo, s_hi + s_st / 2, s_st), 6))

    grid_rows = []
    for w in grid_windows:
        for k in grid_stds:
            res = score(
                {"bb_window": w, "bb_std": k},
                df,
                start,
                end,
                cash=cash,
                commission=commission,
                fitness=fitness,
                min_trades=min_trades,
                rf_annual=rf_annual,
            )
            grid_rows.append(res)

    grid_df = pd.DataFrame(grid_rows)
    grid_df["bb_window"] = grid_df["bb_window"].astype(int)
    grid_df["bb_std"] = grid_df["bb_std"].astype(float).round(6)
    grid_df["valid"] = grid_df["valid"].astype(bool)

    valid = grid_df[grid_df["valid"]].sort_values(["loss", "bb_window", "bb_std"])
    if valid.empty:
        return None, grid_df
    best = valid.iloc[0]
    return {"bb_window": int(best["bb_window"]), "bb_std": float(best["bb_std"])}, grid_df


def select_on_validation(
    df: pd.DataFrame,
    trials_df: pd.DataFrame,
    top_k: int = TOP_K_VALID,
    valid_period=VALID_PERIOD,
    fitness: str = FITNESS,
    min_trades: int = MIN_TRADES_VALID,
    cash: float = CASH,
    commission: float = COMMISSION,
    rf_annual: float = RF_ANNUAL,
):
    w_lo, w_hi, w_step = SEARCH_SPACE_CFG["bb_window"]
    s_lo, s_hi, s_step = SEARCH_SPACE_CFG["bb_std"]
    valid_cache = {}

    def eval_valid(w, k):
        key = (int(w), round(float(k), 6))
        if key not in valid_cache:
            run = run_strategy_on_period(
                df,
                {"bb_window": key[0], "bb_std": key[1]},
                *valid_period,
                cash=cash,
                commission=commission,
            )
            ev = evaluate_run(run, cash=cash, commission=commission, rf_annual=rf_annual)["Chiến lược BB"]
            v = ev["Total Return [%]"] if fitness == "return" else ev["Sharpe Ratio"]
            ok_flag = bool(ev["# Trades"] >= min_trades and pd.notna(v) and np.isfinite(v))
            valid_cache[key] = (ev, v, ok_flag)
        return valid_cache[key]

    cands = (
        trials_df[trials_df["valid"]]
        .sort_values(["loss", "tid"])
        .drop_duplicates(subset=["bb_window", "bb_std"], keep="first")
        .head(top_k)
    )
    if cands.empty:
        return dict(BB_DEFAULT), pd.DataFrame(), "Không có ứng viên Training hợp lệ → dùng BB(20, 2)."

    rows = []
    for rank, (_, r) in enumerate(cands.iterrows(), start=1):
        w0, k0 = int(r["bb_window"]), round(float(r["bb_std"]), 6)
        ev, v_val, ok_self = eval_valid(w0, k0)
        nbr_vals = []
        for dw in (-w_step, 0, w_step):
            for dk in (-s_step, 0, s_step):
                if dw == 0 and dk == 0:
                    continue
                nw, nk = w0 + dw, round(k0 + dk, 6)
                if w_lo <= nw <= w_hi and s_lo - 1e-9 <= nk <= s_hi + 1e-9:
                    _, nv, ok_n = eval_valid(nw, nk)
                    if ok_n:
                        nbr_vals.append(float(nv))
        nbr_mean = float(np.mean(nbr_vals)) if nbr_vals else np.nan
        robust_score = (
            (0.5 * float(v_val) + 0.5 * nbr_mean)
            if (ok_self and nbr_vals)
            else (float(v_val) if ok_self else np.nan)
        )
        is_spike = bool(
            ok_self and nbr_vals and ((float(v_val) - nbr_mean) > (0.3 if fitness == "sharpe" else 10.0))
        )
        rows.append(
            {
                "Hạng Training": rank,
                "bb_window": w0,
                "bb_std": k0,
                "Training chỉ tiêu tối ưu": r["fitness_value"],
                "Training Return [%]": r["total_return_pct"],
                "Training Sharpe": r["sharpe"],
                "Training # Trades": r["n_trades"],
                "Validation chỉ tiêu tối ưu": v_val,
                "Validation lân cận (TB)": nbr_mean,
                "Số lân cận hợp lệ": len(nbr_vals),
                "Điểm ổn định (Robust)": robust_score,
                "Cảnh báo spike": is_spike,
                "Validation Return [%]": ev["Total Return [%]"],
                "Validation Sharpe": ev["Sharpe Ratio"],
                "Validation Max DD [%]": ev["Max. Drawdown [%]"],
                "Validation # Trades": ev["# Trades"],
                "Hợp lệ trên Validation": ok_self,
            }
        )

    cand_df = pd.DataFrame(rows)
    ok = cand_df[cand_df["Hợp lệ trên Validation"]]
    if ok.empty:
        chosen = cand_df.iloc[0]
        note = "Không bộ nào hợp lệ trên Validation → giữ bộ tốt nhất Training."
    else:
        chosen = ok.sort_values(
            ["Điểm ổn định (Robust)", "Validation chỉ tiêu tối ưu", "Hạng Training"],
            ascending=[False, False, True],
        ).iloc[0]
        note = (
            f"Chọn bộ có Điểm ổn định (0.5×Valid + 0.5×TB lân cận) cao nhất trong top-{len(cand_df)} Training."
            + (" (Lưu ý: điểm chọn có chênh lệch lớn so với lân cận)." if chosen["Cảnh báo spike"] else "")
        )
    return {"bb_window": int(chosen["bb_window"]), "bb_std": float(chosen["bb_std"])}, cand_df, note


def walk_forward(
    df: pd.DataFrame,
    train_bars: int = WFO_TRAIN_BARS,
    test_bars: int = WFO_TEST_BARS,
    max_evals: int = WFO_MAX_EVALS,
    seed: int = SEED,
    fitness: str = FITNESS,
    min_trades: int = WFO_MIN_TRADES,
    min_test_bars: int = WFO_MIN_TEST_BARS,
    cash: float = CASH,
    commission: float = COMMISSION,
    rf_annual: float = RF_ANNUAL,
):
    n, idx = len(df), df.index
    warmup_bars = int(SEARCH_SPACE_CFG["bb_window"][1])
    folds, oos_returns = [], []
    start, k = warmup_bars, 0

    while start + train_bars + min_test_bars <= n:
        tr_s, tr_e = idx[start], idx[start + train_bars - 1]
        te_s_i, te_e_i = start + train_bars, min(start + train_bars + test_bars, n) - 1
        te_s, te_e = idx[te_s_i], idx[te_e_i]

        best, tdf = optimize_params(
            df,
            tr_s,
            tr_e,
            max_evals=max_evals,
            seed=seed + k,
            fitness=fitness,
            min_trades=min_trades,
            cash=cash,
            commission=commission,
            rf_annual=rf_annual,
        )
        bh_close = df["Close"].loc[te_s:te_e]
        row = {
            "Fold": k + 1,
            "Train từ": tr_s.date(),
            "Train đến": tr_e.date(),
            "Test từ": te_s.date(),
            "Test đến": te_e.date(),
            "Số phiên Test": te_e_i - te_s_i + 1,
            "B&H Test Return [%]": compute_metrics(
                buy_and_hold_equity(bh_close, cash, commission),
                initial_capital=cash,
                rf_annual=rf_annual,
            )["Total Return [%]"],
        }
        if best is None:
            r = pd.Series(0.0, index=bh_close.index)
            row.update(
                {
                    "bb_window": np.nan,
                    "bb_std": np.nan,
                    "Ghi chú": "Không có tham số hợp lệ → giữ tiền mặt",
                    "OOS Return [%]": 0.0,
                    "OOS Sharpe": np.nan,
                    "OOS Max DD [%]": 0.0,
                    "OOS # Trades": 0,
                }
            )
        else:
            best_row = tdf[tdf["valid"]].sort_values(["loss", "tid"]).iloc[0]
            run = run_strategy_on_period(df, best, te_s, te_e, cash=cash, commission=commission)
            eq = run["stats"]["_equity_curve"]["Equity"]
            r = eq.pct_change()
            r.iloc[0] = eq.iloc[0] / cash - 1
            m = compute_metrics(eq, run["stats"]["_trades"], initial_capital=cash, rf_annual=rf_annual)
            row.update(
                {
                    "bb_window": best["bb_window"],
                    "bb_std": best["bb_std"],
                    "Ghi chú": "OK",
                    f"IS {fitness}": best_row["fitness_value"],
                    "IS Return [%]": best_row["total_return_pct"],
                    "OOS Return [%]": m["Total Return [%]"],
                    "OOS Sharpe": m["Sharpe Ratio"],
                    "OOS Max DD [%]": m["Max. Drawdown [%]"],
                    "OOS # Trades": m["# Trades"],
                }
            )
        folds.append(row)
        oos_returns.append(r)
        start += test_bars
        k += 1

    if not folds:
        raise ValueError("Dữ liệu không đủ cho Walk-Forward với cấu hình hiện tại.")
    oos_r = pd.concat(oos_returns)
    oos_equity = (cash * (1 + oos_r).cumprod()).rename("WFO ngoài mẫu")
    bh_equity = buy_and_hold_equity(df["Close"].loc[oos_r.index[0] : oos_r.index[-1]], cash, commission)
    return pd.DataFrame(folds), oos_equity, bh_equity


def run_fee_sensitivity(
    df: pd.DataFrame,
    params: dict,
    fee_list=FEE_LIST,
    cash: float = CASH,
    rf_annual: float = RF_ANNUAL,
) -> pd.DataFrame:
    rows = []
    for fee in fee_list:
        for period_name, (s, e) in PERIODS.items():
            run = run_strategy_on_period(df, params, s, e, cash=cash, commission=fee)
            ev = evaluate_run(run, cash=cash, commission=fee, rf_annual=rf_annual)
            rows.append(
                {
                    "Phí mỗi chiều [%]": fee * 100,
                    "Kỳ": period_name,
                    "BB Return [%]": ev.loc["Total Return [%]", "Chiến lược BB"],
                    "BB Sharpe": ev.loc["Sharpe Ratio", "Chiến lược BB"],
                    "BB # Trades": ev.loc["# Trades", "Chiến lược BB"],
                    "B&H Return [%]": ev.loc["Total Return [%]", "Buy & Hold"],
                }
            )
    return pd.DataFrame(rows)


def run_param_sensitivity(
    df: pd.DataFrame,
    center_params: dict,
    steps: int = SENS_STEPS,
    cash: float = CASH,
    commission: float = COMMISSION,
    rf_annual: float = RF_ANNUAL,
) -> pd.DataFrame:
    w0, k0 = int(center_params["bb_window"]), float(center_params["bb_std"])
    w_step, s_step = SEARCH_SPACE_CFG["bb_window"][2], SEARCH_SPACE_CFG["bb_std"][2]
    sens_windows = [w0 + i * w_step for i in range(-steps, steps + 1) if w0 + i * w_step >= 2]
    sens_stds = [round(k0 + j * s_step, 6) for j in range(-steps, steps + 1) if k0 + j * s_step > 0]

    rows = []
    for period_name in ["Training", "Validation", "Testing"]:
        s, e = PERIODS[period_name]
        for w in sens_windows:
            for k in sens_stds:
                run = run_strategy_on_period(
                    df, {"bb_window": w, "bb_std": k}, s, e, cash=cash, commission=commission
                )
                m = compute_metrics(
                    run["stats"]["_equity_curve"]["Equity"],
                    run["stats"]["_trades"],
                    initial_capital=cash,
                    rf_annual=rf_annual,
                )
                rows.append(
                    {
                        "Kỳ": period_name,
                        "bb_window": w,
                        "bb_std": k,
                        "Return [%]": m["Total Return [%]"],
                        "Sharpe": m["Sharpe Ratio"],
                        "# Trades": m["# Trades"],
                        "Max DD [%]": m["Max. Drawdown [%]"],
                    }
                )
    return pd.DataFrame(rows)


def benchmark_multi_tickers(
    df_full: pd.DataFrame,
    date_format: str,
    tickers=BENCHMARK_TICKERS,
    use_adjusted_price: bool = True,
    max_evals: int = MAX_EVALS_MULTI,
    seed: int = SEED,
    fitness: str = FITNESS,
    cash: float = CASH,
    commission: float = COMMISSION,
    rf_annual: float = RF_ANNUAL,
) -> pd.DataFrame:
    rows = []
    for i, tk in enumerate(tickers):
        tk = tk.strip().upper()
        sub_df = prepare_stock_data(
            df_full,
            tk,
            use_adjusted_price=use_adjusted_price,
            date_format=date_format,
            invalid_ohlc="drop",
        )
        best_p, tdf = None, None
        used_min_t = MIN_TRADES
        # Dùng seed=SEED cho ACB (i=0) để đồng bộ 100% với luồng chính
        tk_seed = seed if i == 0 else seed + i * 10
        for mt in (MIN_TRADES, 3, 1):
            best_p, tdf = optimize_params(
                sub_df,
                TRAIN_PERIOD[0],
                TRAIN_PERIOD[1],
                max_evals=max_evals,
                seed=tk_seed,
                fitness=fitness,
                min_trades=mt,
                cash=cash,
                commission=commission,
                rf_annual=rf_annual,
            )
            used_min_t = mt
            if best_p is not None:
                break
        if best_p is None:
            chosen_p = dict(BB_DEFAULT)
            note = "Không tìm được bộ hợp lệ → dùng mặc định (20, 2)"
        else:
            chosen_p, _, _ = select_on_validation(
                sub_df, tdf, fitness=fitness, cash=cash, commission=commission, rf_annual=rf_annual
            )
            note = f"Tối ưu {max_evals} evals (min_trades={used_min_t})"

        ev_v_opt = evaluate_run(
            run_strategy_on_period(sub_df, chosen_p, *VALID_PERIOD, cash=cash, commission=commission),
            cash=cash,
            commission=commission,
            rf_annual=rf_annual,
        )["Chiến lược BB"]
        ev_v_def = evaluate_run(
            run_strategy_on_period(sub_df, BB_DEFAULT, *VALID_PERIOD, cash=cash, commission=commission),
            cash=cash,
            commission=commission,
            rf_annual=rf_annual,
        )["Chiến lược BB"]
        ev_v_bh = evaluate_run(
            run_strategy_on_period(sub_df, BB_DEFAULT, *VALID_PERIOD, cash=cash, commission=commission),
            cash=cash,
            commission=commission,
            rf_annual=rf_annual,
        )["Buy & Hold"]

        ev_t_opt = evaluate_run(
            run_strategy_on_period(sub_df, chosen_p, *TEST_PERIOD, cash=cash, commission=commission),
            cash=cash,
            commission=commission,
            rf_annual=rf_annual,
        )["Chiến lược BB"]
        ev_t_def = evaluate_run(
            run_strategy_on_period(sub_df, BB_DEFAULT, *TEST_PERIOD, cash=cash, commission=commission),
            cash=cash,
            commission=commission,
            rf_annual=rf_annual,
        )["Chiến lược BB"]
        ev_t_bh = evaluate_run(
            run_strategy_on_period(sub_df, BB_DEFAULT, *TEST_PERIOD, cash=cash, commission=commission),
            cash=cash,
            commission=commission,
            rf_annual=rf_annual,
        )["Buy & Hold"]

        rows.append(
            {
                "Mã": tk,
                "Tham số chọn": f"{chosen_p['bb_window']}/{chosen_p['bb_std']:g}",
                "Valid22 BB Opt Return [%]": ev_v_opt["Total Return [%]"],
                "Valid22 BB(20/2) Return [%]": ev_v_def["Total Return [%]"],
                "Valid22 B&H Return [%]": ev_v_bh["Total Return [%]"],
                "Valid22 BB Opt MaxDD [%]": ev_v_opt["Max. Drawdown [%]"],
                "Valid22 B&H MaxDD [%]": ev_v_bh["Max. Drawdown [%]"],
                "Test23 BB Opt Return [%]": ev_t_opt["Total Return [%]"],
                "Test23 BB Opt Sharpe": ev_t_opt["Sharpe Ratio"],
                "Test23 BB Opt MaxDD [%]": ev_t_opt["Max. Drawdown [%]"],
                "Test23 BB Opt # Trades": ev_t_opt["# Trades"],
                "Test23 BB(20/2) Return [%]": ev_t_def["Total Return [%]"],
                "Test23 BB(20/2) Sharpe": ev_t_def["Sharpe Ratio"],
                "Test23 BB(20/2) MaxDD [%]": ev_t_def["Max. Drawdown [%]"],
                "Test23 B&H Return [%]": ev_t_bh["Total Return [%]"],
                "Test23 B&H Sharpe": ev_t_bh["Sharpe Ratio"],
                "Test23 B&H MaxDD [%]": ev_t_bh["Max. Drawdown [%]"],
                "Ghi chú": note,
            }
        )
    return pd.DataFrame(rows)


# ============================================================
# 6. XUẤT EXCEL RA BỘ NHỚ (CHO NÚT TẢI TRÊN STREAMLIT)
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
