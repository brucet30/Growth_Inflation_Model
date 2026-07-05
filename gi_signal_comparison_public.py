"""
gi_signal_comparison.py
=======================
Compares three inflation signal variants used to classify
Growth/Inflation regimes for the sector-timing backtest:

  1. Price Ratio  – market-price-based (article's original method)
  2. CPI          – CPI YoY vs. its own rolling 12-month median
                    (1-month reporting lag applied to avoid lookahead)
  3. TIPS         – 5-Year TIPS breakeven level vs. its own 200-day median
                    (market-implied forward inflation, daily)

Growth signal is the same in all three: SPY vs. 200-day SMA.

Outputs (written to OUT_DIR):
  table_signal_comparison.csv      – CAGR/Sharpe/MaxDD/Calmar for all 3 + SPY
  table_regime_counts.csv          – regime distribution for all 3 signals
  fig_equity_curves.png            – equity curves (all 3 + SPY)
  fig_inflation_signals.png        – time series of the 3 inflation signals
  fig_regime_timeline_*.png        – regime timelines for each signal

Configuration
-------------
All knobs are module-level constants below.
"""

import io
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR = r"C:\yourPathHere\gi_model_data"
OUT_DIR  = os.path.join(DATA_DIR, "signal_comparison")

DATA_SOURCE              = "auto"   # "auto" | "yfinance" | "norgate"
FORCE_REFRESH_YFINANCE   = False
FORCE_REFRESH_FRED       = False

# Growth signal
SMA_WINDOW   = 200

# Price-ratio inflation signal
POSITIVE_BETA_WEIGHTS = {"XLE": 0.5, "XLI": 1/6, "XLF": 1/6, "XLB": 1/6}
NEGATIVE_BETA_WEIGHTS = {"XLP": 1/3, "XLV": 1/3, "XLU": 1/3}
RATIO_MEDIAN_WINDOW   = 200          # trading days

# CPI inflation signal
CPI_MEDIAN_MONTHS   = 12            # rolling median window (months)
CPI_REPORTING_LAG   = 1             # months to lag (CPI for month M released mid M+1)

# TIPS inflation signal
TIPS_MEDIAN_WINDOW  = 200           # trading days

# Sector map (regime → ETF)  — article's original single-ETF assignments
SECTOR_MAP = {
    "Goldilocks": "XLK",
    "Reflation":  "XLE",
    "Stagflation":"XLV",
    "Deflation":  "XLP",
}

REGIME_ORDER = ["Goldilocks", "Reflation", "Stagflation", "Deflation"]
REGIME_COLORS = {
    "Goldilocks": "#2ca02c",
    "Reflation":  "#ff7f0e",
    "Stagflation":"#d62728",
    "Deflation":  "#1f77b4",
}

CORE_TICKERS = ["SPY","XLK","XLE","XLF","XLI","XLB","XLP","XLV","XLU","XLY","VNQ"]

# FRED series IDs
FRED_SERIES = {
    "CPIAUCSL": "CPI All Urban Consumers (SA)",
    "T5YIE":    "5-Year Breakeven Inflation Rate",
}

# ── Price data loading ────────────────────────────────────────────────────────

def load_prices(data_dir, start=None, end=None):
    """Load from Norgate-exported combined_total_return_close.csv."""
    csv_path = os.path.join(data_dir, "combined_total_return_close.csv")
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    available = [t for t in CORE_TICKERS if t in df.columns]
    df = df[available]
    if start:
        df = df[df.index >= pd.Timestamp(start)]
    if end:
        df = df[df.index <= pd.Timestamp(end)]
    df = df.dropna(how="all")
    return df


def download_yfinance_prices(tickers=None, start="1990-01-01", end=None, cache_path=None):
    import yfinance as yf
    if tickers is None:
        tickers = CORE_TICKERS
    if end is None:
        end = pd.Timestamp.today().strftime("%Y-%m-%d")
    if cache_path and os.path.exists(cache_path):
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        latest = df.index.max()
        today  = pd.Timestamp.today().normalize()
        if latest >= today - pd.Timedelta(days=5):
            return df
        # Refresh only missing tail
        new = yf.download(tickers, start=(latest + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                          end=end, auto_adjust=True, progress=False)["Close"]
        if isinstance(new, pd.Series):
            new = new.to_frame(tickers[0])
        new.columns = [str(c) for c in new.columns]
        df = pd.concat([df, new]).sort_index()
        df = df[~df.index.duplicated(keep="last")]
        df.to_csv(cache_path)
        return df
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(tickers[0])
    raw.columns = [str(c) for c in raw.columns]
    if cache_path:
        raw.to_csv(cache_path)
    return raw


def load_prices_yfinance(data_dir, start=None, end=None, force_refresh=False):
    cache = os.path.join(data_dir, "yfinance_prices_cache.csv")
    if force_refresh and os.path.exists(cache):
        os.remove(cache)
    df = download_yfinance_prices(
        tickers=CORE_TICKERS, start="1990-01-01",
        end=(end or pd.Timestamp.today().strftime("%Y-%m-%d")),
        cache_path=cache,
    )
    df = df.sort_index()
    if start:
        df = df[df.index >= pd.Timestamp(start)]
    if end:
        df = df[df.index <= pd.Timestamp(end)]
    available = [t for t in CORE_TICKERS if t in df.columns]
    df = df[available].dropna(how="all")
    return df


def load_prices_with_fallback(data_dir, start=None, end=None, force_refresh_yfinance=False):
    try:
        df = load_prices_yfinance(data_dir, start=start, end=end,
                                   force_refresh=force_refresh_yfinance)
        if not df.empty:
            print("  [data source: yfinance]")
            return df
    except Exception as e:
        print(f"  yfinance failed ({e}), falling back to Norgate CSV")
    df = load_prices(data_dir, start=start, end=end)
    print("  [data source: Norgate CSV]")
    return df


# ── FRED data loading ─────────────────────────────────────────────────────────

def _parse_fred_csv(raw_bytes_or_path, from_file=False):
    if from_file:
        df = pd.read_csv(raw_bytes_or_path)
    else:
        df = pd.read_csv(io.BytesIO(raw_bytes_or_path))
    date_col = next((c for c in df.columns if "date" in c.lower()), None)
    if date_col is None:
        raise ValueError(f"No date column in FRED CSV; columns: {list(df.columns)}")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)
    df.index.name = "date"
    return df


def download_fred_series(series_id, data_dir, force_refresh=False):
    cache_path = os.path.join(data_dir, f"fred_{series_id}.csv")
    if not force_refresh and os.path.exists(cache_path):
        df = _parse_fred_csv(cache_path, from_file=True)
        return df[series_id]
    url = (f"https://fred.stlouisfed.org/graph/fredgraph.csv"
           f"?id={series_id}&vintage_date=9999-01-01")
    try:
        import urllib.request
        with urllib.request.urlopen(url, timeout=15) as r:
            raw = r.read()
        df = _parse_fred_csv(raw)
        df.columns = [series_id]
        df.to_csv(cache_path)
        return df[series_id]
    except Exception as e:
        if os.path.exists(cache_path):
            print(f"  FRED download failed ({e}); using cached {series_id}")
            df = _parse_fred_csv(cache_path, from_file=True)
            return df[series_id]
        raise RuntimeError(f"Cannot load FRED {series_id}: {e}")


def load_fred_data(data_dir, force_refresh=False):
    """Returns (cpi_monthly_series, tips5y_daily_series)."""
    cpi  = download_fred_series("CPIAUCSL", data_dir, force_refresh)
    tips = download_fred_series("T5YIE",    data_dir, force_refresh)
    return cpi, tips


# ── Price-ratio inflation signal (article method) ────────────────────────────

def weighted_portfolio_index(prices, weights):
    tickers = [t for t in weights if t in prices.columns]
    w = np.array([weights[t] for t in tickers], dtype=float)
    w /= w.sum()
    rets = prices[tickers].pct_change(fill_method=None)
    port_ret = (rets * w).sum(axis=1)
    port_ret = port_ret[rets[tickers].notna().all(axis=1)]  # drop rows with any NaN
    idx = (1 + port_ret).cumprod()
    idx = idx / idx.iloc[0]
    return idx


def build_price_ratio_signal(prices, median_window=RATIO_MEDIAN_WINDOW):
    pos_idx = weighted_portfolio_index(prices, POSITIVE_BETA_WEIGHTS)
    neg_idx = weighted_portfolio_index(prices, NEGATIVE_BETA_WEIGHTS)
    df = pd.DataFrame({"pos": pos_idx, "neg": neg_idx}).dropna()
    df["ratio"]        = df["pos"] / df["neg"]
    df["ratio_median"] = df["ratio"].rolling(median_window).median()
    df["inflation_up"] = df["ratio"] > df["ratio_median"]
    return df


# ── CPI inflation signal ──────────────────────────────────────────────────────

def build_cpi_signal(cpi_raw, daily_index,
                     median_months=CPI_MEDIAN_MONTHS,
                     reporting_lag=CPI_REPORTING_LAG,
                     future_months=0):
    """
    inflation_up when CPI YoY is above its own rolling median.

    reporting_lag: months of publication lag (default 1 — CPI for month M
                   released mid-M+1). Set to 0 to use current month.
    future_months: months of oracle look-ahead (default 0 = no peek).
                   Positive values shift the signal forward in time so the
                   strategy sees future CPI — strictly hypothetical.
    """
    cpi = cpi_raw.dropna().sort_index()
    cpi_yoy = cpi.pct_change(12) * 100                    # YoY %
    shift_amount = reporting_lag - future_months           # negative = look-ahead
    cpi_shifted = cpi_yoy.shift(shift_amount)
    cpi_median = cpi_shifted.rolling(median_months).median()
    inflation_up_monthly = (cpi_shifted > cpi_median)
    # Forward-fill monthly signal to daily index
    inflation_up_daily = (
        inflation_up_monthly
        .reindex(inflation_up_monthly.index.union(daily_index))
        .ffill()
        .reindex(daily_index)
    )
    label = f"cpi_f{future_months}m" if future_months > 0 else "cpi"
    return inflation_up_daily.rename(f"inflation_up_{label}")


# ── TIPS inflation signal ─────────────────────────────────────────────────────

def build_tips_signal(tips_raw, daily_index,
                      median_window=TIPS_MEDIAN_WINDOW,
                      future_months=0):
    """
    inflation_up when 5Y TIPS breakeven is above its 200-day rolling median.

    future_months: months of oracle look-ahead (default 0 = no peek).
                   ~21 trading days per month.
    """
    tips = tips_raw.dropna().sort_index()
    tips.index = pd.to_datetime(tips.index)
    if future_months > 0:
        # Shift the series backward so the signal at t sees TIPS at t+future_months
        td_ahead = int(round(future_months * 21))
        tips = tips.shift(-td_ahead)
    tips_median = tips.rolling(median_window).median()
    inflation_up = (tips > tips_median)
    # Reindex to daily price index with ffill
    inflation_up_daily = (
        inflation_up
        .reindex(inflation_up.index.union(daily_index))
        .ffill()
        .reindex(daily_index)
    )
    label = f"tips_f{future_months}m" if future_months > 0 else "tips"
    return inflation_up_daily.rename(f"inflation_up_{label}")


# ── Growth signal (common) ────────────────────────────────────────────────────

def build_growth_signal(prices, benchmark="SPY", sma_window=SMA_WINDOW):
    bm = prices[benchmark]
    sma = bm.rolling(sma_window).mean()
    return (bm > sma).rename("growth_up")


# ── Regime classification ─────────────────────────────────────────────────────

def classify_regimes(growth_up, inflation_up):
    """
    Returns a regime Series given boolean growth_up and inflation_up Series.
    """
    df = pd.DataFrame({"g": growth_up, "i": inflation_up}).dropna()
    def _regime(row):
        if row["g"] and not row["i"]:
            return "Goldilocks"
        if row["g"] and row["i"]:
            return "Reflation"
        if not row["g"] and row["i"]:
            return "Stagflation"
        return "Deflation"
    return df.apply(_regime, axis=1)


# ── Backtest ──────────────────────────────────────────────────────────────────

def daily_returns(prices):
    return prices.pct_change(fill_method=None).dropna(how="all")


def run_sector_timing_backtest(prices, regimes, sector_map, label="Strategy"):
    """
    Holds the sector_map[regime] ETF each day (lagged 1 day).
    Returns a DataFrame with strategy and SPY daily returns + equity curves.
    """
    rets = daily_returns(prices)
    # Lag regimes by 1 day to avoid lookahead
    lagged = regimes.shift(1).dropna()
    common = rets.index.intersection(lagged.index)
    rets = rets.loc[common]
    lagged = lagged.loc[common]

    strat_rets = pd.Series(index=common, dtype=float)
    for date, regime in lagged.items():
        ticker = sector_map.get(regime)
        if ticker and ticker in rets.columns:
            strat_rets[date] = rets.loc[date, ticker]
        else:
            strat_rets[date] = 0.0

    spy_rets = rets["SPY"]
    df = pd.DataFrame({
        label:  strat_rets,
        "SPY":  spy_rets,
    }).dropna()
    df[f"{label}_equity"]  = (1 + df[label]).cumprod()
    df["SPY_equity"]        = (1 + df["SPY"]).cumprod()
    return df


# ── Performance stats ─────────────────────────────────────────────────────────

def performance_stats(returns, label=""):
    r = returns.dropna()
    n  = len(r)
    ann = 252
    cagr      = (1 + r).prod() ** (ann / n) - 1
    vol       = r.std() * np.sqrt(ann)
    sharpe    = cagr / vol if vol > 0 else np.nan
    cum       = (1 + r).cumprod()
    drawdown  = (cum / cum.cummax()) - 1
    max_dd    = drawdown.min()
    calmar    = cagr / abs(max_dd) if max_dd != 0 else np.nan
    return pd.Series({
        "label":        label,
        "start":        r.index.min().date(),
        "end":          r.index.max().date(),
        "n_days":       n,
        "cagr":         cagr,
        "ann_vol":      vol,
        "sharpe":       sharpe,
        "max_drawdown": max_dd,
        "calmar":       calmar,
    })


def format_performance_table(df):
    out = df.copy()
    for col in ["cagr", "ann_vol", "max_drawdown"]:
        if col in out.columns:
            out[col] = (out[col] * 100).round(1).astype(str) + "%"
    for col in ["sharpe", "calmar"]:
        if col in out.columns:
            out[col] = out[col].round(2)
    return out


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_combined_comparison(bt_ratio, bt_cpi, bt_tips,
                              regimes_ratio, regimes_cpi, regimes_tips,
                              outpath):
    """Single combined figure with shared x-axis:
      Row 0 (tall): equity curves — Price Ratio / CPI / TIPS / SPY (log)
      Row 1: regime timeline — Price Ratio signal
      Row 2: regime timeline — CPI signal
      Row 3: regime timeline — TIPS signal
    Dotted vertical lines mark key macro stress dates.
    """
    import matplotlib.gridspec as gridspec
    import matplotlib.lines as mlines

    STRESS_DATES = ["2008-09-15", "2020-03-23", "2022-01-03"]
    STRATEGY_COLORS = {
        "Price Ratio signal": "#2ca02c",
        "CPI signal":         "#ff7f0e",
        "TIPS signal":        "#d62728",
    }

    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(
        4, 1, height_ratios=[5, 1, 1, 1], hspace=0.06,
        left=0.08, right=0.97, top=0.93, bottom=0.07,
    )
    ax_eq = fig.add_subplot(gs[0])
    ax_r  = fig.add_subplot(gs[1], sharex=ax_eq)
    ax_c  = fig.add_subplot(gs[2], sharex=ax_eq)
    ax_t  = fig.add_subplot(gs[3], sharex=ax_eq)

    # equity curves
    for label, bt, color in [
        ("Price Ratio signal", bt_ratio, STRATEGY_COLORS["Price Ratio signal"]),
        ("CPI signal",         bt_cpi,   STRATEGY_COLORS["CPI signal"]),
        ("TIPS signal",        bt_tips,  STRATEGY_COLORS["TIPS signal"]),
    ]:
        eq_col = f"{label}_equity"
        ax_eq.plot(bt.index, bt[eq_col], label=label, color=color, lw=1.6)
    ax_eq.plot(bt_ratio.index, bt_ratio["SPY_equity"],
               label="SPY (buy & hold)", color="black", lw=1.0, ls="--", alpha=0.6)
    ax_eq.set_yscale("log")
    ax_eq.set_ylabel("Growth of $1 (log)", fontsize=9)
    ax_eq.legend(loc="upper left", fontsize=8, framealpha=0.7)
    ax_eq.grid(True, alpha=0.25)
    ax_eq.set_title(
        "Sector Timing Strategy: Price Ratio vs CPI vs TIPS Inflation Signal"
        " — Equity Curves and Regime Timelines (2003-2026)",
        fontsize=10,
    )
    ax_eq.tick_params(labelbottom=False)

    # regime timelines
    for ax, regimes, label in [
        (ax_r, regimes_ratio, "Price Ratio"),
        (ax_c, regimes_cpi,   "CPI"),
        (ax_t, regimes_tips,  "TIPS"),
    ]:
        for i, regime in enumerate(REGIME_ORDER):
            mask = (regimes == regime)
            ax.fill_between(
                regimes.index, i, i + 1, where=mask,
                color=REGIME_COLORS[regime], alpha=0.85, step="post",
            )
        ax.set_ylim(0, 4)
        ax.set_yticks([0.5, 1.5, 2.5, 3.5])
        ax.set_yticklabels(REGIME_ORDER, fontsize=7)
        ax.set_ylabel(label, fontsize=8, rotation=0, ha="right", va="center",
                      labelpad=65)
        ax.grid(axis="x", alpha=0.2)
        if ax is not ax_t:
            ax.tick_params(labelbottom=False)

    # stress-date vertical lines
    for ax in [ax_eq, ax_r, ax_c, ax_t]:
        for d in STRESS_DATES:
            ax.axvline(pd.Timestamp(d), color="#555555", lw=0.8, ls=":", alpha=0.7)

    # regime colour legend
    patches = [mlines.Line2D([], [], color=REGIME_COLORS[r], linewidth=8,
                              label=r) for r in REGIME_ORDER]
    fig.legend(handles=patches, loc="lower center", ncol=4,
               fontsize=8, framealpha=0.7, bbox_to_anchor=(0.5, 0.005))

    _save(fig, outpath)

def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {os.path.basename(path)}")
    # Leave figure open — Spyder/IPython inline backend displays all
    # unclosed figures automatically at end of script execution.
    # To free memory when running from command line, call plt.close("all")
    # after main() returns.


def plot_equity_curves(bt_dict, outpath):
    """
    bt_dict: {label: backtest_df}  (each df has '{label}_equity' + 'SPY_equity')
    """
    colors = ["#2ca02c", "#ff7f0e", "#d62728", "#888888"]
    fig, ax = plt.subplots(figsize=(13, 6))
    spy_plotted = False
    for (label, df), color in zip(bt_dict.items(), colors):
        ax.plot(df.index, df[f"{label}_equity"], label=label, color=color, lw=1.5)
        if not spy_plotted:
            ax.plot(df.index, df["SPY_equity"], label="SPY (buy & hold)",
                    color="black", lw=1.0, ls="--", alpha=0.7)
            spy_plotted = True
    ax.set_title("Sector Timing Strategy — Three Inflation Signal Variants vs SPY")
    ax.set_ylabel("Growth of $1")
    ax.set_xlabel("")
    ax.legend(fontsize=9)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, outpath)


def plot_inflation_signals(ratio_df, cpi_inf, tips_inf, outpath):
    """
    Three-panel plot showing the inflation_up boolean for each signal over time.
    """
    signals = [
        ("Price Ratio signal", ratio_df["inflation_up"]),
        ("CPI signal",         cpi_inf),
        ("TIPS signal",        tips_inf),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True)
    for ax, (title, s) in zip(axes, signals):
        s_common = s.dropna()
        ax.fill_between(s_common.index, 0, s_common.astype(float),
                        step="post", color="#ff7f0e", alpha=0.5, label="Inflation UP")
        ax.fill_between(s_common.index, s_common.astype(float), 1,
                        step="post", color="#1f77b4", alpha=0.5, label="Inflation DOWN")
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["DOWN", "UP"], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Inflation Signal Comparison", fontsize=12, y=1.01)
    fig.tight_layout()
    _save(fig, outpath)


def plot_regime_timeline(regimes, title, outpath):
    fig, ax = plt.subplots(figsize=(14, 2.5))
    for i, regime in enumerate(REGIME_ORDER):
        mask = (regimes == regime)
        ax.fill_between(regimes.index, i, i+1, where=mask,
                        color=REGIME_COLORS[regime], alpha=0.8, label=regime, step="post")
    ax.set_yticks([r + 0.5 for r in range(len(REGIME_ORDER))])
    ax.set_yticklabels(REGIME_ORDER, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right", fontsize=7, ncol=4)
    fig.tight_layout()
    _save(fig, outpath)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── 1. Load prices ────────────────────────────────────────────────────────
    print("Loading prices...")
    prices = load_prices_with_fallback(DATA_DIR, force_refresh_yfinance=FORCE_REFRESH_YFINANCE)
    print(f"  {len(prices)} rows, {prices.index.min().date()} to {prices.index.max().date()}")

    # ── 2. Load FRED data ─────────────────────────────────────────────────────
    print("Loading FRED data (CPI + TIPS)...")
    cpi_raw, tips_raw = load_fred_data(DATA_DIR, force_refresh=FORCE_REFRESH_FRED)
    print(f"  CPI:  {cpi_raw.dropna().index.min().date()} to {cpi_raw.dropna().index.max().date()}")
    print(f"  TIPS: {tips_raw.dropna().index.min().date()} to {tips_raw.dropna().index.max().date()}")

    daily_idx = prices.index

    # ── 3. Build the three inflation signals ──────────────────────────────────
    print("Building inflation signals...")
    ratio_df   = build_price_ratio_signal(prices)
    cpi_inf    = build_cpi_signal(cpi_raw,  daily_idx)
    tips_inf   = build_tips_signal(tips_raw, daily_idx)

    # Growth signal (common to all three)
    growth_up = build_growth_signal(prices)

    # ── 4. Find common sample window (all three signals valid + growth signal)
    #       TIPS data starts ~Jan 2003, so that's the binding constraint.
    all_valid = (
        ratio_df["inflation_up"].dropna().index
        .intersection(cpi_inf.dropna().index)
        .intersection(tips_inf.dropna().index)
        .intersection(growth_up.dropna().index)
    )
    sample_start = all_valid.min()
    sample_end   = all_valid.max()
    print(f"\nCommon sample (all 3 signals valid): {sample_start.date()} to {sample_end.date()}")

    # Restrict prices to common sample for fair comparison
    prices_common = prices.loc[sample_start:sample_end]

    # ── 5. Classify regimes for each signal ──────────────────────────────────
    g = growth_up.loc[sample_start:sample_end]

    regimes_ratio = classify_regimes(g, ratio_df["inflation_up"].loc[sample_start:sample_end])
    regimes_cpi   = classify_regimes(g, cpi_inf.loc[sample_start:sample_end])
    regimes_tips  = classify_regimes(g, tips_inf.loc[sample_start:sample_end])

    # ── 6. Regime distribution ────────────────────────────────────────────────
    print("\n=== Regime distribution (common sample) ===")
    cnt = pd.DataFrame({
        "Price Ratio": regimes_ratio.value_counts(),
        "CPI":         regimes_cpi.value_counts(),
        "TIPS":        regimes_tips.value_counts(),
    }).reindex(REGIME_ORDER).fillna(0).astype(int)
    pct = (cnt / cnt.sum() * 100).round(1)
    combo = pd.concat(
        [cnt.rename(columns=lambda c: f"{c} (N)"),
         pct.rename(columns=lambda c: f"{c} (%)")],
        axis=1,
    )
    print(combo)
    combo.to_csv(os.path.join(OUT_DIR, "table_regime_counts.csv"))

    # ── 7. Run backtests ──────────────────────────────────────────────────────
    print("\nRunning backtests...")
    bt_ratio = run_sector_timing_backtest(prices_common, regimes_ratio, SECTOR_MAP,
                                          label="Price Ratio signal")
    bt_cpi   = run_sector_timing_backtest(prices_common, regimes_cpi,   SECTOR_MAP,
                                          label="CPI signal")
    bt_tips  = run_sector_timing_backtest(prices_common, regimes_tips,  SECTOR_MAP,
                                          label="TIPS signal")

    # ── 8. Performance comparison ──────────────────────────────────────────────
    perf_rows = []
    for label, bt in [("Price Ratio signal", bt_ratio),
                       ("CPI signal",         bt_cpi),
                       ("TIPS signal",        bt_tips)]:
        strat_col = label.split(" signal")[0].strip().replace(" signal", "")
        # Find the strategy column (not SPY, not equity)
        s_col = [c for c in bt.columns if "_equity" not in c and c != "SPY"][0]
        perf_rows.append(performance_stats(bt[s_col], label=label))
    perf_rows.append(performance_stats(bt_ratio["SPY"], label="SPY (buy & hold)"))

    perf = pd.DataFrame(perf_rows).set_index("label")
    perf.to_csv(os.path.join(OUT_DIR, "table_signal_comparison.csv"))

    print("\n=== Strategy performance comparison (common sample) ===")
    display = format_performance_table(perf[["start","end","n_days","cagr","ann_vol",
                                              "sharpe","max_drawdown","calmar"]])
    with pd.option_context("display.max_colwidth", 30):
        print(display.T.to_string())

    # ── 9. Signal agreement ───────────────────────────────────────────────────
    print("\n=== Signal agreement (daily, common sample) ===")
    s_ratio = ratio_df["inflation_up"].loc[sample_start:sample_end]
    s_cpi   = cpi_inf.loc[sample_start:sample_end]
    s_tips  = tips_inf.loc[sample_start:sample_end]

    df_agree = pd.DataFrame({"ratio": s_ratio, "cpi": s_cpi, "tips": s_tips}).dropna()
    print(f"  Ratio vs CPI:   {(df_agree['ratio'] == df_agree['cpi']).mean()*100:.1f}%")
    print(f"  Ratio vs TIPS:  {(df_agree['ratio'] == df_agree['tips']).mean()*100:.1f}%")
    print(f"  CPI   vs TIPS:  {(df_agree['cpi']   == df_agree['tips']).mean()*100:.1f}%")
    print(f"  All three agree:{((df_agree['ratio']==df_agree['cpi']) & (df_agree['ratio']==df_agree['tips'])).mean()*100:.1f}%")

    # ── 10. Oracle grid: CPI and TIPS with future look-ahead ─────────────────
    FUTURE_MONTHS = [1, 2, 3, 6]
    print("\nRunning oracle grid (CPI and TIPS peeking into future)...")

    oracle_rows = []
    # Re-add the no-peek baselines first
    for label, bt in [("Price Ratio signal", bt_ratio),
                      ("CPI  +0m (baseline)",  bt_cpi),
                      ("TIPS +0m (baseline)",  bt_tips)]:
        s_col = [c for c in bt.columns if "_equity" not in c and c != "SPY"][0]
        row = performance_stats(bt[s_col], label=label).to_dict()
        oracle_rows.append(row)

    for fm in FUTURE_MONTHS:
        # CPI oracle
        cpi_oracle   = build_cpi_signal(cpi_raw,  daily_idx, future_months=fm)
        reg_cpi_ora  = classify_regimes(g, cpi_oracle.loc[sample_start:sample_end])
        bt_cpi_ora   = run_sector_timing_backtest(
            prices_common, reg_cpi_ora, SECTOR_MAP,
            label=f"CPI +{fm}m oracle")
        s_col = [c for c in bt_cpi_ora.columns if "_equity" not in c and c != "SPY"][0]
        oracle_rows.append(performance_stats(bt_cpi_ora[s_col],
                                             label=f"CPI  +{fm}m oracle").to_dict())

        # TIPS oracle
        tips_oracle  = build_tips_signal(tips_raw, daily_idx, future_months=fm)
        reg_tips_ora = classify_regimes(g, tips_oracle.loc[sample_start:sample_end])
        bt_tips_ora  = run_sector_timing_backtest(
            prices_common, reg_tips_ora, SECTOR_MAP,
            label=f"TIPS +{fm}m oracle")
        s_col = [c for c in bt_tips_ora.columns if "_equity" not in c and c != "SPY"][0]
        oracle_rows.append(performance_stats(bt_tips_ora[s_col],
                                             label=f"TIPS +{fm}m oracle").to_dict())

    oracle_rows.append(performance_stats(bt_ratio["SPY"], label="SPY (buy & hold)").to_dict())
    oracle_df = pd.DataFrame(oracle_rows).set_index("label")
    oracle_df.to_csv(os.path.join(OUT_DIR, "table_oracle_grid.csv"))

    print("\n=== Oracle grid: performance vs. peek horizon ===")
    print(f"(sample: {sample_start.date()} – {sample_end.date()})")
    oracle_disp = format_performance_table(
        oracle_df[["cagr","ann_vol","sharpe","max_drawdown","calmar"]]
    )
    print(oracle_disp.to_string())

    # ── 11. Plots ─────────────────────────────────────────────────────────────
    print("\nBuilding plots...")
    bt_dict = {
        "Price Ratio signal": bt_ratio,
        "CPI signal":         bt_cpi,
        "TIPS signal":        bt_tips,
    }
    plot_equity_curves(bt_dict, os.path.join(OUT_DIR, "fig_equity_curves.png"))

    plot_inflation_signals(
        ratio_df.loc[sample_start:sample_end],
        s_cpi, s_tips,
        os.path.join(OUT_DIR, "fig_inflation_signals.png"),
    )

    plot_regime_timeline(regimes_ratio, "Regime Timeline — Price Ratio signal",
                         os.path.join(OUT_DIR, "fig_regime_timeline_ratio.png"))
    plot_regime_timeline(regimes_cpi,   "Regime Timeline — CPI signal",
                         os.path.join(OUT_DIR, "fig_regime_timeline_cpi.png"))
    plot_regime_timeline(regimes_tips,  "Regime Timeline — TIPS signal",
                         os.path.join(OUT_DIR, "fig_regime_timeline_tips.png"))
    plot_combined_comparison(
        bt_ratio, bt_cpi, bt_tips,
        regimes_ratio, regimes_cpi, regimes_tips,
        os.path.join(OUT_DIR, "fig_combined_comparison.png"),
    )
    plot_combined_comparison(
        bt_ratio, bt_cpi, bt_tips,
        regimes_ratio, regimes_cpi, regimes_tips,
        os.path.join(OUT_DIR, "fig_combined_comparison.png"),
    )

    print(f"\nAll outputs written to: {os.path.abspath(OUT_DIR)}")
    return {
        "prices": prices_common,
        "regimes_ratio": regimes_ratio,
        "regimes_cpi":   regimes_cpi,
        "regimes_tips":  regimes_tips,
        "bt_ratio": bt_ratio,
        "bt_cpi":   bt_cpi,
        "bt_tips":  bt_tips,
        "perf":     perf,
    }


if __name__ == "__main__":
    results = main()