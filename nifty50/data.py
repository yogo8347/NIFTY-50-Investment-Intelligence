"""Load price files (the Kaggle NSE schema or anything with Date and Close columns) and fetch fresh prices. No Streamlit."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .universe import NIFTY50_TICKERS, RENAME_MAP

SKIP_FILES = {"stock_metadata.csv", "metadata.csv", "README.csv"}


def default_dir() -> Path:
    """$NIFTY50_DATA, else ./data/nifty50 if it exists, else ~/.nifty50/data."""
    if os.environ.get("NIFTY50_DATA"):
        return Path(os.environ["NIFTY50_DATA"])
    local = Path("data") / "nifty50"
    return local if local.is_dir() else Path.home() / ".nifty50" / "data"


def load_folder(folder) -> dict[str, pd.DataFrame]:
    """{symbol: frame sorted by Date with at least Date and Close}. Unreadable, empty or header-only files are skipped."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"data folder not found: {folder}  (run `nifty50 fetch`, or pass --data DIR)")
    out: dict[str, pd.DataFrame] = {}
    for f in sorted(folder.glob("*.csv")):
        if f.name in SKIP_FILES:
            continue
        try:
            df = pd.read_csv(f)
            df.columns = df.columns.str.strip()
            if "Date" not in df.columns or "Close" not in df.columns:
                continue
            if "Series" in df.columns:
                df = df[df["Series"] == "EQ"]
            df = df.assign(Date=pd.to_datetime(df["Date"], errors="coerce"), Close=pd.to_numeric(df["Close"], errors="coerce"))
            df = df.dropna(subset=["Date", "Close"])
            df = df[df["Close"] > 0]
            if df.empty:
                continue
            sym = str(df["Symbol"].iloc[0]).strip() if "Symbol" in df.columns else f.stem
            sym = RENAME_MAP.get(sym, sym)
            df = df.drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)
            out[sym] = pd.concat([out[sym], df]).drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True) if sym in out else df
        except Exception:
            continue
    if not out:
        raise ValueError(f"no usable price files in {folder} (need CSVs with Date and Close columns)")
    return out


def returns_matrix(stocks: dict[str, pd.DataFrame], symbols=None, min_rows=250) -> pd.DataFrame:
    """Daily returns, one column per symbol, on dates where ALL the chosen symbols traded."""
    symbols = list(symbols) if symbols else sorted(stocks)
    missing = [s for s in symbols if s not in stocks]
    if missing:
        raise KeyError(f"unknown symbol(s): {', '.join(missing)}")
    px = pd.concat({s: stocks[s].set_index("Date")["Close"] for s in symbols}, axis=1).dropna()
    if len(px) < min_rows:
        raise ValueError(f"only {len(px)} common trading days for {symbols}; need at least {min_rows}")
    return px.pct_change().dropna()


def fetch(symbols=None, out_dir=None, years=5, progress=True) -> dict:
    """Download daily prices from Yahoo Finance (needs `pip install nifty50-investment-intelligence[live]`).
    Writes one CSV per symbol in the same schema; Close is adjusted for splits and dividends."""
    try:
        import yfinance as yf
    except ImportError as exc:                                   # pragma: no cover
        raise RuntimeError("live data needs yfinance:  pip install 'nifty50-investment-intelligence[live]'") from exc
    syms = list(symbols) if symbols else NIFTY50_TICKERS
    out_dir = Path(out_dir) if out_dir else default_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = yf.download([f"{s}.NS" for s in syms], period=f"{int(years)}y", auto_adjust=False, group_by="ticker", progress=progress, threads=True)
    ok, failed = [], []
    for s in syms:
        try:
            d = raw[f"{s}.NS"].dropna(subset=["Close"]).reset_index()
            if d.empty:
                raise ValueError("no rows")
            frame = pd.DataFrame({"Date": pd.to_datetime(d["Date"]).dt.strftime("%Y-%m-%d"), "Symbol": s, "Series": "EQ",
                                  "Open": d["Open"], "High": d["High"], "Low": d["Low"], "Close": d["Adj Close"], "Volume": d["Volume"]})
            frame.to_csv(out_dir / f"{s}.csv", index=False)
            ok.append(s)
        except Exception:
            failed.append(s)
    return {"folder": str(out_dir), "saved": ok, "failed": failed}


def suspect_jumps(stocks: dict[str, pd.DataFrame], threshold=0.35) -> dict[str, list[str]]:
    """One-day moves beyond +/-35% are almost always an unadjusted split or bonus issue, not a real price move.
    Returns {symbol: [dates]}. Risk numbers for those symbols are distorted (drawdown and volatility overstated)."""
    out = {}
    for sym, df in stocks.items():
        r = df["Close"].pct_change()
        bad = df.loc[(r.abs() > threshold), "Date"]
        if len(bad):
            out[sym] = [str(d.date()) for d in bad]
    return out
