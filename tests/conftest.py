import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SYMBOLS = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ITC", "SBIN", "LT", "MARUTI"]


def _write_stock(path, sym, dates, rng):
    c = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, len(dates))))
    o = c * (1 + rng.normal(0, 0.004, len(dates)))
    pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"), "Symbol": sym, "Series": "EQ",
        "Prev Close": np.r_[c[0], c[:-1]], "Open": o, "High": np.maximum(o, c) * 1.01,
        "Low": np.minimum(o, c) * 0.99, "Last": c, "Close": c, "VWAP": c,
        "Volume": rng.integers(100_000, 10_000_000, len(dates)), "Turnover": 1e9,
        "Trades": rng.integers(1_000, 100_000, len(dates)),
    }).to_csv(path / f"{sym}.csv", index=False)


@pytest.fixture(scope="session")
def synth_data(tmp_path_factory):
    """Small synthetic dataset in the Kaggle NSE schema (8 stocks, 3 index files, ~6 years)."""
    root = tmp_path_factory.mktemp("nifty")
    stocks, index = root / "nifty50", root / "index"
    stocks.mkdir(); index.mkdir()
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2015-01-01", "2021-04-30")
    for sym in SYMBOLS:
        _write_stock(stocks, sym, dates, rng)
    for name in ["NIFTY 50", "INDIA VIX", "NIFTY BANK"]:
        c = 1000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(dates))))
        pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Open": c, "High": c * 1.01,
                      "Low": c * 0.99, "Close": c}).to_csv(index / f"{name}.csv", index=False)
    return {"stocks": stocks, "index": index}
