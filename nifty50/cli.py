"""nifty50 command line: fetch fresh prices, rank risk, look at one stock, build a portfolio, open the dashboard."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import __version__
from .data import default_dir, fetch, load_folder, returns_matrix, suspect_jumps
from .metrics import RISK_FREE, optimise, risk_metrics, snapshot, walk_forward
from .universe import SECTOR_MAP

SORTS = {"sharpe": "Sharpe_Ratio", "sortino": "Sortino_Ratio", "return": "Ann_Return_%", "vol": "Ann_Volatility_%", "drawdown": "Max_Drawdown_%", "calmar": "Calmar_Ratio"}
STALE_DAYS = 7


def _emit(obj, as_json, table=None):
    print(json.dumps(obj, indent=2, default=str) if as_json else table)


def _stale_note(stocks, as_json):
    last = max(df["Date"].max() for df in stocks.values())
    age = (datetime.now() - last.to_pydatetime()).days
    if age > STALE_DAYS and not as_json:
        print(f"note: newest price is {last.date()} ({age} days old). Run `nifty50 fetch` for current data.", file=sys.stderr)
    jumps = suspect_jumps(stocks)
    if jumps and not as_json:
        names = ", ".join(f"{k} ({v[0]})" for k, v in list(jumps.items())[:6])
        print(f"warning: {len(jumps)} stock(s) have one-day moves over 35%, usually unadjusted splits/bonus issues: {names}"
              f"{' ...' if len(jumps) > 6 else ''}. Their drawdown and volatility are overstated; `nifty50 fetch` data is split-adjusted.", file=sys.stderr)
    return str(last.date()), age


def cmd_fetch(a):
    res = fetch(a.symbols or None, a.data, a.years, progress=not a.json)
    _emit(res, a.json, f"saved {len(res['saved'])} stocks to {res['folder']}" + (f"; no data for: {', '.join(res['failed'])}" if res["failed"] else ""))
    return 0 if res["saved"] else 1


def cmd_risk(a):
    stocks = load_folder(a.data or default_dir())
    last, age = _stale_note(stocks, a.json)
    rows = []
    for sym, df in stocks.items():
        c = df.set_index("Date")["Close"]
        if a.years:
            c = c[c.index > c.index[-1] - pd.Timedelta(days=int(365.25 * a.years))]
        m = risk_metrics(c)
        if m:
            rows.append({"Symbol": sym, "Sector": SECTOR_MAP.get(sym, "Other"), **m})
    if not rows:
        print("no stock has enough history (50+ daily returns)", file=sys.stderr)
        return 1
    t = pd.DataFrame(rows).sort_values(SORTS[a.sort], ascending=False).head(a.top)
    if a.sector:
        t = t[t["Sector"].str.lower() == a.sector.lower()]
    _emit({"data_last_date": last, "rows": t.to_dict("records")}, a.json, t.to_string(index=False))
    return 0


def cmd_stock(a):
    stocks = load_folder(a.data or default_dir())
    sym = a.symbol.upper()
    if sym not in stocks:
        close = [s for s in stocks if s.startswith(sym[:3])][:5]
        print(f"unknown symbol {sym}" + (f"; did you mean: {', '.join(close)}?" if close else ""), file=sys.stderr)
        return 2
    _stale_note(stocks, a.json)
    out = {"symbol": sym, "sector": SECTOR_MAP.get(sym, "Other"), **snapshot(stocks[sym]), "risk": risk_metrics(stocks[sym].set_index("Date")["Close"])}
    lines = [f"{sym} ({out['sector']})  last close {out['last_close']} on {out['last_date']}",
             f"  returns: 1m {out['return_1m_%']}%  3m {out['return_3m_%']}%  6m {out['return_6m_%']}%  1y {out['return_1y_%']}%",
             f"  52w range {out['low_52w']} to {out['high_52w']}  ({out['below_52w_high_%']}% from the high)"]
    if out["risk"]:
        lines.append("  risk: " + "  ".join(f"{k} {v}" for k, v in out["risk"].items()))
    lines.append("  This is a description of the past, not a forecast.")
    _emit(out, a.json, "\n".join(lines))
    return 0


def cmd_portfolio(a):
    stocks = load_folder(a.data or default_dir())
    try:
        rets = returns_matrix(stocks, [s.upper() for s in a.symbols])
        if len(a.symbols) < 2:
            raise ValueError("give at least two symbols")
        res = optimise(rets, a.objective, a.max_weight)
        wf = walk_forward(rets, a.objective, a.max_weight)
    except (KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    _stale_note(stocks, a.json)
    out = {"objective": a.objective, "history": [str(rets.index[0].date()), str(rets.index[-1].date())], **res, "walk_forward_check": wf}
    oos, eq = wf["optimised_out_of_sample"], wf["equal_weight_out_of_sample"]
    verdict = "beat" if (oos["sharpe"] or -9) > (eq["sharpe"] or -9) else "did NOT beat"
    lines = [f"{a.objective} weights over {out['history'][0]} to {out['history'][1]} (fitted on ALL of it, so flattering):"]
    lines += [f"  {s:12s} {w * 100:5.1f}%" for s, w in sorted(res["weights"].items(), key=lambda x: -x[1]) if w > 0.0005]
    lines += [f"  in-sample: return {res['ann_return_%']}%  vol {res['ann_vol_%']}%  Sharpe {res['sharpe']}", "",
              f"Honest check: fit on {wf['train_period'][0]}..{wf['train_period'][1]}, then score on the unseen {wf['test_period'][0]}..{wf['test_period'][1]}",
              f"  optimised weights, unseen period:  Sharpe {oos['sharpe']}  return {oos['ann_return_%']}%  vol {oos['ann_vol_%']}%",
              f"  equal weights, unseen period:      Sharpe {eq['sharpe']}  return {eq['ann_return_%']}%  vol {eq['ann_vol_%']}%",
              f"  -> the optimised mix {verdict} equal weights out of sample.", f"  (risk-free rate assumed {RISK_FREE:.0%}; not investment advice)"]
    _emit(out, a.json, "\n".join(lines))
    return 0


def cmd_dashboard(a):
    app = Path(__file__).resolve().parent.parent / "nifty_platform.py"
    if not app.exists():
        print("The dashboard lives in the repository checkout (nifty_platform.py), not in the pip package.\n"
              "  git clone https://github.com/yogo8347/NIFTY-50-Investment-Intelligence && cd NIFTY-50-Investment-Intelligence\n"
              "  pip install -r requirements.txt && streamlit run nifty_platform.py", file=sys.stderr)
        return 1
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(a.port)])


def build_parser():
    p = argparse.ArgumentParser(prog="nifty50", description="NIFTY 50 risk and portfolio tools for the terminal. Describes the past; makes no price predictions.")
    p.add_argument("--version", action="version", version=f"nifty50 {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, data=True):
        if data:
            sp.add_argument("--data", help="folder of price CSVs (default: $NIFTY50_DATA, ./data/nifty50, or ~/.nifty50/data)")
        sp.add_argument("--json", action="store_true", help="machine-readable output for scripts and other software")

    s = sub.add_parser("fetch", help="download current prices from Yahoo Finance (needs the [live] extra)")
    common(s)
    s.add_argument("--symbols", nargs="+", help="NSE symbols (default: the NIFTY 50 list)")
    s.add_argument("--years", type=int, default=5)
    s.set_defaults(fn=cmd_fetch)
    s = sub.add_parser("risk", help="rank stocks by Sharpe, drawdown, VaR and more")
    common(s)
    s.add_argument("--sort", choices=SORTS, default="sharpe")
    s.add_argument("--top", type=int, default=15)
    s.add_argument("--years", type=float, help="only use the most recent N years")
    s.add_argument("--sector")
    s.set_defaults(fn=cmd_risk)
    s = sub.add_parser("stock", help="price, returns, 52-week range and risk for one stock")
    common(s)
    s.add_argument("symbol")
    s.set_defaults(fn=cmd_stock)
    s = sub.add_parser("portfolio", help="optimise weights for 2+ stocks, with an out-of-sample reality check")
    common(s)
    s.add_argument("symbols", nargs="+")
    s.add_argument("--objective", choices=["max_sharpe", "min_vol"], default="max_sharpe")
    s.add_argument("--max-weight", type=float, default=0.4, help="cap per stock (default 0.4, because unconstrained optimisers pile into one or two names)")
    s.set_defaults(fn=cmd_portfolio)
    s = sub.add_parser("dashboard", help="open the Streamlit dashboard (from a repository checkout)")
    s.add_argument("--port", type=int, default=8501)
    s.set_defaults(fn=cmd_dashboard)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
