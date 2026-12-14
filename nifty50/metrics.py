"""Risk numbers and a portfolio optimiser with an honest out-of-sample check. No Streamlit.
`risk_metrics` is the same maths as utils.data_loader.compute_risk_metrics (a test keeps them identical)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

RISK_FREE = 0.06
TRADING_DAYS = 252


def risk_metrics(close: pd.Series, risk_free=RISK_FREE) -> dict | None:
    r = close.pct_change().dropna()
    if len(r) < 50:
        return None
    ann_ret, ann_vol = r.mean() * TRADING_DAYS, r.std() * np.sqrt(TRADING_DAYS)
    down = r[r < 0]
    dv = down.std() * np.sqrt(TRADING_DAYS) if len(down) else np.nan
    cum = (1 + r).cumprod()
    dd = ((cum - cum.cummax()) / cum.cummax()).min()
    var95 = np.percentile(r, 5)
    return {"Ann_Return_%": round(ann_ret * 100, 2), "Ann_Volatility_%": round(ann_vol * 100, 2),
            "Sharpe_Ratio": round((ann_ret - risk_free) / ann_vol, 3) if ann_vol > 0 else np.nan,
            "Sortino_Ratio": round((ann_ret - risk_free) / dv, 3) if dv and dv > 0 else np.nan,
            "Max_Drawdown_%": round(dd * 100, 2), "VaR_95_%": round(var95 * 100, 3),
            "CVaR_95_%": round(r[r <= var95].mean() * 100, 3), "Calmar_Ratio": round(ann_ret / abs(dd), 3) if dd != 0 else np.nan}


def snapshot(df: pd.DataFrame) -> dict:
    """Where one stock stands today: price, returns over common windows, distance from the high."""
    c = df.set_index("Date")["Close"]
    last = c.iloc[-1]

    def ret(days):
        past = c[c.index <= c.index[-1] - pd.Timedelta(days=days)]
        return round((last / past.iloc[-1] - 1) * 100, 2) if len(past) else None

    year = c[c.index > c.index[-1] - pd.Timedelta(days=365)]
    return {"last_date": c.index[-1].strftime("%Y-%m-%d"), "last_close": round(float(last), 2),
            "return_1m_%": ret(30), "return_3m_%": ret(91), "return_6m_%": ret(182), "return_1y_%": ret(365),
            "high_52w": round(float(year.max()), 2), "low_52w": round(float(year.min()), 2),
            "below_52w_high_%": round((last / year.max() - 1) * 100, 2)}


def _stats(w, mu, cov, rf):
    ret, vol = float(w @ mu) * TRADING_DAYS, float(np.sqrt(w @ cov @ w) * np.sqrt(TRADING_DAYS))
    return ret, vol, (ret - rf) / vol if vol > 0 else 0.0


def optimise(returns: pd.DataFrame, objective="max_sharpe", max_weight=1.0, rf=RISK_FREE) -> dict:
    n = returns.shape[1]
    if max_weight * n < 1 - 1e-9:
        raise ValueError(f"max weight {max_weight} is too low for {n} stocks (need at least {1 / n:.3f})")
    mu, cov = returns.mean().to_numpy(), returns.cov().to_numpy()
    f = (lambda w: -_stats(w, mu, cov, rf)[2]) if objective == "max_sharpe" else (lambda w: _stats(w, mu, cov, rf)[1])
    res = minimize(f, np.full(n, 1 / n), method="SLSQP", bounds=[(0, max_weight)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"maxiter": 1000, "ftol": 1e-10})
    w = np.clip(res.x, 0, None)
    w = w / w.sum()
    ret, vol, sh = _stats(w, mu, cov, rf)
    return {"weights": dict(zip(returns.columns, w.round(4))), "ann_return_%": round(ret * 100, 2), "ann_vol_%": round(vol * 100, 2), "sharpe": round(sh, 3)}


def walk_forward(returns: pd.DataFrame, objective="max_sharpe", max_weight=1.0, train_frac=0.7, rf=RISK_FREE) -> dict:
    """Optimise on the first part of history, then score those weights on the part they never saw, against equal weights."""
    cut = int(len(returns) * train_frac)
    train, test = returns.iloc[:cut], returns.iloc[cut:]
    opt = optimise(train, objective, max_weight, rf)
    w = np.array([opt["weights"][c] for c in returns.columns])
    eq = np.full(len(w), 1 / len(w))

    def score(weights, part):
        d = part.to_numpy() @ weights
        ret, vol = d.mean() * TRADING_DAYS, d.std() * np.sqrt(TRADING_DAYS)
        return {"ann_return_%": round(ret * 100, 2), "ann_vol_%": round(vol * 100, 2), "sharpe": round((ret - rf) / vol, 3) if vol > 0 else None}

    return {"train_period": [str(train.index[0].date()), str(train.index[-1].date())], "test_period": [str(test.index[0].date()), str(test.index[-1].date())],
            "optimised_in_sample": score(w, train), "optimised_out_of_sample": score(w, test), "equal_weight_out_of_sample": score(eq, test)}
