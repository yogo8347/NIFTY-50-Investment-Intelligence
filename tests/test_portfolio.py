import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.portfolio import backtest_portfolio, optimize_portfolio, run_monte_carlo  # noqa: E402


def make_returns(cols, n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0006, 0.012, (n, len(cols))), columns=cols)


def test_risk_free_rate_changes_sharpe():
    df = make_returns(list("ABCDE"))
    low = optimize_portfolio(df, "max_sharpe", risk_free=0.03)
    high = optimize_portfolio(df, "max_sharpe", risk_free=0.09)
    assert low["Sharpe"] > high["Sharpe"]


def test_monte_carlo_uses_selected_stocks():
    first = run_monte_carlo(make_returns(list("ABCDE")), 50)
    second = run_monte_carlo(make_returns(list("FGHIJ"), seed=1), 50)
    assert first[1] == list("ABCDE")
    assert second[1] == list("FGHIJ")  # used to return the cached first result


def test_monte_carlo_uses_risk_free_rate():
    df = make_returns(list("KLMNO"), seed=2)
    a = run_monte_carlo(df, 50, risk_free=0.03)[0]["Sharpe"].mean()
    b = run_monte_carlo(df, 50, risk_free=0.09)[0]["Sharpe"].mean()
    assert a > b


def test_backtest_sharpe_uses_risk_free_rate():
    df = make_returns(list("ABC"))
    w = np.array([1 / 3] * 3)
    s_low = backtest_portfolio(df, w, list("ABC"), risk_free=0.0)[4]
    s_high = backtest_portfolio(df, w, list("ABC"), risk_free=0.1)[4]
    assert s_low > s_high
