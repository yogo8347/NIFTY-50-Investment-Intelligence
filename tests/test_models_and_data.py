import numpy as np

from utils.data_loader import FEATURE_COLS, compute_risk_metrics, engineer_features, load_stock_folder, parse_dates
from utils.models import compute_metrics, train_models


def test_loader_reads_all_stocks_and_sorts_dates(synth_data):
    combined, stocks = load_stock_folder(str(synth_data["stocks"]))
    assert len(stocks) == 8 and combined["Symbol"].nunique() == 8
    for df in stocks.values():
        assert df["Date"].is_monotonic_increasing


def test_features_do_not_peek_at_the_future(synth_data):
    """Features at row t may only use data up to t: truncating the history after t must not change row t."""
    _, stocks = load_stock_folder(str(synth_data["stocks"]))
    df = stocks["TCS"]
    full = engineer_features(df)
    cut = engineer_features(df.iloc[:1000])
    row = cut.iloc[-2]                                    # last row of `cut` has its target cut off; use the one before
    match = full[full["Date"] == row["Date"]].iloc[0]
    assert np.allclose(row[FEATURE_COLS].astype(float), match[FEATURE_COLS].astype(float))
    assert np.isclose(match["Target_Close"], df.loc[df["Date"] > row["Date"], "Close"].iloc[0])


def test_train_models_runs_and_splits_chronologically(synth_data):
    _, stocks = load_stock_folder(str(synth_data["stocks"]))
    out = train_models("TCS", stocks["TCS"])
    assert out["train_dates"][1] < out["test_dates"][0]              # no overlap, test is later
    for key in ("lr_metrics", "xgb_metrics"):
        assert np.isfinite(list(out[key].values())).all()
    assert len(out["feature_importance"]) == len(FEATURE_COLS)


def test_metrics_perfect_forecast():
    m = compute_metrics([2, 3, 4], [2, 3, 4], [1, 2, 3])
    assert m["MAE"] == 0 and m["R2"] == 1 and m["Directional_Accuracy_%"] == 100


def test_iso_dates_are_not_day_first_swapped():
    import pandas as pd
    out = parse_dates(pd.Series(["1990-07-13", "1990-07-03"]))
    assert out.tolist() == [pd.Timestamp("1990-07-13"), pd.Timestamp("1990-07-03")]


def test_risk_metrics_need_enough_history_and_are_ordered(synth_data):
    import pandas as pd
    assert compute_risk_metrics(pd.Series(np.linspace(100, 110, 20))) is None
    _, stocks = load_stock_folder(str(synth_data["stocks"]))
    r = compute_risk_metrics(stocks["TCS"].set_index("Date")["Close"])
    assert r["Max_Drawdown_%"] <= 0 and r["CVaR_95_%"] <= r["VaR_95_%"]


def test_skill_verdict_flags_a_model_no_better_than_naive():
    from utils.models import skill_verdict
    y = np.array([101.0, 102, 101, 103]); prev = np.array([100.0, 101, 102, 101])
    beats, msg = skill_verdict(y, prev, {"bad": prev + 5, "good": y})
    assert beats == {"bad": False, "good": True} and "beat the naive forecast" in msg
    beats, msg = skill_verdict(y, prev, {"bad": prev + 5})
    assert not any(beats.values()) and "No model beats" in msg


def test_train_models_reports_naive_baseline(synth_data):
    _, stocks = load_stock_folder(str(synth_data["stocks"]))
    out = train_models("RELIANCE", stocks["RELIANCE"])
    assert set(out["beats_naive"]) == {"Linear Regression", "XGBoost"} and out["skill_verdict"]
    assert out["naive_metrics"]["MAE"] > 0
