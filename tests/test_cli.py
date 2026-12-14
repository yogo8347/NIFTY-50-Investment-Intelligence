import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nifty50 import data, metrics
from nifty50.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_risk_metrics_match_the_streamlit_app_formula():
    pytest.importorskip("streamlit")
    from utils.data_loader import compute_risk_metrics
    c = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0.0004, 0.014, 800))))
    assert metrics.risk_metrics(c) == compute_risk_metrics(c)


def test_loader_cleans_and_maps(synth_data, tmp_path):
    extra = pd.DataFrame({"Date": ["2020-01-02", "2020-01-02", "2020-01-03", "bad"], "Symbol": "TISCO", "Series": "EQ", "Close": [10, 11, "x", 12]})
    extra.to_csv(synth_data["stocks"] / "TISCO.csv", index=False)
    (synth_data["stocks"] / "empty.csv").write_text("Date,Close,Symbol,Series\n")
    stocks = data.load_folder(synth_data["stocks"])
    assert "TATASTEEL" in stocks and "TISCO" not in stocks                     # legacy ticker renamed
    assert stocks["TATASTEEL"]["Date"].is_unique and (stocks["TATASTEEL"]["Close"] > 0).all()
    assert "empty" not in stocks


def test_missing_folder_and_bad_symbol_are_clear_errors(synth_data, capsys):
    assert main(["risk", "--data", "/no/such/folder"]) == 2 and "not found" in capsys.readouterr().err
    assert main(["stock", "NOPE", "--data", str(synth_data["stocks"])]) == 2
    assert main(["portfolio", "TCS", "--data", str(synth_data["stocks"])]) == 2    # one stock is not a portfolio
    assert main(["portfolio", "TCS", "ZZZZ", "--data", str(synth_data["stocks"])]) == 2


def test_risk_json_is_valid_and_sorted(synth_data, capsys):
    assert main(["risk", "--data", str(synth_data["stocks"]), "--json", "--top", "5", "--sort", "sharpe"]) == 0
    rows = json.loads(capsys.readouterr().out)["rows"]
    sh = [r["Sharpe_Ratio"] for r in rows]
    assert len(rows) == 5 and sh == sorted(sh, reverse=True)


def test_stock_report(synth_data, capsys):
    assert main(["stock", "tcs", "--data", str(synth_data["stocks"]), "--json"]) == 0
    j = json.loads(capsys.readouterr().out)
    assert j["symbol"] == "TCS" and j["high_52w"] >= j["last_close"] >= j["low_52w"] and j["below_52w_high_%"] <= 0


def test_portfolio_weights_valid_cap_respected_and_check_present(synth_data, capsys):
    assert main(["portfolio", "TCS", "INFY", "ITC", "SBIN", "--data", str(synth_data["stocks"]), "--json", "--max-weight", "0.4"]) == 0
    j = json.loads(capsys.readouterr().out)
    w = list(j["weights"].values())
    assert abs(sum(w) - 1) < 1e-3 and max(w) <= 0.4 + 1e-6 and min(w) >= 0
    wf = j["walk_forward_check"]
    assert wf["train_period"][1] < wf["test_period"][0]                          # test period is strictly later
    assert {"optimised_out_of_sample", "equal_weight_out_of_sample"} <= set(wf)


def test_impossible_weight_cap_rejected(synth_data):
    assert main(["portfolio", "TCS", "INFY", "ITC", "--data", str(synth_data["stocks"]), "--max-weight", "0.2"]) == 2


def test_split_like_jump_is_detected():
    d = pd.DataFrame({"Date": pd.bdate_range("2020-01-01", periods=5), "Close": [100.0, 101, 50, 51, 52]})
    assert data.suspect_jumps({"X": d}) == {"X": ["2020-01-03"]}


def test_runs_as_a_real_subprocess_and_reports_version(synth_data):
    env = {"PYTHONPATH": str(ROOT), "PATH": ""}
    out = subprocess.run([sys.executable, "-m", "nifty50", "--version"], capture_output=True, text=True, cwd=ROOT, env={**env})
    assert out.returncode == 0 and "nifty50" in out.stdout
    out = subprocess.run([sys.executable, "-m", "nifty50", "risk", "--data", str(synth_data["stocks"]), "--top", "3"], capture_output=True, text=True, cwd=ROOT, env=env)
    assert out.returncode == 0 and "Sharpe_Ratio" in out.stdout
