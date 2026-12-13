"""Run the real Streamlit app headlessly on synthetic data and fail on any page that raises."""
import os

import pytest
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "nifty_platform.py")


@pytest.fixture()
def app(synth_data, monkeypatch):
    monkeypatch.setenv("NIFTY_DATA_PATH", str(synth_data["stocks"]))
    monkeypatch.setenv("NIFTY_INDEX_PATH", str(synth_data["index"]))
    return AppTest.from_file(APP, default_timeout=300).run()


def test_landing_page_has_no_exception(app):
    assert not app.exception


@pytest.mark.parametrize("idx", range(5))
def test_every_page_renders(app, idx):
    radio = app.sidebar.radio[0]
    app = app.sidebar.radio[0].set_value(radio.options[idx]).run()
    assert not app.exception, [e.value for e in app.exception]


def test_predictor_trains_when_the_button_is_pressed(app):
    radio = app.sidebar.radio[0]
    app = radio.set_value([o for o in radio.options if "Predictor" in o][0]).run()
    train = [b for b in app.button if "Train Models" in b.label]
    assert train, "Train Models button missing"
    app = train[0].click().run()
    assert not app.exception, [e.value for e in app.exception]


def test_missing_data_folder_is_reported_not_crashed(monkeypatch, tmp_path):
    monkeypatch.setenv("NIFTY_DATA_PATH", str(tmp_path / "nope"))
    monkeypatch.setenv("NIFTY_INDEX_PATH", str(tmp_path / "nope2"))
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception


def test_garbage_files_in_the_data_folder_do_not_crash_the_app(synth_data, tmp_path, monkeypatch):
    """Another user points the app at a messy folder: a header-only CSV, a non-CSV, an empty file, wrong columns."""
    import shutil
    d = tmp_path / "messy"
    shutil.copytree(synth_data["stocks"], d)
    (d / "HEADERONLY.csv").write_text("Date,Symbol,Series,Close\n")
    (d / "EMPTY.csv").write_text("")
    (d / "WRONGCOLS.csv").write_text("a,b,c\n1,2,3\n")
    (d / "notes.txt").write_text("not a csv")
    monkeypatch.setenv("NIFTY_DATA_PATH", str(d))
    monkeypatch.setenv("NIFTY_INDEX_PATH", str(synth_data["index"]))
    app = AppTest.from_file(APP, default_timeout=300).run()
    assert not app.exception, [e.value for e in app.exception]
    from utils.data_loader import load_stock_folder
    _, stocks = load_stock_folder(str(d))
    assert set(stocks) == {"RELIANCE", "TCS", "HDFCBANK", "INFY", "ITC", "SBIN", "LT", "MARUTI"}
