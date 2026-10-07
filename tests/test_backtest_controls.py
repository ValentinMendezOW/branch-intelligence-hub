"""The historical validation date must not masquerade as a data vintage."""

from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from branch_hub.backtests import greenfield_backtest


@pytest.fixture
def cutoff_app(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "app"))
    return AppTest.from_string(
        "from backtest_controls import render_greenfield_cutoff\nrender_greenfield_cutoff()"
    )


def test_default_explains_its_purpose_and_persists_selection(cutoff_app):
    app = cutoff_app.run()
    assert not app.exception
    assert app.date_input[0].label == "Backtest cutoff date"
    assert app.date_input[0].value == date.today() - timedelta(days=730)
    assert "not the age of the data" in app.caption[0].value
    app.date_input[0].set_value(date(2020, 3, 15)).run()
    assert not app.exception
    assert app.session_state["gf_cutoff"] == date(2020, 3, 15)


def test_existing_valid_date_is_migrated(cutoff_app):
    cutoff_app.session_state["hub_cfg"] = {"as_of_date": date(2021, 7, 3)}
    app = cutoff_app.run()
    assert not app.exception
    assert app.date_input[0].value == date(2021, 7, 3)


def test_future_date_from_old_sidebar_is_reset_with_explanation(cutoff_app):
    cutoff_app.session_state["sb_as_of"] = date.today() + timedelta(days=365)
    app = cutoff_app.run()
    assert not app.exception
    assert app.date_input[0].value < date.today()
    assert "outside the valid historical range" in app.info[0].value


def test_runner_uses_exact_cutoff_including_openings_on_that_date(monkeypatch):
    branches = pd.DataFrame({
        "established_date": pd.to_datetime(["2021-07-02 23:59", "2021-07-03 00:00", "2021-07-04 00:00"]),
        "institution_name": ["Test Bank"] * 3,
        "latitude": [40.0, 40.1, 40.2], "longitude": [-74.0, -74.1, -74.2],
        "county": ["Test"] * 3,
    })
    model = Mock()
    model.train.return_value = {"r2": 0.5}
    model.generate_candidates.return_value = branches.iloc[[0]].copy()
    model.score_candidates.side_effect = lambda frame: frame
    constructor = Mock(return_value=model)
    monkeypatch.setattr(greenfield_backtest, "GreenfieldModel", constructor)
    result = greenfield_backtest.run_greenfield_backtest(
        branches, pd.DataFrame(), pd.DataFrame(), "Test Bank", as_of_date=date(2021, 7, 3),
    )
    assert result["status"] == "success"
    assert result["as_of_date"] == "2021-07-03"
    assert result["n_actual"] == 2
    assert constructor.call_args.args[0].index.tolist() == [0]
    assert result["actual_openings"].index.tolist() == [1, 2]


def test_runner_rejects_future_cutoff_before_training():
    with pytest.raises(ValueError, match="before today"):
        greenfield_backtest.run_greenfield_backtest(
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "Test Bank",
            as_of_date=date.today() + timedelta(days=365),
        )
