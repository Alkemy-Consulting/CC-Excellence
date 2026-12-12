import math

import numpy as np
import pandas as pd
import pytest

from modules.adherence import calculate_adherence
from modules.capacity_sizing_engine import erlang_b, erlang_c, service_level, find_min_agents_for_sl
from modules.erlang_inbound_advanced import calculate_erlang_inbound_capacity
from modules.erlang_module import ErlangCalculator
from modules import forecast_engine
from src.modules.utils.metrics_module import compute_metrics


def test_stable_queue():
    assert erlang_b(2, 1) == pytest.approx(2 / 3)
    assert erlang_c(1, 2) == pytest.approx(1 / 3)
    assert service_level(2, 2, 30, 180) == 0
    assert service_level(1, 2, 30, 180) == pytest.approx(1 - math.exp(-1 / 6) / 3)
    assert find_min_agents_for_sl(0, 180, 80, 20, 85) == 0
    assert find_min_agents_for_sl(900, 180, 80, 20, 90) == 1000


def test_patience_equal_to_aht_gives_poisson_occupancy():
    calculator = ErlangCalculator()
    # With one server, exponential patience = AHT gives a Poisson(1) population.
    for target in [0, 20, 100000]:
        sl, loss = calculator._erlang_a_metrics(1, 1, 60, 60, target)
        assert loss == pytest.approx(math.exp(-1))
        if not target:
            assert sl == pytest.approx(math.exp(-1))
        if target == 100000:
            assert sl == pytest.approx(1 - loss)
    assert calculator.erlang_a_agents(0, 60, 30, .8, 20) == (0, 1, 0, 0, 0)


def test_quarter_hour_load():
    data = pd.DataFrame({"SLOT ORARIO": ["09:00", "09:15"], "Mon": [30, 30]})
    report = calculate_erlang_inbound_capacity(data, aht_seconds=300)
    assert report["results_df"]["Traffic Erlang"].tolist() == [10, 10]


def test_percentage_conventions():
    scores = compute_metrics([0, 0, 2], [0, 2, 1], ["MAPE", "SMAPE", "RMSE"])
    assert scores["MAPE"] == 50
    assert scores["SMAPE"] == pytest.approx(800 / 9)
    assert scores["RMSE"] == pytest.approx(math.sqrt(5 / 3))
    assert np.isnan(compute_metrics([0], [1], ["MAPE"])["MAPE"])


def test_multiple_shifts():
    schedule = pd.DataFrame({"Agent": ["A", "A"], "ShiftStart": ["2025-01-01 09:00", "2025-01-01 14:00"],
                             "ShiftEnd": ["2025-01-01 10:00", "2025-01-01 15:00"]})
    events = pd.DataFrame({"Agent": ["A"] * 4, "Status": ["Available", "Break", "On Call", "Away"],
                           "Timestamp": ["2025-01-01 " + t for t in ("08:00", "09:30", "14:30", "16:00")]})
    assert calculate_adherence(schedule, events)["Adherence (%)"].iloc[0] == 50


def test_holdout_and_refit(monkeypatch):
    sizes = []

    def fit(data, date, target, name, params, config):
        sizes.append(len(data))
        count = config["forecast_periods"]
        future = pd.date_range(data[date].max(), periods=count + 1, freq="h")[1:]
        return pd.DataFrame({"ds": future, "yhat": 1}), {}, {}

    monkeypatch.setattr(forecast_engine, "_fit", fit)
    data = pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=20, freq="h"), "y": [1]*16 + [2]*4})
    frame, scores, _ = forecast_engine.run_enhanced_forecast(
        data.iloc[::-1], "ds", "y", "SARIMA", {}, {"forecast_periods": 2, "train_size": .8})
    assert sizes == [16, 20]
    assert scores["mape"] == 50
    assert frame.ds.min() > data.ds.max()
    with pytest.raises(ValueError, match="regular"):
        forecast_engine.run_enhanced_forecast(data.drop(4), "ds", "y", "SARIMA", {}, {})
