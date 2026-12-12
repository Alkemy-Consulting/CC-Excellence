import numpy as np
import pandas as pd

from ccx_engine.data import detect_frequency, prepare_series
from ccx_engine.forecast import compare
from ccx_engine.scheduling import demand_from_frame, solve_schedule


def test_forecast_keeps_weekday_and_refits_after_holdout():
    dates = pd.date_range("2025-01-06", periods=60, freq="W-MON")
    frame = pd.DataFrame({"date": dates, "volume": np.arange(1, 61)})
    series = prepare_series(frame, "date", "volume")
    assert detect_frequency(dates) == "W-MON"
    result = compare(series, 3, models=["seasonal_naive"], holdout=3)
    run = result.runs[0]
    assert run.ok
    assert run.validation["ds"].tolist() == list(dates[-3:])
    assert run.validation["yhat"].tolist() == [6, 7, 8]
    assert run.forecast["yhat"].tolist() == [9, 10, 11]
    assert run.forecast["ds"].dt.dayofweek.eq(0).all()


def test_split_shift_covers_two_blocks_without_staffing_the_gap():
    frame = pd.DataFrame({"slot": pd.date_range("2025-01-01 08:00", periods=20, freq="30min").strftime("%H:%M"),
                          "LUN": [1] * 8 + [0] * 4 + [1] * 8})
    demand, slots = demand_from_frame(frame, "slot", ["LUN"])
    result = solve_schedule(demand, slots, {
        "N_FT_NORMAL": 1, "PT32_NAMES": [], "ALLOW_4H": False, "ALLOW_6H": False,
        "ALLOW_8H_LUNCH": False, "MAX_DEFICIT_PER_SLOT": 0,
        "REQUIRE_NON_FRAGMENTED_GUARD": False, "NUM_WORKERS": 1, "MAX_TIME_SECONDS": 5,
    })
    assert result.status == "OPTIMAL"
    assert result.roster["Turno"].tolist() == ["8h_Spezzato(brk=4)"]
    assert result.coverage.query("Giorno == 'LUN'")["Coperti"].tolist() == frame["LUN"].tolist()
