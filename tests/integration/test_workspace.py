from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("page", ["app.py", *sorted(f"pages/{path.name}" for path in (ROOT / "pages").glob("*.py"))])
def test_workspace_load(page):
    app = AppTest.from_file(str(ROOT / page), default_timeout=45).run()
    assert not app.exception
    assert not app.error


def test_forecast_survives_rerun():
    app = AppTest.from_file(str(ROOT / "pages/1_forecasting.py"), default_timeout=60).run()
    app.checkbox[0].check().run()
    app.button(key="run_forecast_button").click().run()
    assert not app.exception and not app.error
    result = app.session_state.last_forecast_df.copy()
    app.run()
    assert not app.exception and not app.error
    assert app.session_state.last_forecast_df.equals(result)
    assert any(metric.label == "MAPE" for metric in app.metric)
