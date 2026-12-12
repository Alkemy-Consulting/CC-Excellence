"""Forecast models behind one interface.

Every model receives a regular, sorted ``pd.Series`` (DatetimeIndex with a frequency)
and returns point forecasts plus an 80% interval for ``horizon`` future steps.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np
import pandas as pd

Z80 = 1.2816


@dataclass
class ModelOutput:
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    info: dict


@dataclass
class ModelSpec:
    key: str
    label: str
    fit_predict: Callable[[pd.Series, int, int, dict], ModelOutput]
    description: str
    min_points: Callable[[int], int]


def _future_index(series: pd.Series, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(series.index[-1], periods=horizon + 1, freq=series.index.freq)[1:]


def _clip(out: ModelOutput) -> ModelOutput:
    # Contact volumes are never negative.
    out.mean = np.clip(np.asarray(out.mean, dtype=float), 0, None)
    out.lower = np.clip(np.asarray(out.lower, dtype=float), 0, None)
    out.upper = np.clip(np.asarray(out.upper, dtype=float), 0, None)
    return out


def _residual_band(mean: np.ndarray, residuals: np.ndarray) -> tuple:
    sd = float(np.nanstd(residuals)) if len(residuals) else 0.0
    steps = np.sqrt(np.arange(1, len(mean) + 1))
    width = Z80 * sd * np.minimum(steps, 3)
    return mean - width, mean + width


def seasonal_naive(series: pd.Series, horizon: int, season: int, params: dict) -> ModelOutput:
    y = series.to_numpy(dtype=float)
    m = season if len(y) >= season else 1
    mean = np.array([y[-m + (h % m)] for h in range(horizon)])
    residuals = y[m:] - y[:-m] if len(y) > m else np.array([])
    lo, hi = _residual_band(mean, residuals)
    return _clip(ModelOutput(mean, lo, hi, {"season": m}))


def holt_winters(series: pd.Series, horizon: int, season: int, params: dict) -> ModelOutput:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = series.astype(float)
    seasonal = params.get("seasonal", "add")
    if seasonal == "mul" and (y <= 0).any():
        seasonal = "add"
    use_season = season > 1 and len(y) >= 2 * season
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            y, trend=params.get("trend", "add"), damped_trend=params.get("damped", True),
            seasonal=seasonal if use_season else None, seasonal_periods=season if use_season else None,
            initialization_method="estimated",
        ).fit(optimized=True)
    mean = np.asarray(model.forecast(horizon))
    lo, hi = _residual_band(mean, np.asarray(model.resid))
    return _clip(ModelOutput(mean, lo, hi, {"seasonal": seasonal if use_season else None, "aic": float(model.aic)}))


def _auto_arima(series: pd.Series, horizon: int, season: int, seasonal: bool) -> ModelOutput:
    import pmdarima as pm

    y = series.to_numpy(dtype=float)
    kwargs = dict(seasonal=seasonal, stepwise=True, suppress_warnings=True, error_action="ignore",
                  max_p=3, max_q=3, max_order=6, information_criterion="aic")
    if seasonal:
        kwargs.update(m=season, D=1, max_P=1, max_Q=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pm.auto_arima(y, **kwargs)
        mean, conf = model.predict(n_periods=horizon, return_conf_int=True, alpha=0.2)
    return _clip(ModelOutput(np.asarray(mean), conf[:, 0], conf[:, 1],
                             {"order": list(model.order), "seasonal_order": list(model.seasonal_order)}))


def arima(series: pd.Series, horizon: int, season: int, params: dict) -> ModelOutput:
    return _auto_arima(series, horizon, season, seasonal=False)


def sarima(series: pd.Series, horizon: int, season: int, params: dict) -> ModelOutput:
    if season > 52:
        raise ValueError(f"SARIMA is not practical with a season of {season} steps: use Holt-Winters, Prophet or Timestral.")
    return _auto_arima(series, horizon, season, seasonal=True)


def prophet(series: pd.Series, horizon: int, season: int, params: dict) -> ModelOutput:
    from .prophet_core import ProphetForecaster

    df = pd.DataFrame({"ds": series.index, "y": series.to_numpy(dtype=float)})
    span_days = (series.index[-1] - series.index[0]).days
    freq = series.index.freqstr
    country = params.get("holidays_country")
    config = {
        "yearly_seasonality": span_days >= 2 * 365,
        "weekly_seasonality": not freq.startswith(("W", "M")),
        "daily_seasonality": freq in ("h", "30min", "15min"),
        **params,
        "add_holidays": bool(country),
    }
    model = ProphetForecaster().create_model(config, confidence_interval=0.8)
    model.fit(df)
    fc = model.predict(pd.DataFrame({"ds": _future_index(series, horizon)}))
    return _clip(ModelOutput(fc["yhat"].to_numpy(), fc["yhat_lower"].to_numpy(), fc["yhat_upper"].to_numpy(),
                             {"holidays": country or None}))


def timestral(series: pd.Series, horizon: int, season: int, params: dict) -> ModelOutput:
    from .timestral import forecast as timestral_forecast

    return _clip(timestral_forecast(series, horizon, params))


MODELS: Dict[str, ModelSpec] = {
    "seasonal_naive": ModelSpec("seasonal_naive", "Seasonal naive", seasonal_naive,
                                "Repeats the last season. Baseline every model must beat.", lambda m: m + 1),
    "holt_winters": ModelSpec("holt_winters", "Holt-Winters", holt_winters,
                              "Exponential smoothing with damped trend and seasonality.", lambda m: 2 * m),
    "arima": ModelSpec("arima", "ARIMA", arima, "Auto ARIMA without seasonality (AIC).", lambda m: 20),
    "sarima": ModelSpec("sarima", "SARIMA", sarima, "Auto seasonal ARIMA (AIC, one seasonal difference).",
                        lambda m: 3 * m),
    "prophet": ModelSpec("prophet", "Prophet", prophet,
                         "Additive trend, weekly/yearly seasonality and national holidays.", lambda m: 2 * m),
    "timestral": ModelSpec("timestral", "Timestral", timestral,
                           "Mistral AI time series foundation model, zero-shot, runs locally on CPU.", lambda m: 16),
}


def get_model(key: str) -> ModelSpec:
    if key not in MODELS:
        raise ValueError(f"Unknown model '{key}'. Available: {', '.join(MODELS)}")
    return MODELS[key]
