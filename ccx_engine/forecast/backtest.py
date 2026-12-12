"""Chronological holdout comparison: the same split and the same metrics for every model."""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ..data import season_length
from ..metrics import forecast_scores
from .models import MODELS, get_model

RANK_METRIC = "wape"


@dataclass
class ModelRun:
    key: str
    label: str
    ok: bool
    error: Optional[str] = None
    scores: Dict[str, float] = field(default_factory=dict)
    validation: Optional[pd.DataFrame] = None   # ds, actual, yhat, lower, upper
    forecast: Optional[pd.DataFrame] = None     # ds, yhat, lower, upper
    info: dict = field(default_factory=dict)
    fit_seconds: float = 0.0


@dataclass
class Comparison:
    frequency: str
    season: int
    horizon: int
    holdout: int
    train_end: str
    runs: List[ModelRun]
    best: Optional[str]

    def table(self) -> pd.DataFrame:
        rows = [{"model": r.label, "key": r.key, **r.scores, "seconds": round(r.fit_seconds, 2),
                 "status": "ok" if r.ok else r.error} for r in self.runs]
        df = pd.DataFrame(rows)
        if RANK_METRIC in df:
            df = df.sort_values(RANK_METRIC, na_position="last").reset_index(drop=True)
        return df


def holdout_length(n: int, horizon: int, holdout: Optional[int] = None) -> int:
    """Default holdout: the forecast horizon, capped at 20% of the history."""
    h = holdout if holdout is not None else min(horizon, max(1, int(round(0.2 * n))))
    if h < 1:
        raise ValueError("The holdout must be at least one step.")
    if n - h < 10:
        raise ValueError("Need at least ten training observations before the holdout.")
    return h


def _frame(index, out, actual=None) -> pd.DataFrame:
    df = pd.DataFrame({"ds": index, "yhat": out.mean, "lower": out.lower, "upper": out.upper})
    if actual is not None:
        df.insert(1, "actual", np.asarray(actual, dtype=float))
    return df


def run_model(series: pd.Series, key: str, horizon: int, holdout: int, season: int,
              params: Optional[dict] = None) -> ModelRun:
    spec = get_model(key)
    params = params or {}
    run = ModelRun(key=key, label=spec.label, ok=False)
    started = time.perf_counter()
    try:
        train, test = series.iloc[:-holdout], series.iloc[-holdout:]
        if len(train) < spec.min_points(season):
            raise ValueError(f"needs at least {spec.min_points(season)} training points, has {len(train)}")
        val = spec.fit_predict(train, holdout, season, params)
        if len(val.mean) != holdout or not np.isfinite(val.mean).all():
            raise ValueError("returned an invalid validation forecast")
        run.scores = forecast_scores(test.to_numpy(), val.mean, val.lower, val.upper)
        run.validation = _frame(test.index, val, test.to_numpy())
        full = spec.fit_predict(series, horizon, season, params)
        future = pd.date_range(series.index[-1], periods=horizon + 1, freq=series.index.freq)[1:]
        run.forecast = _frame(future, full)
        run.info = full.info
        run.ok = True
    except Exception as exc:  # a failing model must not break the comparison
        run.error = f"{type(exc).__name__}: {exc}"
        run.info = {"traceback": traceback.format_exc(limit=3)}
    run.fit_seconds = time.perf_counter() - started
    return run


def compare(series: pd.Series, horizon: int, models: Optional[List[str]] = None,
            holdout: Optional[int] = None, params: Optional[Dict[str, dict]] = None,
            on_progress: Optional[Callable[[str, int, int], None]] = None) -> Comparison:
    """Fit every model on the same training window, score on the same holdout, refit on all data."""
    if series.index.freq is None:
        raise ValueError("The series must have a regular frequency (use ccx_engine.data.prepare_series).")
    if horizon < 1:
        raise ValueError("The horizon must be at least one step.")
    models = models or [k for k in MODELS if k != "timestral"]
    params = params or {}
    season = season_length(series.index.freqstr)
    h = holdout_length(len(series), horizon, holdout)
    runs = []
    for i, key in enumerate(models):
        if on_progress:
            on_progress(key, i, len(models))
        runs.append(run_model(series, key, horizon, h, season, params.get(key)))
    ok = [r for r in runs if r.ok and np.isfinite(r.scores.get(RANK_METRIC, np.nan))]
    best = min(ok, key=lambda r: r.scores[RANK_METRIC]).key if ok else None
    return Comparison(frequency=series.index.freqstr, season=season, horizon=horizon, holdout=h,
                      train_end=str(series.index[-h - 1]), runs=runs, best=best)
