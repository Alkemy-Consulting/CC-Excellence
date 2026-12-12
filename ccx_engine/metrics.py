"""Forecast accuracy metrics shared by every model and every UI."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def compute_metrics(y_true, y_pred, metrics):
    values = compute_all_metrics(y_true, y_pred)
    return {name: values.get(name.upper(), np.nan) for name in metrics}


def compute_all_metrics(y_true, y_pred):
    """MAE, MSE, RMSE, MAPE (zero actuals skipped), SMAPE and WAPE, in percent where relevant."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    keys = ["MAE", "MSE", "RMSE", "MAPE", "SMAPE", "WAPE"]
    if len(y_true) == 0 or len(y_pred) == 0:
        return {k: np.nan for k in keys}
    if len(y_true) != len(y_pred):
        raise ValueError(f"Dimensioni incompatibili: y_true={len(y_true)}, y_pred={len(y_pred)}")

    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(valid):
        return {k: np.nan for k in keys}
    actual, forecast = y_true[valid], y_pred[valid]

    mae = mean_absolute_error(actual, forecast)
    mse = mean_squared_error(actual, forecast)
    rmse = np.sqrt(mse)
    error = np.abs(actual - forecast)
    mask = actual != 0
    mape = 100 * np.mean(error[mask] / np.abs(actual[mask])) if mask.any() else np.nan
    scale = np.abs(actual) + np.abs(forecast)
    # A perfect zero/zero pair contributes zero to the sample mean.
    smape = 200 * np.mean(np.divide(error, scale, out=np.zeros_like(error), where=scale > 0))
    total = np.abs(actual).sum()
    wape = 100 * error.sum() / total if total > 0 else np.nan
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE": mape, "SMAPE": smape, "WAPE": wape}


def forecast_scores(actual, predicted, lower=None, upper=None) -> dict:
    """Lower-case score dict used by the comparison: mape, smape, wape, mae, rmse, r2, coverage."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    base = compute_all_metrics(actual, predicted)
    out = {k.lower(): float(v) for k, v in base.items() if k != "MSE"}
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    out["r2"] = 1 - float(np.sum((actual - predicted) ** 2)) / ss_tot if len(actual) > 1 and ss_tot > 0 else float("nan")
    if lower is not None and upper is not None:
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        out["coverage"] = float(100 * np.mean((actual >= lower) & (actual <= upper)))
    else:
        out["coverage"] = float("nan")
    return out
