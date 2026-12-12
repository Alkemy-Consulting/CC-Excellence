import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def compute_metrics(y_true, y_pred, metrics):
    values = compute_all_metrics(y_true, y_pred)
    return {name: values.get(name.upper(), np.nan) for name in metrics}


def compute_all_metrics(y_true, y_pred):
    """
    Calcola tutte le metriche standard con gestione robusta degli errori.
    """
    # Conversione e validazione
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    
    if len(y_true) == 0 or len(y_pred) == 0:
        return {k: np.nan for k in ["MAE", "MSE", "RMSE", "MAPE", "SMAPE"]}
    
    if len(y_true) != len(y_pred):
        raise ValueError(f"Dimensioni incompatibili: y_true={len(y_true)}, y_pred={len(y_pred)}")

    # Rimuovi valori non finiti
    valid_indices = np.isfinite(y_true) & np.isfinite(y_pred)
    
    if not np.any(valid_indices):
        return {k: np.nan for k in ["MAE", "MSE", "RMSE", "MAPE", "SMAPE"]}

    y_true_clean = y_true[valid_indices]
    y_pred_clean = y_pred[valid_indices]

    try:
        mae = mean_absolute_error(y_true_clean, y_pred_clean)
        mse = mean_squared_error(y_true_clean, y_pred_clean)
        rmse = np.sqrt(mse)
    except Exception:
        mae = mse = rmse = np.nan

    actual, forecast = y_true_clean, y_pred_clean
    error = np.abs(actual - forecast)
    mask = actual != 0
    mape = 100 * np.mean(error[mask] / np.abs(actual[mask])) if mask.any() else np.nan
    scale = np.abs(actual) + np.abs(forecast)
    # A perfect zero/zero pair contributes zero to the sample mean.
    smape = 200 * np.mean(np.divide(error, scale, out=np.zeros_like(error), where=scale > 0))

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE": mape,
        "SMAPE": smape
    }