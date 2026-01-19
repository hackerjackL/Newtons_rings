
import numpy as np
from typing import Dict, Union, List
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def calculate_metrics(y_true: Union[np.ndarray, List], y_pred: Union[np.ndarray, List]) -> Dict[str, float]:
    """
    Calculate common regression metrics.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Filter out NaNs if any
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(mask):
        return {"mae": np.nan, "mse": np.nan, "rmse": np.nan, "mape": np.nan, "r2": np.nan}
        
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    # MAPE (avoid div by zero)
    with np.errstate(divide='ignore', invalid='ignore'):
        mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-9)))

    return {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "mape": float(mape),
        "r2": float(r2)
    }

def print_metrics(metrics: Dict[str, float]):
    """Print metrics nicely."""
    print("-" * 30)
    print(f"{'Metric':<10} | {'Value':<10}")
    print("-" * 30)
    for k, v in metrics.items():
        if "mape" in k:
            print(f"{k.upper():<10} | {v:.2%}")
        else:
            print(f"{k.upper():<10} | {v:.4f}")
    print("-" * 30)
