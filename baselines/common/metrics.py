
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_percentage_error

def calculate_metrics(y_true, y_pred):
    """
    Calculate standard regression metrics.
    Args:
        y_true (array-like): Ground truth values.
        y_pred (array-like): Predicted values.
    Returns:
        dict: Dictionary containing 'r2', 'mape', 'mae', 'mse'.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Avoid division by zero for MAPE
    mask = y_true != 0
    y_true_safe = y_true[mask]
    y_pred_safe = y_pred[mask]
    
    metrics = {
        "r2": r2_score(y_true, y_pred),
        "mape": mean_absolute_percentage_error(y_true_safe, y_pred_safe),
        "mae": np.mean(np.abs(y_true - y_pred)),
        "mse": np.mean((y_true - y_pred)**2)
    }
    return metrics

def print_metrics(metrics, title="Metrics"):
    print(f"\n--- {title} ---")
    print(f"R2 Score: {metrics['r2']:.4f}")
    print(f"MAPE:     {metrics['mape']:.2%}")
    print(f"MAE:      {metrics['mae']:.4f}")
    print(f"MSE:      {metrics['mse']:.4f}")
