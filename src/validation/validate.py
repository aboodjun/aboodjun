# src/validation/validate.py
import numpy as np
import tensorflow as tf
from src.pinn_core.model import PINN

def validate_model(model: PINN, benchmark_data_path: str):
    """
    Validates the PINN model against benchmark data.

    Args:
        model: The trained PINN model.
        benchmark_data_path: The path to the benchmark data CSV file.

    Returns:
        The mean squared error between the model's predictions and the benchmark data.
    """
    # Load benchmark data
    data = np.genfromtxt(benchmark_data_path, delimiter=',', skip_header=1)
    x_true, y_true, u_true, v_true, C_true = data[:, 0], data[:, 1], data[:, 2], data[:, 3], data[:, 4]

    # Create input tensor for the model
    X_true = tf.constant(np.stack([x_true, y_true], axis=1), dtype=tf.float32)

    # Get model predictions
    predictions = model(X_true)
    u_pred, v_pred, C_pred = predictions[:, 0], predictions[:, 1], predictions[:, 3] # p is not in the benchmark data

    # Calculate MSE
    mse_u = np.mean((u_true - u_pred.numpy())**2)
    mse_v = np.mean((v_true - v_pred.numpy())**2)
    mse_C = np.mean((C_true - C_pred.numpy())**2)

    total_mse = mse_u + mse_v + mse_C

    print(f"Validation MSE (u): {mse_u}")
    print(f"Validation MSE (v): {mse_v}")
    print(f"Validation MSE (C): {mse_C}")
    print(f"Total Validation MSE: {total_mse}")

    return total_mse
