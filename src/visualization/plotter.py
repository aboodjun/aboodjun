# src/visualization/plotter.py
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from src.pinn_core.model import PINN

def plot_results(model: PINN, grid_resolution=100):
    """
    Plots the velocity, pressure, and concentration fields.

    Args:
        model: The trained PINN model.
        grid_resolution: The resolution of the plotting grid.
    """
    # Create a grid of points
    x = np.linspace(0, 1, grid_resolution)
    y = np.linspace(0, 1, grid_resolution)
    X, Y = np.meshgrid(x, y)
    X_flat = X.flatten()
    Y_flat = Y.flatten()

    # Create input tensor for the model
    XY_test = tf.constant(np.stack([X_flat, Y_flat], axis=1), dtype=tf.float32)

    # Get model predictions
    predictions = model(XY_test)
    u_pred, v_pred, p_pred, C_pred, T_pred = predictions[:, 0], predictions[:, 1], predictions[:, 2], predictions[:, 3], predictions[:, 4]

    # Reshape the predictions to the grid
    U = u_pred.numpy().reshape(grid_resolution, grid_resolution)
    V = v_pred.numpy().reshape(grid_resolution, grid_resolution)
    P = p_pred.numpy().reshape(grid_resolution, grid_resolution)
    C = C_pred.numpy().reshape(grid_resolution, grid_resolution)
    T = T_pred.numpy().reshape(grid_resolution, grid_resolution)

    # Plot the results
    plt.figure(figsize=(16, 12))

    plt.subplot(2, 3, 1)
    plt.contourf(X, Y, np.sqrt(U**2 + V**2), levels=100, cmap='jet')
    plt.colorbar()
    plt.title('Velocity Magnitude')
    plt.xlabel('x')
    plt.ylabel('y')

    plt.subplot(2, 3, 2)
    plt.contourf(X, Y, P, levels=100, cmap='jet')
    plt.colorbar()
    plt.title('Pressure')
    plt.xlabel('x')
    plt.ylabel('y')

    plt.subplot(2, 3, 3)
    plt.contourf(X, Y, C, levels=100, cmap='jet')
    plt.colorbar()
    plt.title('Concentration')
    plt.xlabel('x')
    plt.ylabel('y')

    plt.subplot(2, 3, 4)
    plt.contourf(X, Y, T, levels=100, cmap='jet')
    plt.colorbar()
    plt.title('Temperature')
    plt.xlabel('x')
    plt.ylabel('y')


    plt.tight_layout()
    plt.savefig('results.png')
    plt.show()
