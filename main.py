# main.py
import numpy as np
import tensorflow as tf
from src.data_input.parameters import SimulationParameters
from src.pinn_core.model import PINN
from src.validation.validate import validate_model
from src.visualization.plotter import plot_results

def main():
    # 1. Initialize parameters
    params = SimulationParameters()

    # 2. Create PINN model
    layers = [2, 128, 128, 128, 128, 5]  # Input (x,y), 4 hidden layers, Output (u,v,p,C,T)
    model = PINN(layers, params)

    # 3. Generate training data (collocation points)
    # For simplicity, we'll use a uniform grid of collocation points.
    # In a real scenario, you might want to sample points more densely near the jet.
    n_collocation = 10000
    x_collocation = np.random.rand(n_collocation, 1)
    y_collocation = np.random.rand(n_collocation, 1)
    X_collocation = tf.constant(np.hstack([x_collocation, y_collocation]), dtype=tf.float32)

    # Boundary data (placeholder)
    X_boundary = tf.constant(np.empty((0,2)), dtype=tf.float32)


    # 4. Training loop
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    epochs = 1 # For demonstration purposes, we'll run for a small number of epochs

    for epoch in range(epochs):
        with tf.GradientTape() as tape:
            loss = model.total_loss(X_collocation, X_boundary)

        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))

        if (epoch + 1) % 1 == 0:
            print(f'Epoch {epoch+1}, Loss: {loss.numpy()}')

    # 5. Validate the model
    print("\n--- Validation ---")
    validate_model(model, 'data/benchmark_data.csv')

    # 6. Visualize the results
    print("\n--- Visualization ---")
    plot_results(model)

if __name__ == '__main__':
    main()
