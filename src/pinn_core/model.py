# src/pinn_core/model.py
import tensorflow as tf
from src.data_input.parameters import SimulationParameters

class PINN(tf.keras.Model):
    def __init__(self, layers, params: SimulationParameters):
        super(PINN, self).__init__()
        self.hidden = [tf.keras.layers.Dense(units, activation='tanh') for units in layers]
        self.output_layer = tf.keras.layers.Dense(5) # u, v, p, C, T
        self.params = params

    def call(self, inputs):
        x, y = inputs[:, 0:1], inputs[:, 1:2]
        X = tf.concat([x, y], axis=1)
        for layer in self.hidden:
            X = layer(X)
        return self.output_layer(X)

    def total_loss(self, X_collocation, X_boundary):
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(X_collocation)
            with tf.GradientTape(persistent=True) as inner_tape:
                inner_tape.watch(X_collocation)
                predictions = self.call(X_collocation)
                u, v, p, C, T = predictions[:, 0:1], predictions[:, 1:2], predictions[:, 2:3], predictions[:, 3:4], predictions[:, 4:5]
                x, y = X_collocation[:, 0:1], X_collocation[:, 1:2]

            # First-order derivatives
            u_grads = inner_tape.gradient(u, X_collocation)
            v_grads = inner_tape.gradient(v, X_collocation)
            p_grads = inner_tape.gradient(p, X_collocation)
            C_grads = inner_tape.gradient(C, X_collocation)
            T_grads = inner_tape.gradient(T, X_collocation)
            u_x, u_y = u_grads[:, 0:1], u_grads[:, 1:2]
            v_x, v_y = v_grads[:, 0:1], v_grads[:, 1:2]
            p_x, p_y = p_grads[:, 0:1], p_grads[:, 1:2]
            C_x, C_y = C_grads[:, 0:1], C_grads[:, 1:2]
            T_x, T_y = T_grads[:, 0:1], T_grads[:, 1:2]

        # Second-order derivatives
        u_x_grads = tape.gradient(u_x, X_collocation)
        u_y_grads = tape.gradient(u_y, X_collocation)
        v_x_grads = tape.gradient(v_x, X_collocation)
        v_y_grads = tape.gradient(v_y, X_collocation)
        C_x_grads = tape.gradient(C_x, X_collocation)
        C_y_grads = tape.gradient(C_y, X_collocation)
        T_x_grads = tape.gradient(T_x, X_collocation)
        T_y_grads = tape.gradient(T_y, X_collocation)
        u_xx, _ = u_x_grads[:, 0:1], u_x_grads[:, 1:2]
        _, u_yy = u_y_grads[:, 0:1], u_y_grads[:, 1:2]
        v_xx, _ = v_x_grads[:, 0:1], v_x_grads[:, 1:2]
        _, v_yy = v_y_grads[:, 0:1], v_y_grads[:, 1:2]
        C_xx, _ = C_x_grads[:, 0:1], C_x_grads[:, 1:2]
        _, C_yy = C_y_grads[:, 0:1], C_y_grads[:, 1:2]
        T_xx, _ = T_x_grads[:, 0:1], T_x_grads[:, 1:2]
        _, T_yy = T_y_grads[:, 0:1], T_y_grads[:, 1:2]


        # PDE residuals
        continuity = u_x + v_y
        momentum_x = self.params.gas_density * (u * u_x + v * u_y) + p_x - self.params.gas_viscosity * (u_xx + u_yy)
        momentum_y = self.params.gas_density * (u * v_x + v * v_y) + p_y - self.params.gas_viscosity * (v_xx + v_yy) - (self.params.gas_density - self.params.air_density) * self.params.g
        concentration = u * C_x + v * C_y - (C_xx + C_yy) # Assuming diffusion coeff D=1 for simplicity
        energy = self.params.gas_density * self.params.gas_specific_heat * (u * T_x + v * T_y) - self.params.gas_thermal_conductivity * (T_xx + T_yy)

        # Loss
        loss_continuity = tf.reduce_mean(tf.square(continuity))
        loss_momentum_x = tf.reduce_mean(tf.square(momentum_x))
        loss_momentum_y = tf.reduce_mean(tf.square(momentum_y))
        loss_concentration = tf.reduce_mean(tf.square(concentration))
        loss_energy = tf.reduce_mean(tf.square(energy))

        physics_loss = loss_continuity + loss_momentum_x + loss_momentum_y + loss_concentration + loss_energy

        # Boundary condition loss (placeholder)
        boundary_loss = 0.0

        return physics_loss + boundary_loss
