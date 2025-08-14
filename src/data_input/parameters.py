# src/data_input/parameters.py

class SimulationParameters:
    def __init__(self):
        # Nozzle parameters
        self.nozzle_diameter = 0.01  # meters

        # Inlet velocity
        self.inlet_velocity = 100  # m/s

        # Gas properties (Hydrogen)
        self.gas_density = 0.0838  # kg/m^3
        self.gas_viscosity = 8.9e-6  # Pa*s
        self.gas_specific_heat = 14300 # J/(kg*K)
        self.gas_thermal_conductivity = 0.182 # W/(m*K)

        # Ambient air properties
        self.air_density = 1.225  # kg/m^3
        self.air_viscosity = 1.81e-5  # Pa*s

        # Gravitational acceleration
        self.g = 9.81  # m/s^2
