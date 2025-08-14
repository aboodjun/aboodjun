# Physics-Informed Neural Network for Hydrogen Leakage Simulation

This project is a prototype of a Physics-Informed Neural Network (PINN) to simulate hydrogen buoyant jet leakage. The goal is to achieve comparable accuracy to traditional CFD simulations with a significant reduction in computation time.

## Project Structure

- `main.py`: The main script to run the simulation.
- `src/`: Source code directory.
  - `data_input/`: Contains the script for defining simulation parameters.
  - `pinn_core/`: Contains the core PINN model implementation.
  - `validation/`: Contains the script for validating the model against benchmark data.
  - `visualization/`: Contains the script for plotting the results.
- `data/`: Directory for storing benchmark data.
- `requirements.txt`: A list of python dependencies for the project.

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the simulation:**
   ```bash
   python main.py
   ```

   This will train the PINN model, validate it against the benchmark data, and generate a `results.png` file with plots of the velocity, pressure, and concentration fields.

## MVP Features

- **Data Input Layer:** Accepts boundary conditions & physical constants.
- **PINN Core Model:** Encodes governing PDEs and boundary conditions into the neural network training.
- **Validation Module:** Compares PINN outputs to benchmark CFD/Sandia experimental data.
- **Basic Visualization:** Plots velocity, concentration, and temperature fields.
