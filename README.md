# Physics-Informed Neural Network for Pipe Flow

This is Phase 2 of my Fluid Mechanics I course project at Sharif University of Technology, September 2025. I used a physics-informed neural network (PINN) to approximate steady incompressible flow in a straight circular pipe with axial symmetry and zero swirl.

## Model

The PyTorch network takes cylindrical coordinates $(r,z)$ and predicts radial velocity, axial velocity, and pressure. It has five tanh hidden layers of 30 neurons. Automatic differentiation gives the derivatives for the continuity and radial and axial momentum residuals. The model uses 5,000 interior collocation points and 1,000 points on each of four boundaries. The loss includes the prescribed inlet and outlet pressures, zero radial velocity at the ends, no slip at the wall, and symmetry at the centerline.

The pipe has radius 1 and length 5, with density 1, dynamic viscosity 0.02, and inlet and outlet pressures of 5 and 0 in model units. The fully developed Hagen–Poiseuille reference under this pressure gradient is $v_z(r)=12.5(1-r^2)$.

## Results

The archived CPU run reached a total loss of 0.051694 after 15,000 epochs. Its plots show a pressure decline and near-zero axial velocity at the wall. The mid-pipe centerline speed is about 3.1 model units from the saved plot, compared with the analytical value of 12.5. The network therefore underpredicts the reference speed by about 75%. The archived run is documented by its plots and training log.

## Run

Install the dependencies in a Python environment with Jupyter or open the [course notebook](PINN_for_Pipe_Flow_Analysis_Reza_Barzegar.ipynb) in Colab.

```sh
python -m pip install torch numpy matplotlib
```

Run the self-contained cell under **9. Full Python Code** to train the model and save its numerical fields and plots in the notebook's working directory. The complete cell runs independently of the preceding examples. The checked-in standalone `main.py` has an indentation error at the physics-loss function. The notebook selects CUDA if it is available and otherwise uses the CPU. Sampling and initialization have no fixed seed, so a new run may produce different results.

## Course project

[Phase 1, scalar ODE](https://github.com/iamrezabarzegar/PINN-Phase-One), introduces the PINN loss with an exact solution and a measured evaluation RMSE.

[Course project report (PDF)](docs/PINNs%20for%20an%20ODE%20and%20Pipe%20Flow%20-%20Project%20Report.pdf) · [Word version](docs/PINNs%20for%20an%20ODE%20and%20Pipe%20Flow%20-%20Project%20Report.docx)

## License

This project is licensed under the MIT License.
