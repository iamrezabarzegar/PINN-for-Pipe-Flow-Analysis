# PINN for Pipe Flow Analysis

A physics-informed neural network in PyTorch that predicts the velocity and pressure of steady, incompressible flow in a straight circular pipe from the governing equations and boundary conditions alone. I checked its prediction against the exact Hagen–Poiseuille profile. This is the second phase of my Fluid Mechanics I course project; [the first phase](https://github.com/iamrezabarzegar/PINN-Phase-One) tests the same method on an ODE with a known solution.

![Archived run: the network's axial velocity at mid-pipe against the Hagen–Poiseuille profile, and the training loss over 15,000 epochs](docs/images/archived-profile-and-loss.png)

*Archived run, September 2025. Left: axial velocity across the radius at mid-pipe, network (red) against the exact profile (blue, dashed). Right: total training loss.*

The network learned a pressure field that falls from inlet to outlet and an axial velocity that goes to zero at the wall, but its centerline speed at mid-pipe was about 3.1 against the exact 12.5, roughly 75% low. A rerun of the same code without a fixed seed predicted almost no flow at all. Both results are documented below with their numbers.

## The problem

The pipe has radius $R = 1$ and length $L = 5$. The flow is steady, incompressible and axisymmetric with no swirl, so every quantity depends on the radius $r$ and the axial position $z$ only. The network takes $(r, z)$ and returns the radial velocity $v_r$, the axial velocity $v_z$ and the pressure $p$. All values are in model units.

| Parameter | Symbol | Value |
|---|---|---|
| Pipe radius | $R$ | 1 |
| Pipe length | $L$ | 5 |
| Density | $\rho$ | 1 |
| Dynamic viscosity | $\mu$ | 0.02 |
| Inlet pressure | $p_{\mathrm{in}}$ | 5 |
| Outlet pressure | $p_{\mathrm{out}}$ | 0 |

### Governing equations

The loss uses the residuals of the continuity equation and the radial and axial momentum equations in cylindrical coordinates, exactly as `pde_loss` in `main.py` computes them:

$$\frac{\partial v_r}{\partial r} + \frac{v_r}{r} + \frac{\partial v_z}{\partial z} = 0$$

$$\rho\left(v_r\frac{\partial v_r}{\partial r} + v_z\frac{\partial v_r}{\partial z}\right) = -\frac{\partial p}{\partial r} + \mu\left(\frac{\partial^2 v_r}{\partial r^2} + \frac{1}{r}\frac{\partial v_r}{\partial r} - \frac{v_r}{r^2} + \frac{\partial^2 v_r}{\partial z^2}\right)$$

$$\rho\left(v_r\frac{\partial v_z}{\partial r} + v_z\frac{\partial v_z}{\partial z}\right) = -\frac{\partial p}{\partial z} + \mu\left(\frac{\partial^2 v_z}{\partial r^2} + \frac{1}{r}\frac{\partial v_z}{\partial r} + \frac{\partial^2 v_z}{\partial z^2}\right)$$

PyTorch's automatic differentiation supplies every derivative. In the terms divided by $r$, the code uses $r + 10^{-8}$ to avoid division by zero on the centerline.

### Boundary conditions

| Boundary | Location | Conditions |
|---|---|---|
| Inlet | $z = 0$ | $p = 5$, $v_r = 0$ |
| Outlet | $z = L$ | $p = 0$, $v_r = 0$ |
| Wall | $r = R$ | $v_r = 0$, $v_z = 0$ (no slip) |
| Centerline | $r = 0$ | $v_r = 0$, $\partial v_z / \partial r = 0$ (symmetry) |

## How it works

| Setting | Value |
|---|---|
| Network | 2 inputs $(r, z)$, 5 hidden layers of 30 tanh neurons, 3 outputs $(v_r, v_z, p)$ |
| Interior points | 5,000, with $r = R\sqrt{\xi}$ and $z = L\eta$ for uniform random $\xi, \eta$ on $[0, 1]$ |
| Boundary points | 1,000 on each of the four boundaries |
| Loss | $L = L_{\mathrm{PDE}} + 100\ L_{\mathrm{BC}}$ |
| Optimizer | Adam, learning rate $10^{-3}$, multiplied by 0.9 every 1,000 epochs |
| Epochs | 15,000 |
| Seed | none |

The square root in the radial sampling spreads the interior points uniformly over the cross-section instead of crowding them at the axis. The points stay fixed during training. $L_{\mathrm{PDE}}$ is the sum of the mean squares of the three residuals, and $L_{\mathrm{BC}}$ is the sum of the mean squared errors of the boundary conditions in the table above.

### Reference solution

For fully developed flow the axial velocity depends on $r$ only and the pressure gradient is constant, $dp/dz = (p_{\mathrm{out}} - p_{\mathrm{in}})/L = -1$. The axial momentum equation then integrates to the Hagen–Poiseuille profile

$$v_z(r) = -\frac{1}{4\mu}\frac{dp}{dz}\left(R^2 - r^2\right) = 12.5\left(1 - r^2\right),$$

with a centerline speed of 12.5 and a flow rate of $Q = \pi R^4 (-dp/dz) / (8\mu) \approx 19.63$. The network never sees this profile during training. I evaluated it with the code's own loss functions at 5,000 interior points and 1,000 points on each boundary: the exact fields give a total loss of $5 \times 10^{-16}$, zero to single-precision rounding. The training objective is therefore minimized by the correct answer.

## Results

### The archived run (September 2025)

![Archived run: predicted axial velocity and pressure fields over the pipe, 0 ≤ z ≤ 5 and 0 ≤ r ≤ 1](docs/images/archived-velocity-and-pressure-fields.png)

*Archived run, predicted axial velocity (top) and pressure (bottom). Horizontal axis: position along the pipe; vertical axis: radius.*

The pressure falls from 5 at the inlet to 0 at the outlet, and the axial velocity goes to zero at the wall. The velocity field still changes along the pipe, which fully developed flow would not do. At the mid-pipe slice ($z = 2.513$ on the evaluation grid) the network's centerline speed is $3.11 \pm 0.02$, which I read from the pixels of the archived 300 dpi figure. The exact value is 12.5, so the prediction is 9.4 units, or 75%, too low.

| Epoch | Total loss | PDE loss | Boundary loss (before the factor 100) |
|---|---|---|---|
| 1,000 | 1.2888 | 1.2707 | 1.8010 × 10⁻⁴ |
| 12,000 | 0.97509 | 0.97296 | 2.1252 × 10⁻⁵ |
| 13,000 | 0.11705 | 0.089593 | 2.7456 × 10⁻⁴ |
| 15,000 | 0.051694 | 0.044676 | 7.0186 × 10⁻⁵ |

*Selected lines of the training log saved in the notebook.*

The loss sat near 1 for 12,000 epochs and dropped sharply between epochs 12,000 and 13,000. A loss of exactly 1 has a simple meaning here: zero velocity everywhere with the linear pressure $p = 5 - z$ satisfies every boundary condition and makes the continuity and radial momentum residuals vanish, but leaves an axial momentum residual of $-1$ at every point. The boundary terms can therefore be almost perfectly satisfied while the velocity field is still wrong, which is why I compared the result with the exact profile and not only with the loss.

### A rerun of the same code (11 December 2026)

I ran the notebook's full-code cell unchanged on a CPU (Linux, PyTorch 2.15.0, 3 threads, 35.6 minutes for 15,000 epochs). The code sets no seed, so the sample points and the initial weights differed from the archived run.

| Quantity | Archived run | Rerun |
|---|---|---|
| Total loss at epoch 15,000 | 0.051694 | 0.99689 |
| PDE loss at epoch 15,000 | 0.044676 | 0.99561 |
| Boundary loss at epoch 15,000 | 7.0186 × 10⁻⁵ | 1.2774 × 10⁻⁵ |
| Centerline speed at $z = 2.513$ (exact 12.5) | 3.11 | 0.0094 |
| Largest axial speed on the evaluation grid | above 3.6 | 0.013 |
| Flow rate at $z = 2.513$ (exact 19.63) | not saved | 0.013 |

![Rerun: axial velocity at z = 2.513 stays near zero against the exact parabola; its loss stays near 1 for all 15,000 epochs while the archived run drops after epoch 12,000](docs/images/rerun-profile-and-loss.png)

*Rerun. Left: axial velocity at z = 2.513 against the exact profile. Right: total loss at every epoch, with the archived run's logged values every 1,000 epochs.*

The rerun never left the plateau. Its total loss never fell below 0.9, its axial velocity stayed below 0.013 everywhere on the grid, and its pressure stayed within 0.083 of the linear profile $5 - z$. This is the zero-velocity state described above.

A second unseeded run on the same day, of `main.py` itself, ended the same way: total loss 0.99910 at epoch 15,000, a centerline speed of 0.0033 at $z = 2.513$, a flow rate of 0.0045 through that cross-section and a pressure within 0.027 of $5 - z$ (Linux, PyTorch 2.15.0, 4 threads, 33.3 minutes). Two reruns cannot tell how often the late drop of the archived run happens, but they show that the code as written does not reach that result every time.

## Running it

```bash
python -m pip install -r requirements.txt
python main.py
```

`main.py` is the same code as the cell under "9. Full Python Code" in the notebook. It trains for 15,000 epochs, prints the losses every 1,000 epochs, and writes `pinn_pipe_flow_data.npz` (the predicted fields on a 200 × 100 grid, the exact profile and the loss history) and `PINN_Pipe_Flow_Results.png` (the four panels of the figures above) to the working folder. It uses an NVIDIA GPU when PyTorch finds one; on a CPU, a full run took about 35 minutes. On a machine without a GPU, the CPU build of PyTorch is a much smaller download:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy matplotlib
```

Until December 2026, a stray line-continuation character after the `pde_loss` signature stopped `main.py` with a syntax error. I removed that one character, which makes the file identical to the notebook's full-code cell, and confirmed the fix with the complete run above. [The notebook](PINN_for_Pipe_Flow_Analysis_Reza_Barzegar.ipynb) also explains each part of the code and keeps the training log and the result figure of the archived run.

## Project layout

```
main.py                                         the training script
PINN_for_Pipe_Flow_Analysis_Reza_Barzegar.ipynb course notebook with explanations, the archived log and figure
requirements.txt                                Python dependencies
docs/                                           project report (PDF and Word) and README images
LICENSE                                         MIT license
```

## Limitations

- The code sets no random seed, so the sample points and initial weights change from run to run, and so does the outcome. In the three runs documented here, one left the plateau late in training and two never did.
- Even the archived run underpredicted the centerline speed by about 75%. The training loss does not reveal this: it measures residuals at the training points, not the error across the pipe, which is why I compared against the exact profile.
- For the archived run, the field export, the network weights and the sampled points were not saved, so I could not compute an error over the whole profile or check the flow rate for that run.
- The setup covers one geometry and one pressure difference, in model units.

## Report

The project report covers this phase and the ODE phase, with the equations, the boundary conditions, the archived results and the rerun: [PDF](docs/PINNs%20for%20an%20ODE%20and%20Pipe%20Flow%20-%20Project%20Report.pdf) · [Word](docs/PINNs%20for%20an%20ODE%20and%20Pipe%20Flow%20-%20Project%20Report.docx). The same report is filed in the [Phase One repository](https://github.com/iamrezabarzegar/PINN-Phase-One).

Course: Fluid Mechanics I (instructor: Mohamad Sadeq Karimi), Sharif University of Technology, September 2025.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

---

Reza Barzegar, B.Sc. student in Mechanical Engineering, Sharif University of Technology
