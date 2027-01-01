# Parabolic systems, PINNs

Three coupled time-dependent systems: the Gray-Scott reaction-diffusion model, trained window by window, the unsteady flow around a cylinder, parametrised by the viscosity, and the 3D Ethier-Steinman flow, an exact solution of Navier-Stokes.

| file | system | conditions (BC, IC) | extra |
|---|---|---|---|
| `gray_scott_2d.py` | Gray-Scott, $(-1,1)^2$ periodic | periodic by embedding, weak IC | 7 time windows, finite-difference reference |
| `navier_stokes_2d.py` | Navier-Stokes around a cylinder | weak, weak | $\nu\in[0.09,0.11]$ as an input |
| `navier_stokes_3d_beltrami.py` | 3D Navier-Stokes, Ethier-Steinman flow in $(-1,1)^3$ | weak (velocity), weak (velocity) | exact solution, ENG against SS-BFGS, cost per epoch |

## Common setting

Space-time PINNs: the network takes $(t,x)$ (and $\mu$), the loss sums the weighted mean squared residuals of the PDE, of the boundary conditions and of the initial condition (label `"ic interior"`), one weight per component. The files train with ENG, the `Projector` default.

---

## 1. Gray-Scott, time-marching

`gray_scott_2d.py`

**Problem.** $\Omega=(-1,1)^2$ periodic, $t\in(0,0.7)$; $\varepsilon_1=0.2$, $\varepsilon_2=0.1$, $b_1=40$, $b_2=100$, $c_1=c_2=1000$:

$$
\left\{
\begin{aligned}
\partial_tu&=\varepsilon_1\Delta u+b_1(1-u)-c_1uv^2,\\
\partial_tv&=\varepsilon_2\Delta v-b_2v+c_2uv^2,
\end{aligned}
\right.
\qquad
\begin{aligned}
u_0&=1-e^{-10((x+0.05)^2+(y+0.02)^2)},\\
v_0&=e^{-10((x-0.05)^2+(y-0.02)^2)} .
\end{aligned}
$$

**Method.**

* `MultiTimeProjector`: 7 windows of length $0.1$, one network each; the initial condition of window $k+1$ is the solution of window $k$ at its end.
* Periodicity by construction: the network receives $(t,\cos\pi x,\sin\pi x,\cos\pi y,\sin\pi y)$ (`embedding="periodic"`), no boundary residual.
* MLP $[12]\times5$ (SiLU), 5000 to 6000 points and 700 to 1000 epochs per window; weights $10^{-2}$ on the PDE, $(10,20)$ on the initial condition.
* Reference: periodic finite differences, $240\times240$, RK4 with $\Delta t=10^{-4}$.

**Results.** None recorded; the PINN and the reference are plotted side by side at several times.

---

## 2. Unsteady flow around a cylinder

`navier_stokes_2d.py`

**Problem.** Box $(-2.5,7.5)\times(-2.5,2.5)$ minus the unit disk, $t\in(0,10)$, setting of arXiv:2402.03153:

$$
\partial_t\mathbf u+(\mathbf u\cdot\nabla)\mathbf u+\nabla p-\nu\Delta\mathbf u=0,\qquad\nabla\cdot\mathbf u=0,
$$

with $\mathbf u=(1,0)$ at the inlet (west), $\mathbf u=0$ on south, north and the cylinder, $p=0$ at the outlet (east), and zero initial data.

**Method.** $\nu\in[0.09,0.11]$ is a network input, so one training covers the range. MLP $[16,32,16]$ on $(t,x,y,\nu)$ with output $(u,v,p)$; residuals written in the file; 8000 interior, boundary and initial points, weights 10 on momentum and boundary terms; 150 epochs.

**Results.** None recorded; velocity, pressure, speed and vorticity are plotted.

---

## 3. Ethier-Steinman flow in 3D

`navier_stokes_3d_beltrami.py`

**Problem.** $(-1,1)^3\times(0,1)$, $\rho=1$, $\nu=1$, no source, the exact Beltrami flow of Ethier and Steinman (1994), $a=\pi/4$, $d=\pi/2$:

$$
u=-a\left[e^{ax}\sin(ay+dz)+e^{az}\cos(ax+dy)\right]e^{-\nu d^2t},
$$

$v$ and $w$ by the cyclic permutation $x\to y\to z\to x$, and

$$
p=-\frac{a^2}{2}\Big[e^{2ax}+e^{2ay}+e^{2az}+2\sin(ax+dy)\cos(az+dx)e^{a(y+z)}+2\sin(ay+dz)\cos(ax+dy)e^{a(z+x)}+2\sin(az+dx)\cos(ay+dz)e^{a(x+y)}\Big]e^{-2\nu d^2t}.
$$

NSFnets (Jin et al., J. Comput. Phys. 426, 2021) use $a=d=1$ on the same cube (`--a 1 --d 1`). The momentum and continuity residuals of the library model on this solution are below $3\cdot10^{-15}$ (`tests/test_jax/physical_models/test_navier_stokes_unsteady.py`).

**Method.** `IncompressibleNavierStokesND` (`physical_models/temporal_pde/navier_stokes.py`): interior residual $\partial_t\mathbf u+(\mathbf u\cdot\nabla)\mathbf u-\nu\Delta\mathbf u+\nabla p$, $\nabla\cdot\mathbf u$; Dirichlet data on the velocity on the six faces and initial velocity, both from the exact solution; no condition on $p$, compared after subtracting its mean. One MLP from $(t,x,y,z)$ to $(u,v,w,p)$, by default $5\times16$ (tanh, 1236 parameters, the network budget of the 3D aneurysm examples), $4\times32$ (3460 parameters) with `--hidden 32,32,32,32`; 2000 interior, 1000 boundary and 1000 initial points; weights 1 (interior) and 10 (boundary, initial).

**Results.** Relative $L^2$ errors on a $21^3$ grid, one run each, CPU (12 cores), 2026-11-29:

| network, optimiser | time | $t$ | $u$ | $v$ | $w$ | $p$ |
|---|---|---|---|---|---|---|
| $5\times16$ (default), ENG, 1000 epochs, points redrawn every epoch, peak memory 0.6 GB | 223 s | 0 | 3.6e-4 | 3.2e-4 | 3.2e-4 | 6.5e-3 |
| | | 0.5 | 8.8e-4 | 8.0e-4 | 8.1e-4 | 2.5e-2 |
| | | 1 | 6.0e-3 | 6.0e-3 | 4.3e-3 | 6.5e-1 |
| $4\times32$, ENG, 300 epochs, points redrawn every epoch | 335 s | 0 | 6.0e-5 | 7.2e-5 | 6.7e-5 | 1.7e-3 |
| | | 0.5 | 1.3e-4 | 1.6e-4 | 1.2e-4 | 5.4e-3 |
| | | 1 | 7.6e-4 | 7.4e-4 | 1.0e-3 | 1.1e-1 |
| $4\times32$, SS-BFGS, 4000 epochs, fixed points | 164 s | 0 | 1.1e-4 | 1.2e-4 | 1.1e-4 | 3.1e-3 |
| | | 0.5 | 3.0e-4 | 2.8e-4 | 2.4e-4 | 8.2e-3 |
| | | 1 | 1.5e-3 | 1.4e-3 | 1.4e-3 | 1.4e-1 |

At $t=1$ the pressure is $e^{-2d^2}\approx7\cdot10^{-3}$ of its initial size, hence its larger relative error. For orientation only (other $a$, $d$ and network): NSFnets report 0.06-0.07 % on the velocity and 0.7 % on the pressure at $t=0$, 0.4-0.6 % and 4.8 % at $t=1$ (VP form, $10\times100$ network, Adam then L-BFGS-B).

**Cost of ENG** (`--scaling`, warm epoch, 3460 parameters): 0.57, 1.09, 2.26, 4.70 s per epoch for 1000, 2000, 4000, 8000 interior points (7000 to 56 000 residual rows), peak memory 0.83, 1.13, 1.75, 3.02 GB. At 4000 points, 1420 parameters cost 0.40 s per epoch and 8900 parameters 12.3 s (4.3 GB): the time grows like rows $\times$ parameters$^2$ (the Gram product), the memory like rows $\times$ parameters (the residual Jacobian). SS-BFGS costs 41 ms per epoch and 0.56 GB on the same problem.

---

## See also

* `dg/time_dependent/`, `fem/solve/time_dependent/`: the same Gray-Scott case by DG and FEM with implicit time stepping.
* `../../stationary_pdes/elliptic_systems/navier_stokes_2d_cylinder.py`: the stationary flow around a cylinder.
