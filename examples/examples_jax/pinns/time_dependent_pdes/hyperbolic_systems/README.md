# Hyperbolic systems, PINNs

Linear wave propagation with space-time PINNs: the 1D linearized Euler system, with weak or strong boundary conditions, and the wave equation in $d$ dimensions. And a nonlinear system with a shock: the shallow water dam break, by shock fitting.

| file | problem | conditions (BC, IC) | checks |
|---|---|---|---|
| `linearized_euler_1d.py` | linearized Euler, $(-1,3)$ | weak, weak | exact solution |
| `linearized_euler_1d_strong_bc.py` | same | strong, weak | exact solution |
| `wave_nd.py` | wave, $(0,1)^d$, $d=2$ | periodic by embedding, weak | |
| `shallow_water_dam_break_1d.py` | shallow water dam break, $(-1,1)$, shock fitting and classical PINN | weak, weak | exact solution (Stoker) |

Space-time PINNs as in `../parabolic_pdes/`: the loss sums the weighted mean squared residuals of the PDE, of the boundary conditions and of the initial condition; ENG, the `Projector` default.

---

## 1. Linearized Euler

`linearized_euler_1d.py`, `linearized_euler_1d_strong_bc.py`

**Problem.** $\Omega=(-1,3)$, $t\in(0,0.5)$:

$$
\partial_tp+\partial_xu=0,\qquad \partial_tu+\partial_xp=0 .
$$

The initial pressure is a Gaussian centred at $x=1$ ($D=0.02$), which splits into two pulses travelling at speed $\pm1$:

$$
p=\tfrac12(w_++w_-),\quad u=\tfrac12(w_+-w_-),\qquad
w_\pm=\frac1{\sqrt{4\pi D}}\exp\Big(-\frac{(x\mp t-1)^2}{4D}\Big).
$$

$p=u=0$ on the boundary, which the pulses do not reach by $T$.

**Method.** `LinearizedEuler`, MLP $[32,32]$ with output $(p,u)$, 1000 interior and 2000 initial points, 50 epochs. Weak: 2000 boundary points. Strong: $(p,u)=(x+1)(x-3)\,N_\theta$, no boundary term.

**Results.** None recorded; $p$, $u$ and $\|(p,u)\|$ are plotted against the exact solution.

---

## 2. Wave equation in $d$ dimensions

`wave_nd.py`

**Problem.** $\Omega=(0,1)^d$ periodic, $d=2$, $t\in(0,0.2)$:

$$
\partial_{tt}u-\Delta u=0,\qquad u(0,\mathbf x)=e^{-75|\mathbf x-\mathbf x_c|^2},\qquad \partial_tu(0,\mathbf x)=0,
$$

$\mathbf x_c$ the centre of the domain.

**Method.**

* `WaveND`; periodicity by a periodic embedding of the spatial inputs (period 1), the squared distance to the centre added as an input feature.
* MLP $[16]\times(d+1)$ with sine activation; both initial conditions weak, weight 100; $1500(d+1)$ points, `matrix_regularization=1e-6`.

**Results.** None recorded; the solution is plotted for $d\le2$.

---

## 3. Shallow water dam break: shock fitting and classical PINN

`shallow_water_dam_break_1d.py`

**Problem.** $\Omega=(-1,1)$, $g=9.81$, water at rest with $h=2$ for $x<0$ and $h=1$ for $x>0$:

$$
\partial_t h+\partial_x q=0,\qquad \partial_t q+\partial_x\Big(\frac{q^2}{h}+\frac{gh^2}{2}\Big)=0 .
$$

The exact solution (Stoker) is a rarefaction moving left, between $x=-c_Lt$ and $x=(u_*-c_*)t$, a constant state $h_*=1.4538$, $u_*=1.3058$, and a shock moving right at $S=h_*u_*/(h_*-h_R)=4.1831$. Up to $T=0.2$ neither wave reaches the boundary.

**Method.** The non-diffusive neural network (NDNN) method of the scalar examples in `../hyperbolic_pdes/` (section 2 of its README), for a system: networks $N_\pm$ with outputs $(h,q)$ on each side of the shock, a network $s(t)$ for its position, and one Rankine-Hugoniot residual per conserved variable, $s'[W_+-W_-]=[F(W_+)-F(W_-)]$ at $x=s(t)$. The flux is the library's shallow water flux (`make_shallow_water_flux_fns`), in a `ConservationLawPDE`. The rarefaction is smooth for $t>0$ and is left to $N_-$. Both waves start from the jump at $x=0$, a singular point: as in the scalar shock-rarefaction example, the computation starts at $T_0=0.02$ from the exact solution, and $s(T_0)=ST_0$ is imposed. Both networks are offset by $(h,q)=(1,0)$, so the depth starts away from 0. MLPs $[20]\times2$ (1525 parameters), 2000 interior, 200 boundary and 500 initial points, 100 Adam epochs (learning rate 2e-3), then 300 ENG epochs. The trained projectors are saved and loaded on the next run.

**Classical PINN.** Trained after the NDNN, for comparison (`ConservationLawND`, same flux): one MLP $[36]\times2$ for $(h,q)$ on the whole domain (1514 parameters), the same start at $T_0$, collocation points and Adam phase, and 500 ENG epochs instead of 300, since its epochs are cheaper: both trainings take about 37 s on a laptop CPU. Its shock is smeared, as expected; its initial and boundary conditions needed care. With the NDNN's settings (weak conditions, weights 1 and 10, default ENG), the PDE residual stays large around the shock and the optimiser trades the conditions for it: $(h,q)=(1.81,0.21)$ instead of $(2,0)$ at $x=-1$, $t=0.2$; with exact Dirichlet conditions but the same weights, the initial depth was still off by up to 0.29 away from the waves. What fixed it, for the classical PINN only:

* Dirichlet conditions imposed exactly, $W=W_g(x)+(x-x_L)(x_R-x)\,N(t,x)$, $W_g$ linear between the boundary states (weak conditions with weight 100 still left errors of 0.28 on $q$);
* an initial-condition weight of 1000. With the line search below, the IC MSE away from the waves is 2.8e-3 with weight 10, 5.4e-4 with 100 and 3.0e-5 with 1000; 10000 is no better and doubles the PDE residual;
* ENG with `linesearch="strong-wolfe"`, `adaptive_matrix_regularization=True` and `matrix_regularization=1e-1`: the default line search diverges with a weight of 100 or more (loss up to 110). Starting the regularization at 1e-1 rather than 1e-3 halves the IC error and the PDE residual on $q$. With weight 10, Adam alone (3000 epochs in the same time) fitted the initial condition 10 times worse than this ENG.

**Results.** Off the shock, points within 0.02 of it left out. For the classical PINN, the shock position is where $h$ crosses $(h_*+h_R)/2$.

| | $\max_t\lvert s-St\rvert$ | MSE on $h$ | MSE on $q$ | max error on $h$ | max error on $q$ | IC MSE away from the waves |
|---|---|---|---|---|---|---|
| NDNN | 2.6e-5 | 2.6e-6 | 3.8e-5 | 0.026 | 0.12 | 3.7e-7 |
| classical PINN | 1.2e-2 | 3.7e-4 | 6.3e-3 | 0.13 | 0.73 | 3.0e-5 |
| classical PINN, NDNN's settings | 9.4e-2 | 1.8e-2 | 1.8e-1 | 0.32 | 1.2 | not measured |

* NDNN: the largest errors are along the rarefaction head $x=-c_Lt$, where the solution is continuous with a kink that the network smooths.
* Classical PINN: boundary values exact, initial condition close to the NDNN's; the shock travels at the right speed but is smeared over 0.043 at $T$ (from 90% to 10% of the jump), with overshoots around it, and the errors concentrate in that band.
---

## See also

* `../hyperbolic_pdes/`: scalar transport.
* `../dispersive_systems/`: the KdV equation.
