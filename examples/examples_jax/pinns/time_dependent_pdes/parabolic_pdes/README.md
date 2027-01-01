# Parabolic PDEs, PINNs

Space-time PINNs for scalar parabolic equations: heat equations in 1D, in $d$ dimensions and in curvilinear coordinates, viscous Burgers and Allen-Cahn.

| file | equation | conditions (BC, IC) | checks |
|---|---|---|---|
| `heat_1d.py` | heat, $(0,1)$ | weak, weak | exact solution |
| `heat_1d_strong_bc_strong_ic.py` | heat, $(0,1)$ | strong, strong | exact solution |
| `heat_1d_variable_diffusion.py` | $\partial_tu-\partial_x(k\,\partial_xu)=f$ | weak, weak | exact solution |
| `heat_nd.py` | heat, $(-1,1)^d$, $d=2$ | strong, strong | relative $L^2$ and $L^\infty$ errors |
| `heat_2d_cylindrical.py` | heat in $(r,\theta)$ | weak, weak | exact solution |
| `heat_3d_axisymmetric.py` | heat in $(r,z)$ | weak, weak | exact solution |
| `viscous_burgers_1d.py` | viscous Burgers | weak, weak | |
| `viscous_burgers_1d_with_source.py` | viscous Burgers with a source | weak, weak | exact solution |
| `allen_cahn_1d.py` | Allen-Cahn | weak periodic, weak | |

## Common setting

The network takes $(t,x)$. The loss sums the weighted mean squared residuals of the PDE in $\Omega\times(0,T)$, of the boundary conditions on $\partial\Omega\times(0,T)$ and of the initial condition at $t=0$ (label `"ic interior"`). A *strong* condition is built into the ansatz instead; for a homogeneous Dirichlet condition and an initial datum $u_0$,

$$
u_\theta(t,x)=u_0(x)+t\,\varphi(x)\,N_\theta(t,x),\qquad \varphi=0\text{ on }\partial\Omega .
$$

Unless stated otherwise, the files train with ENG, the `Projector` default.

---

## 1. Heat 1D

`heat_1d.py`, `heat_1d_strong_bc_strong_ic.py`

**Problem.** $\partial_tu-\partial_{xx}u=0$ in $(0,1)\times(0,1)$, $u=0$ at $x=0,1$, $u=e^{-\pi^2t}\sin(\pi x)$.

**Method.** `HeatND`, MLP $[16,16]$, 900 collocation points, 50 epochs. Weak: 2000 boundary and 2000 initial points. Strong: $u=u_0(x)+t\,x(1-x)\,N_\theta$.

**Results.** None recorded; solution, error and derivatives are plotted at $t=0$, $10^{-3}$, $0.1$.

---

## 2. Variable diffusion

`heat_1d_variable_diffusion.py`

**Problem.** $(-1,1)\times(0,1)$, Dirichlet data from the exact solution:

$$
\partial_tu-\partial_x\big(k\,\partial_xu\big)=f,\qquad
u=\tanh(xt),\quad k=\frac1{\cosh(xt)},\quad f=\frac1{\cosh^2(xt)}\Big(\frac{3t^2\tanh(xt)}{\cosh(xt)}+x\Big).
$$

**Method.** `AnisotropicHeatND`, MLP $[12]\times3$, 1000 epochs; ENG with strong-Wolfe line search and adaptive matrix regularization.

**Results.** None recorded; solution and error are plotted.

---

## 3. Heat in $d$ dimensions

`heat_nd.py`

**Problem.** $\partial_tu-\Delta u=0$ in $(-1,1)^d$, $d=2$ by default, $u=e^{-d\pi^2t}\prod_i\sin(\pi x_i)$; $T$ is chosen so that the amplitude falls to $0.2$.

**Method.** Strong conditions, $u=u_0(x)+t\prod_i(1-x_i^2)\,N_\theta$; MLP $[12]\times(d+1)$, $1500(d+1)$ points; the epoch count also grows with $d$.

**Results.** None recorded; the relative $L^2$ and $L^\infty$ errors at $T$ are printed (on $1.5\cdot10^5$ points).

---

## 4. Heat in curvilinear coordinates

`heat_2d_cylindrical.py`, `heat_3d_axisymmetric.py`

**Problem.** The time-dependent twins of `stationary_pdes/elliptic_pdes/poisson_2d_cylindrical.py` and `poisson_3d_axisymmetric.py`, on the same domains, $t\in(0,1)$:

| file | operator | exact $u$ |
|---|---|---|
| cylindrical | $\partial_tu-\big(\partial_{rr}u+\frac1r\partial_ru+\frac1{r^2}\partial_{\theta\theta}u\big)$ | $e^{-t}\sin(\pi(r-1))\cos(2\theta)$ |
| axisymmetric | $\partial_tu-\big(\partial_{rr}u+\frac1r\partial_ru+\partial_{zz}u\big)$ | $e^{-t}(1-r^2)\sin(\pi z)$ |

**Method.** Domain mapped from the unit square (`DomainMapping`), network on $(t,r,\theta)$ or $(t,r,z)$, MLP $[16]\times3$, 100 epochs.

**Results.** None recorded; solution and error are plotted.

---

## 5. Viscous Burgers

`viscous_burgers_1d.py`, `viscous_burgers_1d_with_source.py`

**Problem.** $(-1,1)\times(0,1)$, $\sigma=10^{-2}/\pi$, $u=0$ at $x=\pm1$:

$$
\partial_tu+\partial_x\frac{u^2}2-\sigma\,\partial_{xx}u=f .
$$

Without source, $u_0=-\sin(\pi x)$ and the solution steepens into a front at $x=0$. With source, $f$ is manufactured from $u=e^{-t}\sin(2\pi x)$.

**Method.** `ViscousBurgers1D`, 2000 interior, boundary and initial points, 200 epochs; MLP $[12,12,12]$, and $[16,32,16]$ with source.

**Results.** None recorded; the solution is plotted (against the exact one with source).

---

## 6. Allen-Cahn

`allen_cahn_1d.py`

**Problem.** $(-1,1)\times(0,1)$, periodic:

$$
\partial_tu-10^{-4}\,\partial_{xx}u+5u^3-5u=0,\qquad u(0,x)=x^2\cos(\pi x),\qquad u(t,-1)=u(t,1).
$$

**Method.** `AllenCahnND` with `bc="periodic"`: a weak residual pairs $x$ with $-x$ on the boundary. MLP $[18]\times3$, 8000 interior and 6000 initial points, weights 5 on the boundary and initial terms, 400 epochs.

**Results.** None recorded; the space-time solution is plotted as a heat map.

---

## See also

* `../parabolic_systems/`: Gray-Scott and unsteady Navier-Stokes.
* `fem/solve/time_dependent/`, `dg/time_dependent/`: heat equations by FEM and DG with time stepping.
