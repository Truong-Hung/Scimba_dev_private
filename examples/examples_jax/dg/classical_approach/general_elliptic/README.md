# General elliptic problems, DG

Diffusion-advection-reaction problems in broken polynomial spaces: an upwinded boundary layer, a nonlinear diffusion, Monge-Ampère by Picard, a periodic problem and a coupled system on one or two spaces.

| file | problem | faces | solver |
|---|---|---|---|
| `solve_1d_convection_diffusion.py` | boundary layer, Pe = 90 | SIPG + upwind | dense Jacobian |
| `solve_1d_nonlinear_diffusion.py` | $-((1+u^2)u')'=f$ | nonlinear SIPG | Newton-Krylov |
| `solve_2d_monge_ampere_picard.py` | optimal transport, Neumann | SIPG | Picard as Newton, block Jacobi |
| `solve_2d_periodic_reaction_diffusion.py` | $-\Delta u+u=f$, periodic | SIPG | Newton-Krylov |
| `solve_2d_system_diffusion_advection.py` | coupled system, one vector space | SIPG | dense Jacobian |
| `solve_2d_system_diffusion_advection_multi_space.py` | same system, two spaces | SIPG per space | dense Jacobian |

## Common setting

$$
\left\{
\begin{aligned}
-\nabla\cdot(A\nabla u)+\mathbf b\cdot\nabla u+c\,u&=f &&\text{in }\Omega,\\
u&=g &&\text{on }\partial\Omega .
\end{aligned}
\right.
$$

**Weak form** (`EllipticWeakForm(dim, A, b, c, f)`). Advection is written in non-conservative form, a pure volume term. Find $u_h\in V_h$ (discontinuous, $\mathbb Q_p$ per cell) such that

$$
a_h(u_h,v)+\sum_F\int_F\Phi_F(u_h,v)=l_h(v)\qquad\forall v\in V_h,
$$

with

$$
a_h(u,v)=\sum_K\int_K(A\nabla u)\cdot\nabla v+(\mathbf b\cdot\nabla u)\,v+c\,u\,v,
\qquad
l_h(v)=\int_\Omega f\,v .
$$

**Face terms** $\Phi_F$, from the numerical flux ($[\![w]\!]=w_L-w_R$, $\{w\}$ the mean, $\mathbf n$ from $L$ to $R$; on a boundary face $\mathbf n$ is outward and the ghost state is $u_R=g$):

| flux | interior face | boundary face |
|---|---|---|
| `SIPGFlux(sigma, h)` | $-\{A\nabla u\}\cdot\mathbf n\,[\![v]\!]-\{A\nabla v\}\cdot\mathbf n\,[\![u]\!]+\frac\sigma h(\mathbf n^T\{A\}\mathbf n)[\![u]\!][\![v]\!]$ | $-(A\nabla u\cdot\mathbf n)v-(A\nabla v\cdot\mathbf n)(u-g)+\frac\sigma h(\mathbf n^TA\mathbf n)(u-g)v$ |
| `NLSIPGFlux` | the same, $A=A(x,u)$ on each trace | the same |
| `UpwindFlux()` | $-(\{\mathbf b\}\cdot\mathbf n)[\![u]\!]\{v\}+\tfrac12\lvert\{\mathbf b\}\cdot\mathbf n\rvert[\![u]\!][\![v]\!]$ | $\tfrac12\big(\lvert\mathbf b\cdot\mathbf n\rvert-\mathbf b\cdot\mathbf n\big)(u-g)\,v$ |
| `SumFlux([...])` | sum of its parts | sum of its parts |

$h$ is global when given, else local, $h_F=\min(|K_L|,|K_R|)^{1/d}$. The upwind boundary term is $|\mathbf b\cdot\mathbf n|(u-g)v$ on inflow and zero on outflow. `EllipticDGscheme.solve` defaults to Newton-Krylov with CG (GMRES when the weak form or flux declares a non-symmetric Jacobian: advection, upwind, nonlinear diffusion); `matrix_free=False` assembles the dense Jacobian and solves it directly. With $\mathbf b\neq0$ the system is not symmetric, hence the dense solve below.

---

## 1. Convection-dominated boundary layer

`solve_1d_convection_diffusion.py`

**Problem.** Test case $\mu^{(2)}$ of the reference paper, $r=1.5$, $\mathrm{Pe}=90$, layer at $x=1$:

$$
\left\{
\begin{aligned}
u'-\tfrac1{\mathrm{Pe}}\,u''&=r &&\text{in }(0,1),\\
u(0)=u(1)&=0,
\end{aligned}
\right.
\qquad
u=r\Big(x-\frac{e^{\mathrm{Pe}\,x}-1}{e^{\mathrm{Pe}}-1}\Big).
$$

**Method.** Lagrange $\mathbb P_1$, 32 cells, 3 Gauss points; `SumFlux([SIPGFlux(sigma=2), UpwindFlux()])` with local $h_F$; dense Jacobian (the matrix-free CG stalls or diverges on this non-symmetric system).

**Results.** It prints the cell Péclet number and the relative $L^2$ error, and plots the solution cell by cell with its pointwise error; no numbers are recorded. ⚠ The upwind term carries the consistency coupling $-(\mathbf b\cdot\mathbf n)[\![u]\!]\{v\}$ as well as the jump penalty: the penalty alone is not upwinding and makes a boundary layer worse (measured in the `UpwindFlux` docstring at Pe = 500).

---

## 2. Nonlinear diffusion

`solve_1d_nonlinear_diffusion.py`

**Problem.**

$$
\left\{
\begin{aligned}
-\big((1+u^2)\,u'\big)'&=f &&\text{in }(0,1),\\
u(0)=u(1)&=0,
\end{aligned}
\right.
\qquad u=\sin(\pi x),\quad f=\pi^2\sin(\pi x)\big(3\sin^2(\pi x)-1\big).
$$

**Method.** `NLEllipticWeakForm` with $A(x,u)=(1+u^2)$; faces `NLSIPGFlux`, $\sigma=p(p+1)$, $h=1/n$. Taylor $\mathbb P_1$ and $\mathbb P_2$, $n\in\{5,10,20,40,80\}$, 4 Gauss points; Newton-Krylov, `max_iter=20`.

**Results.** It plots relative $L^2$, $H^1$-seminorm and $L^\infty$ errors with fitted slopes. The docstring expects $L^2$ order $p+1$ and $H^1$ order $p$, and Newton converging to machine precision at every mesh; no table is recorded. The Jacobian is not symmetric (its term $\int 2u\,u'\,\delta u\,v'$ treats $\delta u$ and $v$ differently), so the example passes `NewtonKrylov(cg_solver="gmres")` (the default for a declared non-symmetric scheme; CG converged slowly or stalled).

---

## 3. Monge-Ampère by Picard iteration

`solve_2d_monge_ampere_picard.py`

**Problem.** Transport the density $f=1$ onto $g$ on $\Omega=(0,1)^2$ by $T=\nabla u$:

$$
\left\{
\begin{aligned}
g(\nabla u)\,\det D^2u&=f &&\text{in }\Omega,\\
\nabla u\cdot\mathbf n&=x\cdot\mathbf n &&\text{on }\partial\Omega .
\end{aligned}
\right.
$$

$g\propto1+5\,e^{-100\,\lvert|y-y_c|^2-0.09\rvert}$, a ring of radius $0.3$ around $y_c=(0.5,0.5)$ (`TEST_CASE="ring"`), or a spiral around $(0.7,0.5)$ (`"spiral"`); normalised to unit mean by Monte Carlo on 200 000 points.

**Method.** The Picard linearisation of Bahari et al., with $\varepsilon=10^{-5}$:

$$
\left\{
\begin{aligned}
-\Delta u^{n+1}+\varepsilon\,u^{n+1}&=-G(u^n) &&\text{in }\Omega,\\
\nabla u^{n+1}\cdot\mathbf n&=x\cdot\mathbf n &&\text{on }\partial\Omega,
\end{aligned}
\right.
\qquad
G(v)=\sqrt{(\Delta v)^2+\frac{f}{g(\nabla v)}-\det D^2v}.
$$

* $G$ is evaluated on `u.freeze("dofsl")`: the Jacobian sees only Laplacian plus mass, so each Newton step is exactly one Picard iteration (at most 5, tolerance $10^{-5}$). The radicand is clipped at $10^{-12}$.
* Taylor $\mathbb Q_2$ (or Lagrange), $40\times40$, 4 Gauss points, start from the projection of $\tfrac12|x|^2$; Newton-Krylov CG with `BlockJacobiPreconditioner`.
* Interior faces SIPG, $\sigma=3$, $h=1/40$; on boundary faces `NeumannSIPGFlux` overrides `boundary_call` to return $-(x\cdot\mathbf n)\,v$, the Dirichlet slot carrying $x$ itself.

**Results.** It prints the solve time and plots $g$, $u_h$, the image of a grid by $T=\nabla u_h$, and $|T(x)-x|$; no numbers are recorded.

---

## 4. Periodic reaction-diffusion

`solve_2d_periodic_reaction_diffusion.py`

**Problem.** $c=1$:

$$
\left\{
\begin{aligned}
-\Delta u+c\,u&=f &&\text{in }(0,1)^2,\\
u&\ \text{periodic in }x\text{ and }y,
\end{aligned}
\right.
\qquad u=\sin(2\pi x)\cos(2\pi y),\quad f=(8\pi^2+c)\,u .
$$

**Method.** `PeriodicEllipticDGscheme` glues opposite sides as extra interior faces, through the flux's interior call; no boundary condition is registered. Taylor $\mathbb Q_1$ and $\mathbb Q_2$, $n\in\{4,8,16,24\}$, 2 Gauss points per direction, SIPG $\sigma=p(p+1)$, $h=1/n$; Newton-Krylov.

**Results.** It plots the three relative error curves with fitted slopes, then $u_h$ ($\mathbb Q_2$, $24^2$) beside the exact solution; no numbers are recorded.

---

## 5. Coupled system, one vector space

`solve_2d_system_diffusion_advection.py`

**Problem.** $\varepsilon=0.1$, $\mathbf b_1=(1,0)$, $\mathbf b_2=(-1,0)$, $\mathbf c_1=(0,0.3)$, $\mathbf c_2=(0,-0.3)$, $f=\frac1{2\pi s^2}e^{-|x-x_0|^2/2s^2}$ with $s=0.1$, $x_0=(0.5,0.5)$:

$$
\left\{
\begin{aligned}
-\varepsilon\Delta u+\mathbf b_1\cdot\nabla u+\mathbf c_1\cdot\nabla v&=f &&\text{in }\Omega=(0,1)^2,\\
-\varepsilon\Delta v+\mathbf b_2\cdot\nabla v+\mathbf c_2\cdot\nabla u&=f &&\text{in }\Omega,\\
u=v&=0 &&\text{on }\partial\Omega .
\end{aligned}
\right.
$$

**Method.** A custom `SystemDiffAdvWeakForm` on $w=(u,v)$, Taylor $\mathbb Q_1$ per component, $40\times40$, 3 Gauss points. SIPG with $A=\varepsilon I$ on each component, $\sigma=4$, $h=1/40$. Advection and coupling are broken volume integrals with no face term (cell Péclet $h|\mathbf b_i|/\varepsilon=0.25$). One Newton step, dense Jacobian.

**Results.** It plots $u_h$ and $v_h$ on a common colour scale; no numbers are recorded. ⚠ The figure titles still announce $\mathbf b=\pm(1,1)/\sqrt2$; the fields actually used are $(1,0)$ and $(-1,0)$.

---

## 6. Coupled system, two spaces

`solve_2d_system_diffusion_advection_multi_space.py`

**Problem.** The system of case 5 on a $30\times30$ mesh.

**Method.** `EllipticDGscheme`: $u$ and $v$ are two scalar spaces, each with its own basis and SIPG flux, `equation_spaces=[0, 1]`. The model carries one Dirichlet condition per space (`"0/boundary"`, `"1/boundary"`); the cross term reads the other unknown in the same cell. One Newton step, dense Jacobian.

**Results.** It prints the DOF count of each space and plots $u_h$, $v_h$; no numbers are recorded. ⚠ One mesh per domain: an earlier version put $u$ and $v$ on $30^2$ and $20^2$ meshes, a path removed on 2026-09-11 (`check_same_refinement`).

---

## See also

* `../laplacian/`: the SIPG form and every boundary condition on the Poisson problem.
* `fem/solve/classical_approach/general_elliptic/`: CG-FEM general elliptic problems (a batched uncertain transport).
* `benchmarks/benchmarks_jax/dg_convection_diffusion`: face terms (none, centred, upwind), regimes, Pe = 90 and 500, bases and degrees (benchopt).
* `benchmarks/benchmarks_jax/nonlinear_solvers`: five nonlinear strategies on $-\nabla\cdot((1+\lambda u^2)\nabla u)=f$ (benchopt).
