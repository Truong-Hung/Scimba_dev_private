# Time-dependent problems, CG-FEM

A stationary weak form plus a Butcher tableau, time-stepped by `TimeDiscreteFEscheme`: two heat-equation examples and one stiff reaction-diffusion system. The convergence studies of the integrators are a benchopt benchmark (see below).

| file | problem | time scheme | checks |
|---|---|---|---|
| `1d_heat_equation_parametric.py` | heat, diffusivity $\alpha$ | implicit Euler | 2000 values of $\alpha$ in one `vmap` |
| `2d_heat_equation_unstructured_disk.py` | heat, unit disk | implicit Euler | curved unstructured mesh |
| `2d_gray_scott_reaction_diffusion.py` | Gray-Scott, $(-1,1)^2$ | Pareschi-Russo | gap to a finite-difference reference |

## Discretisation, common to the three

**Semi-discrete problem.** Find $u_h(t)\in V_h$, with $u_h(0)$ the $L^2$ projection of $u_0$, such that

$$
(\partial_t u_h,v)+a(u_h,v)=l(v,t)\qquad\forall v\in V_h^0 .
$$

The heat files use

$$
a(u,v)=(\nabla u,\nabla v),\qquad l=0,
$$

with Lagrange elements and homogeneous Dirichlet.

**Stages.** With $U_0=u_n$, stage $i$ of the tableau is the stationary problem

$$
(U_i,v)+a_{ii}\Delta t\,a(U_i,v)=(u_n,v)+a_{ii}\Delta t\,l(v,t_i)-\Delta t\sum_{j<i}a_{ij}\big[a(U_j,v)-l(v,t_j)\big],
$$

and $u_{n+1}$ is the last stage (a final $b$-weighted explicit stage is appended when $b$ is not the last row of $A$). Each stage is solved by `EllipticFEscheme`: Dirichlet by lifting, Newton-Krylov (CG by default, $\|F\|\le10^{-14}$). An explicit stage is a solve with the consistent mass matrix. IMEX tableaux are refused. The explicit tableaux are the classical forward Euler, Heun (RK2) and RK4; the implicit ones are

$$
\text{implicit Euler }\begin{array}{c|c}1&1\\\hline&1\end{array}
\qquad
\text{Crank-Nicolson }\begin{array}{c|cc}0&0&0\\1&\tfrac12&\tfrac12\\\hline&\tfrac12&\tfrac12\end{array}
\qquad
\text{Pareschi-Russo }\begin{array}{c|cc}\gamma&\gamma&0\\1&1-\gamma&\gamma\\\hline&1-\gamma&\gamma\end{array},\ \ \gamma=1-\tfrac{\sqrt2}{2}.
$$


---

## 1. Heat 1D, batched over the diffusivity: `1d_heat_equation_parametric.py`

**Problem.** Same data as case 1; $\alpha\sim\mathcal U([1,1.5])$, 2000 draws.

$$
\partial_t u-\alpha\,\partial_{xx}u=0,\qquad u(x,t;\alpha)=e^{-\alpha\pi^2t}\sin\pi x .
$$

**Method.**
* $\mathbb P_2$, 20 cells; implicit Euler, $\Delta t=10^{-3}$, 100 steps: $(u_{n+1},v)+\Delta t\,\alpha(\partial_xu_{n+1},\partial_xv)=(u_n,v)$.
* $\alpha$ is a `jnp` leaf of the weak form, so `jax.vmap` solves the 2000 problems in one compiled program.
* Measured: time of 1 draw against the batch, and the error statistics over the draws.

**Results.** None recorded.

⚠ An untimed warm-up solve runs first: without it, the one-time JAX start-up inverted the comparison (2000 draws timed faster than 1).

---

## 2. Heat on the disk, unstructured mesh: `2d_heat_equation_unstructured_disk.py`

**Problem.** Unit disk, $u=0$ on the circle, $T=0.15$; no closed form used.

$$
\partial_t u-\Delta u=0,\qquad u_0=1-x^2-y^2 .
$$

**Method.**
* O-grid mesh: central square and four curved petals, 3 cells per block edge, isoparametric $\mathbb Q_2$.
* Implicit Euler, $\Delta t=0.01$, 15 steps.

**Results.** None recorded; the script plots $u_h(T)$.

---

## 3. Gray-Scott reaction-diffusion: `2d_gray_scott_reaction_diffusion.py`

**Problem.** $\Omega=(-1,1)^2$, zero-flux Neumann, Gaussian blobs $u_0=1-e^{-10((x+0.05)^2+(y+0.02)^2)}$, $v_0=e^{-10((x-0.05)^2+(y-0.02)^2)}$; $\varepsilon_1=0.2$, $\varepsilon_2=0.1$, $b_1=40$, $b_2=100$, $c_1=c_2=1000$.

$$
\partial_t u=\varepsilon_1\Delta u+b_1(1-u)-c_1uv^2,\qquad
\partial_t v=\varepsilon_2\Delta v-b_2v+c_2uv^2 .
$$

**Method.**
* $\mathbb Q_2$, $24\times24$, one 2-component space; the reaction goes into $a$, $l=0$:

$$
a\big((u,v),(\varphi,\psi)\big)=\varepsilon_1(\nabla u,\nabla\varphi)+\varepsilon_2(\nabla v,\nabla\psi)+\big(c_1uv^2-b_1(1-u),\varphi\big)+\big(b_2v-c_2uv^2,\psi\big).
$$

* Pareschi-Russo, fully implicit (the reaction is stiff), $\Delta t=10^{-2}$, 40 steps, $T=0.4$.
* Newton-Krylov with BiCGSTAB (non-symmetric Jacobian), $\|F\|\le10^{-10}$.
* Reference: periodic finite differences, $160\times160$, RK4 with $\Delta t=2\cdot10^{-5}$.

**Results.** Relative $\ell^2$ and max gaps of $u$, $v$ to the reference are printed; none recorded.

⚠ The reference is periodic and the FEM is Neumann (no periodic FEM scheme): a small genuine mismatch, visible near the edges.

---

## See also

* `benchmarks/benchmarks_jax/heat_time_convergence` (benchopt): every tableau (explicit and implicit Euler, Heun, Crank-Nicolson, RK4, Pareschi-Russo) on Lagrange $\mathbb Q_p$ and B-splines $S^{p,r}$, orders in $\Delta t$ (self-convergence) and in $h$, the explicit stability limit, and the local order on $u'=-u$.
* `advanced_examples/`: anisotropic diffusion on the disk and reduced MHD; the 3D anisotropic case is in `benchmarks/benchmarks_jax/anisotropic_diffusion`.
* `dg/time_dependent/`: the DG versions of these heat and Gray-Scott cases.
* `../classical_approach/navier_stokes/`: the unsteady flow past a cylinder (several spaces, an algebraic pressure, forces by the residual).
