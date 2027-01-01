# Laplacian, DG

The Poisson problem $-\Delta u=f$ in a broken polynomial space, faces treated by the symmetric interior penalty (SIPG), with Dirichlet, Neumann and Robin conditions.

| file | case | checks |
|---|---|---|
| `solve_1d_laplacian_polynomial_solution_SIPG.py` | 1D, $\mathbb P_2$, Dirichlet | residual and Jacobian shapes, quadratic exact solution |
| `solve_2d_laplacian_boundary_conditions.py` | unit square, $\mathbb Q_1$, three sets of conditions | affine exact solutions |

## Common setting

**Space.** $V_h=\{v\in L^2(\Omega):\ v|_K\in\mathbb Q_p(K)\}$, no continuity across faces, Taylor basis in each cell. On a face $F$ between $K_L$ and $K_R$, $\mathbf n$ points from $K_L$ to $K_R$, $[\![w]\!]=w_L-w_R$ and $\{w\}=\tfrac12(w_L+w_R)$.

**Weak form** (`LaplacianWeakForm` + `SIPGFlux`). Find $u_h\in V_h$ such that

$$
a_h(u_h,v)=l_h(v)\qquad\forall v\in V_h,
$$

with

$$
a_h(u,v)=\sum_K\int_K\nabla u\cdot\nabla v
+\sum_{F\ \text{interior}}\int_F\Big(-\{\nabla u\}\cdot\mathbf n\,[\![v]\!]-\{\nabla v\}\cdot\mathbf n\,[\![u]\!]+\frac{\sigma}{h}\,[\![u]\!]\,[\![v]\!]\Big),
\qquad
l_h(v)=\int_\Omega f\,v .
$$

$h$ is the global value given to `SIPGFlux(sigma, h)`, or, with `h=None`, the local $h_F=2\big/\big(|F|/|K_L|+|F|/|K_R|\big)$, the mean of the two inverse cell heights across the face (since 2026-11-02; $h_F=|K|/|F|$ on a boundary face; see `src/scimba_jax/linear_approximation/galerkin/dg/notes/fluxes_and_elliptic_scheme.md`).

**Boundary terms.** Each boundary side $\Gamma$ adds its own terms ($\mathbf n$ outward):

| condition | datum | added to $a_h(u,v)$ | added to $l_h(v)$ |
|---|---|---|---|
| `Dirichlet` | $u=g$ | $\int_\Gamma\big(-\partial_nu\,v-u\,\partial_nv+\frac\sigma h\,u\,v\big)$ | $\int_\Gamma\big(-g\,\partial_nv+\frac\sigma h\,g\,v\big)$ |
| `Neumann` | $\partial_nu=g$ | none | $\int_\Gamma g\,v$ |
| `Robin` | $\partial_nu+\alpha u=g$ | $\int_\Gamma\alpha\,u\,v$ | $\int_\Gamma g\,v$ |

DG has no DOF on the boundary: Dirichlet goes through the flux's `boundary_call` against the ghost state $u_R=g$. Neumann and Robin are boundary weak forms, the same whatever the flux.

The default `EllipticDGscheme.solve` is Newton-Krylov (JVP only) with CG; the problem being linear, one Newton step solves it.

---

## 1. 1D, quadratic exact solution

`solve_1d_laplacian_polynomial_solution_SIPG.py`

**Problem.**

$$
\left\{
\begin{aligned}
-u''&=1 &&\text{in }(0,1),\\
u(0)=u(1)&=0,
\end{aligned}
\right.
\qquad u=\tfrac12\,x(1-x).
$$

**Method.**

* Taylor $\mathbb P_2$, 20 cells, 3 Gauss points, $\sigma=p(p+1)=6$, $h=1/20$.
* It first evaluates the residual and its `jacrev` at all DOFs equal to 1, and asserts their shapes: $(n(p+1),)$ and $(n(p+1),n,p+1,1)$.
* Then `solve` with `max_iter=3`.

**Results.** The exact solution is quadratic, so it lies in $V_h$: the error measures the scheme, not the approximation. It prints the absolute $L^2$ and $L^\infty$ errors and plots $u_h$ against $u$; the file records no numbers.

---

## 2. Dirichlet, Neumann and Robin on the unit square

`solve_2d_laplacian_boundary_conditions.py [--bc CASE]`

**Problem.** $-\Delta u=0$ in $\Omega=(0,1)^2$, one condition per side, with $\alpha=2$ and $g=\partial_nu+\alpha u$ taken from the exact solution:

| `--bc` | west | east | south, north | exact $u$ |
|---|---|---|---|---|
| `dirichlet_neumann` (default) | $u=1$ | $u=0$ | $\partial_nu=0$ | $1-x$ |
| `dirichlet_robin` | $u=1-\tfrac x2$ | Robin | $\partial_nu=0$ | $1-\tfrac x2$ |
| `robin` | Robin | Robin | Robin | $1-\tfrac x2$ |

**Method.**

* Taylor $\mathbb Q_1$, $8\times8$ cells, 3 Gauss points per direction, $\sigma=p(p+1)\,d=4$, $h=1/8$, one Newton-Krylov step.
* Conditions keyed by side name (`add_boundary_condition("west", ...)`), as a PINN model keys its residuals by boundary label.
* Pure Robin constrains no DOF and never calls the flux's boundary branch: the boundary integral alone pins the solution down.

**Results.** The exact solutions are affine, so they lie in every polynomial space: the relative $L^2$ error must sit at solver tolerance, anything above is a bug in the boundary handling. It prints that error, plots the solution with its error, and plots $y$-slices, which must all collapse onto $u(x)$. No numbers are recorded. ⚠ The Robin solution is $1-x/2$ rather than $1-x$ so that it does not vanish on the Robin sides: with $u=0$ there, the $\alpha u$ term would be zero and the case would only check Neumann.

---

## See also

* `../general_elliptic/`: variable diffusion, advection with upwinding, nonlinear and periodic problems.
* `fem/solve/classical_approach/laplacian/`: the CG-FEM twins (mixed Dirichlet/Neumann, Robin).
* `benchmarks/benchmarks_jax/dg_convergence`: DG on the Laplacian in 1D and 2D, Lagrange against Taylor, rate and cost (benchopt).
