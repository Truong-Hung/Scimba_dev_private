# Laplacian, CG-FEM

The Poisson problem $-\Delta u=f$ with every boundary condition the library codes, on Lagrange, B-spline and curved unstructured spaces.

| file | case | checks |
|---|---|---|
| `solve_1d_laplacian.py` | 1D, $\mathbb P_1$/$\mathbb P_2$, Dirichlet | convergence curves |
| `solve_2d_laplacian.py` | unit square, $\mathbb Q_1$, Dirichlet | two solver settings |
| `solve_2d_mixed_dirichlet_neumann.py` | unit square, Dirichlet + Neumann | exact affine solution |
| `solve_2d_robin.py` | unit square, mixed and pure Robin | exact affine solution |
| `solve_2d_bspline_dirichlet_neumann_robin_nitsche.py` | B-splines, 4 impositions | $L^2$ order $p+1$ or not |
| `solve_laplacian_unstructured_2d.py` | disk, two irregular domains, CG and DG | curved unstructured meshes |
| `solve_2d_reduced_mhd_flux_function.py` | unit square, $\mathbb Q_2$ flux $\psi$ read as $B=\operatorname{curl}\psi$ (`FeatureOp`) | $L^2$ order 2 on $B$ |

## Common to all cases

**Weak form.** Find $u_h\in V_h$ such that

$$
a(u_h,v)=l(v)\qquad\forall v\in V_h^0,
$$

with

$$
a(u,v)=\int_\Omega\nabla u\cdot\nabla v\,dx,\qquad l(v)=\int_\Omega f\,v\,dx .
$$

**Boundary terms.** Each boundary side $\Gamma$ adds its own terms ($\mathbf n$ outward, $h=|K|^{1/d}$ of the cell behind the face):

| condition | datum | added to $a(u,v)$ | added to $l(v)$ |
|---|---|---|---|
| `Neumann` | $\partial_nu=g$ | none | $\int_\Gamma g\,v$ |
| `Robin` | $\partial_nu+\alpha u=g$ | $\int_\Gamma\alpha\,u\,v$ | $\int_\Gamma g\,v$ |
| `Nitsche` | $u=g$, penalty $\sigma$ | $-\int_\Gamma(\partial_nu\,v+u\,\partial_nv)+\frac\sigma h\int_\Gamma u\,v$ | $-\int_\Gamma g\,\partial_nv+\frac\sigma h\int_\Gamma g\,v$ |

Strong `Dirichlet` is a lifting: the constrained DOFs take $g(x_i)$ before assembly and their rows become $u_i-g(x_i)$, so the Jacobian stays symmetric and CG applies even when $g\neq0$.

The default solve is Newton-Krylov with unpreconditioned CG on stored element matrices; `matrix_free=False` uses a dense Jacobian. One Newton step solves these linear problems.

---

## 1. 1D Dirichlet

`solve_1d_laplacian.py`

**Problem.**

$$
-u''=\sin(\pi x)\ \text{on }(0,1),\qquad u(0)=u(1)=0,\qquad u=\frac{\sin(\pi x)}{\pi^2}.
$$

**Method.** Lagrange $\mathbb P_1$ and $\mathbb P_2$, 3 Gauss points, $n\in\{5,10,20,40,80\}$ cells.

**Results.** It plots relative $L^2$, $H^1$-seminorm and $L^\infty$ errors with fitted slopes. The file records no numbers.

---

## 2. 2D Dirichlet, two solver settings

`solve_2d_laplacian.py`

**Problem.**

$$
-\Delta u=2\pi^2\sin(\pi x)\sin(\pi y)\ \text{on }(0,1)^2,\qquad u=0\ \text{on }\partial\Omega .
$$

**Method.** $\mathbb Q_1$ on $64\times64$ cells, solved at CG tolerance $10^{-10}$ (timed), then again at the default $10^{-14}$.

**Results.** It prints the errors and the gap between the two solutions; no numbers are recorded. ⚠ The second solve is labelled "assembled-Jacobian reference" but does not pass `matrix_free=False`, so both runs are Newton-Krylov.

---

## 3. Mixed Dirichlet / Neumann

`solve_2d_mixed_dirichlet_neumann.py`

**Problem.**

$$
-\Delta u=0,\qquad u\big|_{x=0}=1,\quad u\big|_{x=1}=0,\quad \partial_nu\big|_{y=0,1}=0,\qquad u=1-x .
$$

**Method.** $\mathbb Q_1$, $8\times8$ cells, conditions keyed by side as in the DG twin; solved with the dense Jacobian and with Newton-Krylov CG.

**Results.** The solution is affine, so the error must sit at solver tolerance, not merely converge. The file records no numbers.

---

## 4. Robin, mixed and pure

`solve_2d_robin.py`

**Problem.**

$$
-\Delta u=0,\qquad \partial_nu+\alpha u=g\ \text{on the Robin sides},\qquad u=1-\tfrac x2,\quad \alpha=2 .
$$

Mixed: Dirichlet west, Robin east, Neumann south/north. Pure: Robin on all four sides.

**Method.**

* $\mathbb Q_1$, $8\times8$ cells, $g=\partial_nu+\alpha u$ taken from the exact solution.
* $u\neq0$ on the Robin sides, so a missing $\alpha u$ term would change the answer.
* Pure Robin constrains no DOF: coercivity comes from $\alpha>0$ alone.

**Results.** Affine solution again: the error must sit at solver tolerance for both configurations and both solvers. The file records no numbers.

---

## 5. B-splines: strong Dirichlet against Nitsche

`solve_2d_bspline_dirichlet_neumann_robin_nitsche.py`

**Problem.**

$$
-\Delta u=2\pi^2u\ \text{on }(0,1)^2,\qquad u=\sin\!\big(\pi(x+\tfrac14)\big)\sin\!\big(\pi(y+\tfrac14)\big),
$$

nonzero on every side, as is $\partial_nu$. Configurations: strong Dirichlet everywhere; Dirichlet west/east + Neumann; Robin ($\alpha=2$) everywhere; Nitsche everywhere.

**Method.**

* B-splines of degree $p\in\{2,3\}$, continuity $r=p-1$, $n\in\{4,8,16,32\}$, $p+2$ Gauss points.
* A spline coefficient is not a point value, so strong Dirichlet sets $c_i=g(\xi_i)$ at the Greville abscissae: exact for affine $g$, second order otherwise.
* Nitsche penalty $\sigma=10\,p(p+1)$; error is the relative RMS on a $60\times60$ grid.

**Results** (recorded in the file; expected $L^2$ order $p+1$):

| imposition | observed order |
|---|---|
| strong Dirichlet | capped at 2 |
| Robin | $p+1$ |
| Nitsche | $p+1$ |

At $n=32$, $p=3$, Nitsche is four orders of magnitude below strong Dirichlet. ⚠ A penalty sweep ($p=3$, $n=16$) gives a flat error from $\sigma=0$ to $10^4$: the constant is not delicate here, which does not make it optional in general.

---

## 6. Curved unstructured meshes: disk and two irregular domains

`solve_laplacian_unstructured_2d.py` (needs the `mesh` extra)

**Problem.**

$$
-\Delta u=1\ \text{in }\Omega,\qquad u=0\ \text{on }\partial\Omega,\qquad u_{\text{disk}}=\frac{1-r^2}{4}.
$$

Unit disk (exact solution), and two irregular domains from `mesh/irregular_domains.py`, a lopsided D with a notch and a pinched kidney (checks: $u=0$ on the boundary, $u>0$ inside).

**Method.**

* Isoparametric Lagrange: $\mathbb Q_2$ on a 5-block O-grid disk ($5n^2$ cells, $n=1,2,4,8$), $\mathbb Q_3$ on the irregular domains.
* The irregular-domain meshes are cached in two `.npz` files next to the script because GMSH gives a different mesh at each call in a process.
* Same problem in DG, SIPG with $\sigma=p(p+1)$ and local $h_F$.

**Results.** It prints errors and ratios for the disk and $\max u$ for the irregular domains; the file's commentary expects FEM ratios near 16 (order 4 at the nodes) and records no table. ⚠ `SIPGFlux` documents that $\sigma=p(p+1)$ leaves negative eigenvalues on this curved disk; $2p(p+1)$ was clean.

---

## See also

* The DG twin of cases 3 and 4, `dg/classical_approach/laplacian/solve_2d_laplacian_boundary_conditions.py` (one file, `--bc` chooses the case).
* `../helmholtz/`: Robin conditions on the unstructured disk.
