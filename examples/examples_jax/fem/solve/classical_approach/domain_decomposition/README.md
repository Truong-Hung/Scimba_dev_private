# Domain decomposition, CG-FEM

Overlapping Schwarz preconditioners (`solvers/schwarz`) on a diffusion problem with a high-contrast coefficient: one level, and two levels with a geometric or a spectral (GenEO) coarse space.

| file | problem | solver | size |
|---|---|---|---|
| `solve_high_contrast_schwarz_coarse_spaces.py` | $-\nabla\cdot(\kappa\nabla u)=f$, channels of contrast 1 to $10^6$ | CG alone, additive Schwarz one level, hybrid two levels (`GeometricCoarse`, `GenEOCoarse`); set-up, compilation and solve times; one figure | $32^2$ $\mathbb Q_1$, 1 089 DOFs, 4 x 4 subdomains |

## Common setting

$$
\left\{
\begin{aligned}
-\nabla\cdot(\kappa\,\nabla u)&=f &&\text{in }\Omega=(0,1)^2,\\
u&=0 &&\text{on }\partial\Omega,
\end{aligned}
\right.
$$

**Weak form** (`EllipticWeakForm(dim=2, A=kappa I, f=f)`). Find $u_h\in V_h^0$ such that $a(u_h,v)=(f,v)$ for all $v\in V_h^0$, with $a(u,v)=\int_\Omega\kappa\,\nabla u\cdot\nabla v$.

**Additive Schwarz.** $\Omega$ is split into subdomains $\Omega_i$ (`Subdomains`: index boxes on a Cartesian mesh), each grown by `overlap` layers of cells. With $R_i$ the restriction to the DOFs of $\Omega_i$ and $A_i=R_iAR_i^T$ its Dirichlet problem,

$$
M_1^{-1}=\sum_i R_i^T A_i^{-1} R_i .
$$

**Two levels.** A coarse space $Z$ (its columns are fine vectors), $E=Z^TAZ$, $Q=ZE^{-1}Z^T$, and the hybrid combination (`coarse_mode="hybrid"`, the default):

$$
M^{-1}=Q+(I-QA)\,M_1^{-1}\,(I-AQ).
$$

* `GeometricCoarse(space)`: $Z$ is the prolongation from a coarser space of the same family (the multigrid transfers).
* `GenEOCoarse(rule, nev, tau)` (Spillane, Dolean, Hauret, Nataf, Pechstein, Scheichl 2014): on each subdomain, the generalized eigenproblem
  $$
  A_i^N v=\lambda\,D_iA_iD_i\,v,
  $$
  with $A_i^N$ the Neumann problem of the subdomain's cells and $D_i$ the partition of unity ($1/$multiplicity). The `nev` smallest pairs with $\lambda<\tau$ give the columns $R_i^TD_iv$ of $Z$.

---

## 1. High contrast: geometric and GenEO coarse spaces

`solve_high_contrast_schwarz_coarse_spaces.py`

**Problem.** $f=\sin(13x)\cos(7y)+x$. $\kappa=1$, except in six channels two cells wide (four horizontal, two vertical) where $\kappa$ equals the contrast, $1$, $10^2$, $10^4$ or $10^6$. The channels cross the interfaces of the decomposition and stop two cells away from the walls. This is the bench of `tests/test_jax/linear_approximation/test_schwarz.py`.

**Method.**

* $\mathbb Q_1$ on $32\times32$ cells, CG to $10^{-8}$.
* 4 x 4 subdomains of 8 x 8 cells, overlap 1, dense local inverses, additive combination.
* Geometric coarse space: $\mathbb Q_1$ on $4\times4$ cells, one coarse cell per subdomain (25 coarse DOFs).
* GenEO: `nev=12`, `tau=0.5`.
* Each Schwarz is set up once per contrast (`freeze`). The contrast is an array, a leaf of the scheme, so the four contrasts share the compiled assembly, set-up and solve of each method.

**Results** (CPU, CG iterations; in parentheses the coarse dimension, for GenEO the eigenvectors kept below $\tau$ over the 16 subdomains):

| contrast | none | one level | geometric | GenEO |
|---|---|---|---|---|
| 1 | 60 | 22 | 16 (25) | 18 (16) |
| $10^2$ | 285 | 36 | 25 (25) | 18 (80) |
| $10^4$ | 979 | 43 | 28 (25) | 18 (103) |
| $10^6$ | 1728 | 48 | 28 (25) | 21 (103) |

Times at contrast $10^6$, once compiled: set-up 5 ms (one level, geometric) and 26 ms (GenEO); solve 4.5, 4.6 and 8.8 ms, 18 ms for CG alone. The first contrast pays the compilations, 1.6 s of them in the GenEO set-up. The whole script runs in about 5 s, and under `SCIMBA_BACKEND=torch` with the same Schwarz counts (GenEO 20 at $10^6$).

* The one-level count doubles with the contrast (22 to 48).
* The geometric coarse space lowers every count and stays sensitive to the contrast (16 to 28, +75 %): its $\mathbb Q_1$ functions on $4\times4$ cells cannot represent the slow modes, nearly constant along each channel.
* GenEO is robust (18 to 21). At contrast 1 it keeps one vector per subdomain; from $10^2$ on it adds one per channel piece in a subdomain, the eigenvalues near zero.

The script saves `high_contrast_schwarz_coarse_spaces.png`: $\log_{10}\kappa$ at contrast $10^6$ with the subdomains, and the iterations against the contrast.

---

## See also

* `src/scimba_jax/linear_approximation/solvers/schwarz/NOTES.md`: the design of the Schwarz framework and its measurements (scaling with the number of subdomains, ORAS, GenEO spectra).
* `../helmholtz/solve_helmholtz_schwarz_oras_vs_shifted_laplacian.py`: one-level optimised Schwarz (ORAS) for Helmholtz.
