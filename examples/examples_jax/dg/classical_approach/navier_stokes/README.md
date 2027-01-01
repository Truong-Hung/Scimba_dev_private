# Stationary Navier-Stokes, discontinuous Galerkin

The lid-driven cavity in DG $\mathbb Q_2/\mathbb Q_1$, the counterpart of the Taylor-Hood cavity of the FEM examples.

| file | problem | solver | reaches |
|---|---|---|---|
| `solve_lid_driven_cavity_navier_stokes_dg_2d.py` | lid-driven cavity | Newton-Krylov, block preconditioner | Re 400 |

## Common setting

$$
\left\{
\begin{aligned}
(\mathbf u\cdot\nabla)\mathbf u-\nu\,\Delta\mathbf u+\nabla p&=0,\\
-\nabla\cdot\mathbf u&=0,
\end{aligned}
\right.
\qquad \nu=1/\mathrm{Re}.
$$

**Weak form** (`NavierStokesWeakForm` in the cells, `StokesDGFlux(convection=True)` on the faces). Find $(\mathbf u_h,p_h)\in V_h\times Q_h$ such that

$$
\sum_{K}\Big[\big((\mathbf u_h\cdot\nabla)\mathbf u_h,\mathbf v\big)_K+\nu(\nabla\mathbf u_h,\nabla\mathbf v)_K-(p_h,\nabla\cdot\mathbf v)_K-(\nabla\cdot\mathbf u_h,q)_K\Big]+\sum_{F}\int_F\phi_F=0\qquad\forall(\mathbf v,q).
$$

With $[w]=w^--w^+$, $\{w\}=\tfrac12(w^-+w^+)$, $\mathbf n$ from $K^-$ to $K^+$ (on the boundary $[\mathbf u]=\mathbf u-\mathbf g$, $[\mathbf v]=\mathbf v$), $\phi_F$ is the Stokes faces of `../stokes/` plus an upwind term (Lesaint-Raviart):

| term | integrand |
|---|---|
| viscous (SIPG) | $-\{\nu\nabla\mathbf u\}\mathbf n\cdot[\mathbf v]-\{\nu\nabla\mathbf v\}\mathbf n\cdot[\mathbf u]+\dfrac{\sigma\nu}{h}[\mathbf u]\cdot[\mathbf v]$ |
| pressure, continuity | $\{p\}\,[\mathbf v]\cdot\mathbf n+\{q\}\,[\mathbf u]\cdot\mathbf n$ |
| convection, each side $K$ | $-\min(\mathbf w\cdot\mathbf n_K,0)\,(\mathbf u_K-\mathbf u_{\text{ext}})\cdot\mathbf v_K$, $\ \mathbf w=\{\mathbf u\}$ ($\mathbf w=\mathbf u_{\text{ext}}=\mathbf g$ on the boundary) |

$\sigma=4p(p+1)=24$, $h=1/n$. What changes from the FEM twin:

| | FEM (Taylor-Hood) | DG |
|---|---|---|
| spaces | continuous $\mathbb Q_2/\mathbb Q_1$ | discontinuous $\mathbb Q_2/\mathbb Q_1$ per cell (Hansbo-Larson), inf-sup stable |
| lid | strong, on the DOFs | weak, through the flux: the corners need no special treatment |
| coupling between cells | conformity | interior penalty, $\{p\}[\mathbf v\cdot\mathbf n]$, $\{q\}[\mathbf u\cdot\mathbf n]$, upwind |
| pressure datum | none | a Dirichlet datum on the pressure space too, never read |

---

## Lid-driven cavity, Newton-Krylov

`solve_lid_driven_cavity_navier_stokes_dg_2d.py`

**Problem.**

$$
\left\{
\begin{aligned}
(\mathbf u\cdot\nabla)\mathbf u-\nu\,\Delta\mathbf u+\nabla p&=0 &&\text{in }\Omega=(0,1)^2,\\
-\nabla\cdot\mathbf u&=0 &&\text{in }\Omega,\\
\mathbf u&=(1,0) &&\text{on the lid } y=1,\ 0<x<1,\\
\mathbf u&=0 &&\text{on the other walls.}
\end{aligned}
\right.
$$

The pressure is defined up to a constant. Continuation in Re: 100 → 400, each Re starting from the previous solution.

**Method.**

* Newton ($\|F\|<10^{-8}$), each linear step solved (`forcing="none"`) by FGMRES(60), preconditioned by $\begin{pmatrix}A & B^{T}\\ 0 & \hat S\end{pmatrix}^{-1}$, rebuilt at every iterate.
* $A^{-1}$: one V-cycle of a DG multigrid on the velocity, Schwarz smoother, coarsest level $4^2$. Its coarse levels are Galerkin, projected off the fine Jacobian's blocks, so they carry the convection.
* $\hat S^{-1}$: LSC, with $D$ the diagonal of the DG velocity mass; $B$, $B^T$ and $F$ are read off the DG Jacobian's blocks, so nothing on the pressure space was written for DG:

$$
\hat S^{-1}_{\text{LSC}}=-(BD^{-1}B^T)^{-1}BD^{-1}FD^{-1}B^T(BD^{-1}B^T)^{-1}.
$$

* The inner solves with $BD^{-1}B^T$ are unpreconditioned CGs (relative tolerance $10^{-4}$), the constant removed (`project_mean`). $\nu$ is a pytree leaf: the whole continuation runs through one compiled solve.

**Results** (Newton / FGMRES / time with compilation, largest gap to Ghia's $u(0.5,y)$):

| mesh | Re 100 | Re 400 |
|---|---|---|
| $16^2$ | 5 / 166 / 11.2 s, 5.4e-3 | 5 / 543 / 12.8 s, 8.6e-3 |
| $32^2$ | 4 / 187 / 29.3 s, 5.0e-3 | 5 / 790 / 88.3 s, 3.7e-3 |

The same gaps as Taylor-Hood on the same meshes. With rediscretised coarse Laplacians (blind to the convection) and a multigrid that probed its operator instead of reading its blocks, $32^2$ cost 4 / 663 / 86.7 s and 5 / 1 323 / 155.6 s.

⚠ The pressure datum is a module-level function, not a lambda in the Re loop: a fresh closure lands in the `aux_data` and recompiles the solve at every Re.

---

## See also

* `examples_jax/fem/solve/classical_approach/navier_stokes/`: the Taylor-Hood cavity (Newton-Krylov to Re 400, FAS to Re 1000) and the Schäfer-Turek cylinder.
* `../stokes/`: the linear case, same pair, faces and block preconditioner.
* `benchmarks/benchmarks_jax/navier_stokes_preconditioners`: Schur approximations and smoothers compared on Taylor-Hood (benchopt).
