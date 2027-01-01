# Stokes, discontinuous Galerkin

The Stokes problem in DG, solved with the same block preconditioners as the Taylor-Hood FEM.

| file | problem | preconditioners | iterations |
|---|---|---|---|
| `solve_stokes_dg_block_preconditioners_2d.py` | manufactured Stokes on $(0,1)^2$ | block-diagonal (MINRES), block-triangular (FGMRES) | flat in $h$ |

## Common setting

$$
\left\{
\begin{aligned}
-\nu\,\Delta\mathbf u+\nabla p&=\mathbf f &&\text{in }\Omega=(0,1)^2,\\
-\nabla\cdot\mathbf u&=0 &&\text{in }\Omega,\\
\mathbf u&=\mathbf g &&\text{on }\partial\Omega.
\end{aligned}
\right.
$$

**Spaces.** Broken spaces on the same Cartesian mesh: $V_h$ discontinuous $\mathbb Q_2^2$, $Q_h$ discontinuous $\mathbb Q_1$, Lagrange per cell, no DOF shared between cells. This pair (Hansbo & Larson) is inf-sup stable without pressure stabilisation, and the pressure block of the Jacobian is zero, as for Taylor-Hood.

**Weak form** (`StokesWeakForm` in the cells, `StokesDGFlux` on the faces). Find $(\mathbf u_h,p_h)\in V_h\times Q_h$ such that

$$
\sum_{K}\Big[\nu(\nabla\mathbf u_h,\nabla\mathbf v)_K-(p_h,\nabla\cdot\mathbf v)_K-(\nabla\cdot\mathbf u_h,q)_K\Big]+\sum_{F}\int_F\phi_F=(\mathbf f,\mathbf v)\qquad\forall(\mathbf v,q)\in V_h\times Q_h .
$$

On a face between $K^-$ and $K^+$, $\mathbf n$ points from $K^-$ to $K^+$, $[w]=w^--w^+$ and $\{w\}=\tfrac12(w^-+w^+)$; on a boundary face $[\mathbf u]=\mathbf u-\mathbf g$, $[\mathbf v]=\mathbf v$, $\{w\}=w$. The face integrand $\phi_F$ is the sum of

| term | integrand | rows |
|---|---|---|
| consistency | $-\{\nu\nabla\mathbf u\}\mathbf n\cdot[\mathbf v]$ | momentum |
| symmetry | $-\{\nu\nabla\mathbf v\}\mathbf n\cdot[\mathbf u]$ | momentum |
| penalty | $\dfrac{\sigma\nu}{h}\,[\mathbf u]\cdot[\mathbf v]$ | momentum |
| pressure | $\{p\}\,[\mathbf v]\cdot\mathbf n$ | momentum |
| continuity | $\{q\}\,[\mathbf u]\cdot\mathbf n$ | continuity |

with $\sigma=4p(p+1)=24$ for $p=2$ and the global $h=1/n$. Continuity is written $-(\nabla\cdot\mathbf u,q)$, so the matrix is symmetric:

$$
J=\begin{pmatrix}A & B^{T}\\ B & 0\end{pmatrix},\qquad S=-BA^{-1}B^{T}\sim-\frac{M_p}{\nu}.
$$

**Pressure datum.** The multi-space scheme wants a Dirichlet datum on every space: the pressure gets one (zero) that the flux never reads. The pressure is defined up to a constant; the system is singular but consistent, and errors are measured on the mean-free pressure.

---

## Block preconditioners

`solve_stokes_dg_block_preconditioners_2d.py`

**Problem.** $\nu=1$, $\mathbf g=0$, $\mathbf f=-\nu\Delta\mathbf u+\nabla p$ computed by autodiff from

$$
\mathbf u=\pi\big(\sin^2\!\pi x\,\sin\pi y\cos\pi y,\ -\sin^2\!\pi y\,\sin\pi x\cos\pi x\big),\qquad p=\cos\pi x\,\sin\pi y,
$$

on $8^2$, $16^2$ and $32^2$ cells (the manufactured problem of the FEM twin).

**Method.** The same `BlockSchurPreconditioner` as in the FEM, with the two inverses a DG space calls for:

* $A^{-1}$: one V-cycle of a DG multigrid on the velocity (cellwise transfers, Schwarz smoother), its operator read off the system's element matrices, Galerkin coarse levels down to $2^2$ cells; built once, Stokes being linear.
* $M_p^{-1}$: exact and local, a DG mass being block diagonal per cell (`CellBlockInverse.mass_of`), where the continuous mass needs Chebyshev iterations.
* Two sweeps, Krylov tolerance $10^{-8}$:

$$
P_{\text{diag}}=\begin{pmatrix}A & 0\\ 0 & M_p/\nu\end{pmatrix}\ \text{(MINRES)},
\qquad
P_{\text{tri}}=\begin{pmatrix}A & B^{T}\\ 0 & -M_p/\nu\end{pmatrix}\ \text{(FGMRES)}.
$$

**Results** (Krylov iterations; in brackets, rediscretised coarse levels instead of Galerkin):

| preconditioner | $8^2$ | $16^2$ | $32^2$ |
|---|---|---|---|
| none, MINRES | 925 | 1 758 | |
| block-diagonal + MINRES | 40 (41) | 42 (39) | 43 (39) |
| block-triangular + FGMRES | 17 (17) | 18 (17) | 20 (17) |

The counts are flat in $h$, the triangular ones at those of Taylor-Hood. Galerkin coarse levels cost about 2 iterations more (the projected SIPG penalty is twice the rediscretised one on coarse faces) but less time: 4.3 s against 4.7 s at $32^2$, triangular row, setup and compilation included. The errors (RMS on a $60^2$ grid of points) do not depend on the preconditioner:

| cells | $8^2$ | $16^2$ | $32^2$ |
|---|---|---|---|
| velocity | 2.57e-3 | 3.26e-4 | 4.10e-5 |
| pressure | 7.82e-3 | 1.32e-3 | 2.81e-4 |

The velocity converges at order 3.

⚠ The Schur scaling changes sign with the sweep: $+\nu M_p^{-1}$ for MINRES, which needs a positive definite preconditioner, $-\nu M_p^{-1}$ for the triangular one (`ScaledInverse(mass, ±NU)`).

---

## See also

* `examples_jax/fem/solve/classical_approach/stokes/solve_stokes_block_preconditioners_2d.py`: the Taylor-Hood twin, same problem and preconditioners.
* `../navier_stokes/`: the same pair and faces with convection, on the lid-driven cavity.
* `benchmarks/benchmarks_jax/navier_stokes_preconditioners`: Schur approximations and smoothers compared on Taylor-Hood (benchopt).
